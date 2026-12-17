"""Unit tests for LocalModelProvider - in-process HuggingFace adapter.

Zero real model downloads: a fake ``transformers`` module in ``sys.modules``
provides ``AutoModelForCausalLM`` and ``AutoTokenizer`` spies that record
their calls and return prebuilt fake tensors, so these tests do not need the
``local`` extra. The tests pin:

- lazy-import gating (base install without the ``local`` extra can
  ``import xains`` and ``from xains.providers import LocalModelProvider``;
  only construction raises ``ImportError``);
- messages-array construction (system+user, user-only);
- greedy default (no ``temperature`` in ``model.generate`` kwargs);
- ``do_sample=True`` propagates ``temperature``;
- new-tokens-only decode (prompt tokens sliced off);
- no ``chat_template`` -> ``ValueError``;
- ``model_name`` reflects the constructor arg;
- ``tokens_used`` in the ADR 0005 shape.
"""

import importlib
import sys
import types
from typing import Any

import pytest

from xains.providers import LLMProvider, LLMResponse
from xains.providers.local_model import LocalModelProvider


class _FakeTensor:
    """Minimal duck-typed stand-in for a 2-D torch tensor.

    Supports the two operations LocalModelProvider uses:
    ``.shape[-1]`` for length, and ``.to(device)`` for placement.
    Slicing ``t[0][a:]`` returns another ``_FakeTensor`` of the tail length.
    """

    def __init__(self, tokens: list[list[int]]) -> None:
        self._tokens = tokens
        self.shape = (len(tokens), len(tokens[0]))

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, int):
            return _FakeRow(self._tokens[idx])
        raise TypeError(idx)

    def to(self, _device: Any) -> "_FakeTensor":
        return self


class _FakeRow:
    def __init__(self, ids: list[int]) -> None:
        self._ids = ids
        self.shape = (len(ids),)

    def __getitem__(self, idx: slice) -> "_FakeRow":
        return _FakeRow(self._ids[idx])


def _make_tokenizer(
    *,
    chat_template: str | None = "<chat>",
    prompt_token_len: int = 5,
    decoded_text: str = "hi",
) -> tuple[Any, dict[str, Any]]:
    """Returns (tokenizer_instance, calls_dict).

    calls_dict captures apply_chat_template + decode invocations so tests
    can assert on messages / new-tokens-only decoding.
    """
    calls: dict[str, Any] = {}

    class _Tok:
        chat_template = None  # placeholder; overridden below

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            add_generation_prompt: bool,
            return_tensors: str,
        ) -> _FakeTensor:
            calls["messages"] = messages
            calls["add_generation_prompt"] = add_generation_prompt
            calls["return_tensors"] = return_tensors
            return _FakeTensor([[100 + i for i in range(prompt_token_len)]])

        def decode(self, tokens: Any, *, skip_special_tokens: bool) -> str:
            calls["decoded_tokens"] = list(tokens._ids)
            calls["skip_special_tokens"] = skip_special_tokens
            return decoded_text

    tok = _Tok()
    tok.chat_template = chat_template  # type: ignore[assignment]
    return tok, calls


def _make_model(*, generated_len: int = 3) -> tuple[Any, dict[str, Any]]:
    """Returns (model_instance, calls_dict).

    The fake ``generate`` returns a tensor whose length = prompt + generated_len,
    so ``LocalModelProvider`` can slice off the prompt portion.
    """
    calls: dict[str, Any] = {}

    class _Model:
        device = "cpu"

        def generate(self, input_ids: _FakeTensor, **kwargs: Any) -> _FakeTensor:
            calls["generate_kwargs"] = kwargs
            calls["input_len"] = input_ids.shape[-1]
            prompt_len = input_ids.shape[-1]
            total_len = prompt_len + generated_len
            return _FakeTensor([[200 + i for i in range(total_len)]])

    return _Model(), calls


def _patch_transformers(monkeypatch: pytest.MonkeyPatch, tokenizer: Any, model: Any) -> None:
    """Install a fake ``transformers`` module so these tests need no real extra."""

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(_name: str) -> Any:
            return tokenizer

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(_name: str, **_kwargs: Any) -> Any:
            return model

    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake)


# ------------------------------------------------------ import-safety (extra absent)


def test_import_xains_works_without_transformers_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate absent transformers; ``import xains`` must still succeed.

    This is the core invariant of the ``local`` extra: the heavy dep is
    not pulled at module top.
    """
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in list(sys.modules):
        if name == "xains" or name.startswith("xains."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    reimported = importlib.import_module("xains")
    assert reimported.LocalModelProvider is not None


def test_construct_without_extra_raises_importerror_naming_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"xains\[local\]"):
        LocalModelProvider(model="anything")


# ------------------------------------------------------ tokenizer chat_template guard


def test_no_chat_template_raises_valueerror(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, _ = _make_tokenizer(chat_template=None)
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    with pytest.raises(ValueError, match=r"chat_template"):
        LocalModelProvider(model="base-model-no-chat")


# ------------------------------------------------------ message building


def test_generate_builds_system_and_user_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, tok_calls = _make_tokenizer()
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="mock-instruct")

    provider.generate("system prompt", "user prompt")

    assert tok_calls["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert tok_calls["add_generation_prompt"] is True
    assert tok_calls["return_tensors"] == "pt"


def test_generate_omits_system_when_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, tok_calls = _make_tokenizer()
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="mock-instruct")

    provider.generate("", "user only")

    assert tok_calls["messages"] == [{"role": "user", "content": "user only"}]


# ------------------------------------------------------ greedy vs sampling


def test_greedy_default_does_not_forward_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, _ = _make_tokenizer()
    model, model_calls = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m", temperature=0.7)  # do_sample defaults to False

    provider.generate("s", "u")

    assert model_calls["generate_kwargs"]["do_sample"] is False
    assert "temperature" not in model_calls["generate_kwargs"]


def test_do_sample_true_forwards_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, _ = _make_tokenizer()
    model, model_calls = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m", do_sample=True, temperature=0.7)

    provider.generate("s", "u")

    assert model_calls["generate_kwargs"]["do_sample"] is True
    assert model_calls["generate_kwargs"]["temperature"] == 0.7


def test_extra_generation_kwargs_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, _ = _make_tokenizer()
    model, model_calls = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m", top_p=0.95, repetition_penalty=1.1)

    provider.generate("s", "u")

    assert model_calls["generate_kwargs"]["top_p"] == 0.95
    assert model_calls["generate_kwargs"]["repetition_penalty"] == 1.1


# ------------------------------------------------------ new-tokens-only decode


def test_decode_slices_off_prompt_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decoder must only see the new tokens, not the prompt echo."""
    tokenizer, tok_calls = _make_tokenizer(prompt_token_len=5)
    model, _ = _make_model(generated_len=3)  # total returned = 5 + 3 = 8
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m")

    provider.generate("s", "u")

    # Fake generate returns ids [200, 201, ..., 207]. First 5 are the prompt
    # echo (indices 0..4); tail is [205, 206, 207].
    assert tok_calls["decoded_tokens"] == [205, 206, 207]
    assert tok_calls["skip_special_tokens"] is True


# ------------------------------------------------------ LLMResponse shape


def test_generate_returns_populated_llm_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer, _ = _make_tokenizer(prompt_token_len=5, decoded_text="the answer")
    model, _ = _make_model(generated_len=3)
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="my-org/my-model")

    result = provider.generate("s", "u")

    assert isinstance(result, LLMResponse)
    assert result.text == "the answer"
    assert result.model_name == "my-org/my-model"
    assert result.tokens_used == {"input": 5, "output": 3, "total": 8}


def test_model_name_property(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, _ = _make_tokenizer()
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="foo/bar")
    assert provider.model_name == "foo/bar"


def test_local_model_provider_is_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Structural Protocol check: LocalModelProvider IS an LLMProvider."""
    tokenizer, _ = _make_tokenizer()
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m")
    assert isinstance(provider, LLMProvider)


# ------------------------------------------------------ text stripping


def test_decoded_text_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, _ = _make_tokenizer(decoded_text="   trimmed text   \n")
    model, _ = _make_model()
    _patch_transformers(monkeypatch, tokenizer, model)
    provider = LocalModelProvider(model="m")
    result = provider.generate("s", "u")
    assert result.text == "trimmed text"
