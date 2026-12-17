"""LocalModelProvider - in-process HuggingFace causal-LM adapter.

Loads a chat-tuned HuggingFace model via ``transformers`` and runs
generation locally. ``torch`` and ``transformers`` are optional
dependencies imported lazily inside :meth:`__init__` (never at module
top). A base install without the ``local`` extra can still
``import xains`` and even
``from xains.providers import LocalModelProvider``; only construction
fires the :class:`ImportError` naming the extra.

Because the model weights are loaded eagerly at construction time, the
missing-extra error fires from ``__init__``, not from ``generate`` (unlike
:class:`AnthropicProvider` where the SDK is only needed inside
``generate``).

Greedy decoding by default (``do_sample=False``). Set ``do_sample=True``
and ``temperature=...`` to sample.
"""

from typing import Any

from xains.providers.base import LLMResponse

_MISSING_EXTRA_MESSAGE = (
    'LocalModelProvider requires the "local" extra. Install with: pip install "xains[local]"'
)


class LocalModelProvider:
    """Runs an in-process HuggingFace causal LM.

    Conforms structurally to ``xains.providers.LLMProvider``.

    Args:
        model: HuggingFace model id (e.g. ``"meta-llama/Llama-3.1-8B-Instruct"``).
            Must be an instruct/chat model - its tokenizer must define a
            ``chat_template``; a base model raises ``ValueError``.
        max_new_tokens: cap on generated tokens per call (default 512).
        temperature: sampling temperature. Only applied when
            ``do_sample=True``; ignored under greedy decoding.
        do_sample: ``False`` (default) for deterministic greedy decoding;
            ``True`` for stochastic sampling with ``temperature``.
        device_map: ``transformers`` placement policy. Default ``"auto"``.
        torch_dtype: dtype string forwarded to ``from_pretrained``. Default
            ``"auto"`` lets ``transformers`` pick.
        **generation_kwargs: extra kwargs forwarded to ``model.generate``.
    """

    def __init__(
        self,
        *,
        model: str,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        do_sample: bool = False,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        **generation_kwargs: Any,
    ) -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(_MISSING_EXTRA_MESSAGE) from exc

        self._model_id = model
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._do_sample = do_sample
        self._extra_kwargs = generation_kwargs

        self._tokenizer: Any = AutoTokenizer.from_pretrained(model)  # type: ignore[no-untyped-call]
        if self._tokenizer.chat_template is None:
            raise ValueError(
                f"Model {model!r} has no tokenizer chat_template; "
                "LocalModelProvider requires an instruct/chat model."
            )
        self._hf_model: Any = AutoModelForCausalLM.from_pretrained(
            model, device_map=device_map, torch_dtype=torch_dtype
        )

    @property
    def model_name(self) -> str:
        """The HuggingFace model id passed as ``model``, also reported in ``LLMResponse``."""
        return self._model_id

    def generate(self, system: str, user: str) -> LLMResponse:
        """Run the local model on the chat-formatted prompts and return the decoded reply.

        The prompts are formatted with the tokenizer's chat template, and an
        empty ``system`` prompt is left out. Generation uses the settings given
        to the constructor. ``text`` holds only the newly generated tokens,
        decoded without special tokens and stripped of surrounding whitespace.
        ``tokens_used`` counts the prompt tokens as input and the generated
        tokens as output.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        templated = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        # Some transformers versions return a BatchEncoding dict, others a
        # bare tensor. Normalize to ``input_ids`` tensor placed on the model.
        if hasattr(templated, "input_ids"):
            input_ids = templated.input_ids
        elif isinstance(templated, dict) and "input_ids" in templated:
            input_ids = templated["input_ids"]
        else:
            input_ids = templated
        input_ids = input_ids.to(self._hf_model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self._max_new_tokens,
            "do_sample": self._do_sample,
            **self._extra_kwargs,
        }
        if self._do_sample:
            gen_kwargs["temperature"] = self._temperature

        outputs = self._hf_model.generate(input_ids, **gen_kwargs)

        input_len = int(input_ids.shape[-1])
        new_tokens = outputs[0][input_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        output_len = int(new_tokens.shape[-1])

        return LLMResponse(
            text=text,
            model_name=self._model_id,
            tokens_used={
                "input": input_len,
                "output": output_len,
                "total": input_len + output_len,
            },
        )
