# 0044. In-process local model provider

Date: 2026-06-25
Status: Accepted

## Context
ADR 0043 added local model support through the OpenAI-compatible server route (`LocalServerProvider`), where the user runs Ollama, vLLM, or LM Studio and the library talks to it over HTTP. That route is robust and low-maintenance, but it requires running a separate server process. Some users, in particular researchers who want a fully self-contained and reproducible pipeline in one Python process, prefer to load the model weights directly rather than manage an external server. The `LLMProvider` Protocol (`generate(system, user) -> LLMResponse`) is small, and the same provider serves both the generator and the scorer, so an in-process provider covers generation and scoring at once.

## Decision
Add `LocalModelProvider`, an in-process provider that loads a HuggingFace causal language model with `transformers` and runs generation locally. It loads the tokenizer and model with `device_map="auto"` (GPU when available, with accelerate handling placement), formats messages with the model's own chat template via `apply_chat_template`, and decodes only the newly generated tokens. Generation is greedy and deterministic by default (`do_sample=False`); `temperature` is applied only when `do_sample=True`. The scope is minimal: model and tokenizer loading, chat templating, `max_new_tokens` and `temperature`, and pass-through generation kwargs. Quantization is not included. `torch` and `transformers` are gated behind a new `local` extra and imported lazily, so a base install still imports the package and the class; only constructing `LocalModelProvider` without the extra raises an `ImportError` naming it. If the model has no chat template the constructor raises a `ValueError`, since an instruct or chat model is required.

## Rationale
- In-process loading answers a real need the server route does not: a self-contained pipeline with no external process, which matters for reproducible research runs pinned to an exact model revision.
- Delegating prompt formatting to the tokenizer's own chat template is what makes one provider work across model families (Llama, Qwen, Mistral, and others each format differently). The provider does not hardcode any format.
- A greedy default suits the scoring and judging path, where reproducible output matters more than variety. Sampling remains one flag away for narrative generation. Applying `temperature` only under sampling avoids the `transformers` warning that fires when temperature is set on greedy decoding.
- Lazy import behind the `local` extra keeps the base install light. Importing `xains` must never pull `torch`; construction is the point where the user has opted into local inference, so that is where the dependency check belongs. Loading weights eagerly at construction (rather than deferring to the first call, as the hosted providers do) is inherent to in-process inference and is the natural difference from a network client.
- The provider conforms to the existing `LLMProvider` Protocol signature rather than a new shape, so it drops into the `Explainer` as either the generator or the judge with no adapter and passes `isinstance` conformance.

## Consequences
- `LocalModelProvider` is exported from `xains.providers` and top-level `xains`. Users install `xains[local]` (torch, transformers, accelerate), then pass `LocalModelProvider(model=...)` as the generator, the judge, or both.
- The library now offers two local routes: `LocalServerProvider` (talk to a running local server) and `LocalModelProvider` (load weights in-process). They complement each other; the choice is whether the user wants to run a server or keep everything in one process.
- Thirteen tests pin the behavior with `transformers` mocked (no model downloads): the import-safety invariant, the missing-extra error, the no-chat-template error, message construction, greedy-vs-sample handling, new-tokens-only decoding, the response shape, and Protocol conformance.
- Quantization and richer generation controls are deliberately out of scope for this first version and can be added later without changing the interface.

## Rejected alternatives
- **Fold in-process support into `LocalServerProvider`.** Rejected: the two are mechanically unrelated (an HTTP client versus in-process weight loading) and share no implementation. One class doing both would be confusing and heavier than either alone.
- **Defer the heavy import to the first `generate` call, mirroring the hosted providers exactly.** Rejected: weights must load before generation can run, so construction is the honest place to load them and to surface the missing-extra error. Deferring would only hide the cost, not remove it.
- **Include 4-bit quantization (bitsandbytes) now.** Rejected for this version: it adds another dependency and platform-specific failure modes. The minimal provider is useful on its own, and quantization can be added later behind an option.
- **Accept models without a chat template by concatenating system and user text.** Rejected: base models without a chat template do not follow instructions reliably, and a silent plain-text fallback would produce poor narratives with no signal to the user. Failing loud points them at an instruct model.

## References
- ADR 0043 - local model support via an OpenAI-compatible server (the sibling route this complements).
- `src/xains/providers/local_model.py` - `LocalModelProvider`.
- `src/xains/providers/anthropic.py` - the optional-dependency gating pattern this follows.
- `tests/unit/test_providers_local_model.py` - the thirteen pinning tests.
