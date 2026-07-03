# 0043. Local model support via an OpenAI-compatible server

Date: 2026-06-25
Status: Accepted

## Context
Users with a local GPU want to run open models for both narrative generation and scoring, without sending data to a hosted API. There are two broad ways to add this: load models in-process with `transformers` and `torch` and run generation inside the Python process, or talk over HTTP to a local inference server (Ollama, vLLM, LM Studio, text-generation-inference) that already loads and serves the model. The library's `LLMProvider` is a one-method Protocol (`generate(prompt, *, system) -> LLMResponse`), and the same provider serves both the generator (`llm=`) and the scorer (`judge_llm=`), so a single local provider covers both paths. The library already ships an `OpenAICompatibleProvider` that accepts a `base_url`, and every common local server exposes an OpenAI-compatible `/v1` endpoint, so the transport for the server route already exists.

## Decision
Support local models first through the OpenAI-compatible server route, and add a thin convenience provider, `LocalServerProvider`, that subclasses `OpenAICompatibleProvider`. The user names their server (`server="ollama" | "vllm" | "lmstudio"`, which resolve to the servers' default local endpoints) or passes an explicit `base_url`; exactly one of the two is required, and giving both or neither raises. Local servers do not require an API key, so the provider sends a placeholder ("not-needed") unless the user supplies one. The in-process `transformers`/`torch` route is deferred to a later, separate provider for users who need everything in one process; it is not part of this change.

## Rationale
- The hard parts of local inference (model loading, per-model chat templating, quantization, GPU memory management, KV cache) are exactly what Ollama, vLLM, and llama.cpp are built to handle and maintain. Delegating to them keeps that complexity out of a library whose purpose is XAI narratives, not inference serving.
- The transport already exists. `OpenAICompatibleProvider` speaks to any OpenAI-compatible endpoint, and local servers expose one, so the server route needs only a thin convenience wrapper rather than new infrastructure.
- One provider covers generation and scoring. Because both paths take an `LLMProvider`, the same `LocalServerProvider` instance can be passed as `llm=` and `judge_llm=`, so local models work end to end with no scoring-specific code.
- Naming the server rather than defaulting one avoids a silent wrong assumption. A hardcoded default endpoint would connect a vLLM user to Ollama's port and fail confusingly; requiring `server` or `base_url` makes the target explicit while the shorthand keeps it ergonomic. `server` is a closed set because each value selects a specific URL, unlike the open audience and tone vocabularies.

## Consequences
- `LocalServerProvider` is exported from `xains.providers` and top-level `xains`. A user runs a local server, then passes `LocalServerProvider(model=..., server=...)` as both the generator and the judge.
- No new dependency. The provider uses the existing `openai` extra that `OpenAICompatibleProvider` already requires, since a local server is just a different `base_url`.
- Nine tests pin the behavior: each server shorthand resolves to its endpoint, an explicit `base_url` is used as-is, both-or-neither raises, the API-key placeholder is applied unless overridden, and the generate path forwards the model and messages to the client.
- In-process `transformers` loading remains a future option. When added it will be a separate provider behind its own extra, for users who want no external server; this ADR does not preclude it.

## Rejected alternatives
- **Load models in-process with `transformers`/`torch` as the first route.** Rejected for now: it pulls heavy dependencies and makes the library own chat templating, generation config, quantization, and GPU memory, a large maintenance surface that mature local servers already handle. It is deferred, not dismissed.
- **Document the existing `OpenAICompatibleProvider` with a `base_url` and add no new class.** Rejected: it works, but a named provider that resolves server shorthands and handles the missing API key is clearer and removes boilerplate, at the cost of one thin subclass.
- **Default `base_url` to Ollama and let users override.** Rejected: a silent default connects non-Ollama users to the wrong port with a confusing error. Requiring an explicit `server` or `base_url` is safer and still concise.
- **Use the HuggingFace Inference API.** Rejected: that is a hosted remote service, not local GPU inference, which is the stated need.

## References
- ADR (providers) - the `LLMProvider` Protocol and `OpenAICompatibleProvider` this subclasses.
- `src/xains/providers/local_server.py` - `LocalServerProvider`.
- `src/xains/providers/openrouter.py` - the thin-subclass precedent this follows.
- `tests/integration/test_providers_openai_compatible.py` - the nine pinning tests.
