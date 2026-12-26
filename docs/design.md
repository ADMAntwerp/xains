# xains — Design

This document captures the architecture and the reasoning behind it. It's the
single source of truth for "why is it shaped this way?" questions. Short-form
decisions live in [`decisions/`](decisions/index.md) as ADRs.

## 1. Purpose

Take pre-computed XAI outputs (attributions, counterfactuals) plus a dataset
schema and a model prediction, and produce a natural-language explanation for
a human audience. Also evaluate the quality of that verbalization.

## 2. Scope (What's In, What's Out)

**In.**
- Instance-level explanations (not global).
- Tabular data, end to end, and feature-importance explanations for images, given
  as the attributions of named segments (ADRs 0046 and 0047). Request types for
  text and graph (GNN) exist as experimental placeholders, and `Explainer`
  rejects them.
- Feature-importance and counterfactual explanations, alone or combined in one
  narrative. Contrastive explanations ("why class A, not B") are not supported
  yet: requests accept `contrast_class`, but nothing uses it.
- Evaluation: verbalization fidelity (LLM-as-judge), readability, narrativity
  metrics (incl. perplexity via pluggable providers).
- A view of a narrative with its image and saliency map, for notebooks and as
  parts for other code (ADR 0048).

**Out (permanently, by design).**
- Model training, inference.
- Attribution computation (SHAP, LIME, Captum, GNNExplainer, permutation, …).
- Counterfactual search (DiCE, Alibi, Wachter, …).
- Global / dataset-level explanations.
- UI / dashboards.

## 3. Core Data Model

Three layers:

1. **Schema** (per model) — `DatasetSchema` with `FeatureSchema` /
   `TargetSchema` / per-modality `*Spec`. Set once; reused for every instance.
2. **Request** (per instance) — polymorphic `*ExplanationRequest` discriminated
   by `modality`. Contains features, prediction, contributions and an optional
   counterfactual.
3. **Config** (per call / per deployment) — `ExplanationConfig` controls
   audience, length, tone and mode (`feature_importance` /
   `counterfactual` / `feature_importance_counterfactual`). Its `language`
   field is not used yet.

Polymorphism is via pydantic v2 discriminated unions. See
[`decisions/0003-data-model.md`](decisions/0003-data-model.md).

## 4. Contribution Hierarchy

A single `Contribution` tagged-union covers all modalities:

| Type                  | Used by          | Shape (key fields)                     |
| --------------------- | ---------------- | -------------------------------------- |
| `TabularContribution` | tabular          | `name`, `value`, `importance`          |
| `TokenContribution`   | text             | `token`, `span`, `importance`          |
| `RegionContribution`  | image            | `region_id`, `bbox?`, `description?`   |
| `NodeContribution`    | graph            | `node_id`, `features`, `label?`        |
| `EdgeContribution`    | graph            | `src`, `dst`, `edge_type?`             |

Each request subclass narrows its `contributions` field to the compatible
types. A `TabularExplanationRequest` with `NodeContribution`s fails at
validation, not at inference.

## 5. Counterfactuals

A request carries at most **one** pre-computed counterfactual, which may change
several features at once. See
[`decisions/0031-single-counterfactual-per-request.md`](decisions/0031-single-counterfactual-per-request.md),
which supersedes the list shape of
[`decisions/0004-counterfactual-payload-shape.md`](decisions/0004-counterfactual-payload-shape.md).

Polymorphic in the same way requests are: `TabularCounterfactual`,
`TextCounterfactual`, `ImageCounterfactual`, `GraphCounterfactual`.

The library never searches for counterfactuals. If the user provides one
whose `predicted_class` equals the factual's `predicted_class`, the
`Explainer` warns loudly — it is almost certainly a user error.

## 6. LLM Provider Abstraction

A minimal `Protocol`:

```python
class LLMProvider(Protocol):
    def generate(self, system: str, user: str) -> LLMResponse: ...
```

Concrete implementations: `AnthropicProvider`, `OpenAIProvider`,
`OpenRouterProvider`, `OpenAICompatibleProvider`, `LocalServerProvider` (Ollama,
vLLM, LM Studio), `LocalModelProvider` (in-process `transformers`) and
`MockLLMProvider`. A `LiteLLMProvider` is not implemented.

## 7. Prompt Template Abstraction

ABC `PromptTemplate.render(request, schema, config) -> (system, user)`.

Concrete: `FeatureImportanceTabularPromptTemplate`,
`CounterfactualTabularPromptTemplate`, `HybridTabularPromptTemplate`,
`SegmentAttributionImagePromptTemplate` and `EchoPromptTemplate` (renders the
full request as JSON, for testing). Templates for contrastive explanations and
for the text and graph modalities are not implemented.

## 8. Explainer (Orchestrator)

Single class. Sync only. Responsibilities:

1. Validate request modality matches schema modality.
2. Check that the request has what `config.mode` needs.
3. Call the narrative generator. `LLMNarrativeGenerator` renders the prompt via
   a template and calls the LLM via a provider. The templated generators need
   no LLM.
4. Optionally extract the narrative's claims with the judge LLM.
5. Assemble `ExplanationResult` with audit metadata (prompt, raw response,
   model name, tokens, guardrail results, extracted claims).

Not implemented: caching, retries, streaming. Grading is a separate step, done
by the `grade_*` functions.

## 9. Integrations

Adapter pattern. Named by **input shape**, not by upstream library:

- `from_feature_importance(...)` → accepts SHAP, LIME, sklearn
  `feature_importances_`, permutation importance, integrated gradients,
  anything reducible to a signed scalar per feature.
- `from_saliency_map(...)` → image. Averages a saliency map over named segments
  into a segment attribution table (SAT).
- `from_token_importance(...)` → text. Not implemented.
- `from_region_importance(...)` → image. Not implemented.
- `from_graph_importance(...)` → graph (node mask + edge mask). Not implemented.
- `from_counterfactual_set(...)` → DiCE / Alibi / manual counterfactual bundles.
  Not implemented. A counterfactual is passed directly as one
  `TabularCounterfactual` per request.

Only `from_feature_importance` and `from_saliency_map` exist. They live in
`xains/integrations/`. The first takes plain Python mappings and the second
NumPy arrays or PyTorch tensors without importing either, so they need no
upstream package. A future adapter that does would import it lazily, with a
clear `ImportError` if it is missing.

## 10. Evaluation

Two axes:

- **Verbalization fidelity** (does the text match the provided explanation?).
  A judge LLM extracts the narrative's claims and resolves each mentioned
  feature to a schema name, or to a segment name for an image. Deterministic
  metrics then compare the claims with the request: sign, value, rank, coverage
  and unresolved mentions for attributions, and change fidelity, coverage and
  invented features for a counterfactual. One rule-based check,
  `class_name_mentioned`, tests that the predicted class label appears in the
  text.
- **Narrativity** (the seven metrics of Cedro & Martens 2026, built from
  perplexity, distinct bigrams, type-token ratio, verbs, connectives and
  cause-effect markers), plus Flesch readability.

Perplexity is the only narrativity input that needs a language model. It goes
behind a `PerplexityProvider` Protocol with these implementations:

- `OpenAICompatibleEchoProvider`: uses the token logprobs of an API's
  `/v1/completions` endpoint (no download).
- `HuggingFacePerplexityProvider`: local causal LM (`perplexity-hf` extra).
- `DisabledProvider`: returns `None`, and the metrics that need perplexity
  become `None`.

An ONNX provider is not implemented. CPU-only users pick
`OpenAICompatibleEchoProvider` or a small local model.

## 11. Testing Strategy

- `tests/unit/`: fast, no network, `MockLLMProvider`.
- `tests/integration/`: provider tests, some of which replay recorded API
  responses (VCR cassettes), plus the real-API tests marked
  `@pytest.mark.live`, which are opt-in.

There is no separate evaluation benchmark suite and no property-based testing.
Every public function is tested. Every pydantic model has a valid-case and an
invalid-case test.

## 12. Versioning and Stability

`0.y.z` until the API has been used by a non-author on a non-toy problem.
Breaking changes in minor versions are allowed while `0.y.z`, but noted in
`CHANGELOG.md` and ideally preceded by a `DeprecationWarning` cycle.
