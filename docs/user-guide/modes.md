# Explanation modes

{class}`~xains.ExplanationConfig` requires a `mode`. The mode decides what
{class}`~xains.Explainer` checks in the request and which claims the judge extracts. The
generator decides what the narrative says. `Explainer` does not check that the two match, so
use the prompt template or the templated generator that belongs to the mode.

- `"feature_importance"`
  - The request needs at least one contribution.
  - Prompt template: {class}`~xains.prompts.FeatureImportanceTabularPromptTemplate`, or
    {class}`~xains.prompts.SegmentAttributionImagePromptTemplate` for an image, which has only
    this mode
  - Templated generator: {class}`~xains.TemplatedNarrativeGenerator`, for tabular requests only
  - Grader: {func}`~xains.grade_extraction`
- `"counterfactual"`
  - The request needs a counterfactual. Contributions are optional.
  - Prompt template: {class}`~xains.prompts.CounterfactualTabularPromptTemplate`
  - Templated generator: {class}`~xains.TemplatedCounterfactualGenerator`
  - Grader: {func}`~xains.grade_counterfactual`
- `"feature_importance_counterfactual"`
  - The request needs at least one contribution and a counterfactual.
  - Prompt template: {class}`~xains.prompts.HybridTabularPromptTemplate`
  - Templated generator: {class}`~xains.TemplatedHybridGenerator`
  - Grader: {func}`~xains.grade_hybrid`

{meth}`Explainer.explain() <xains.Explainer.explain>` raises `ValueError` when the request
lacks what its mode needs. A prompt template goes into an
{class}`~xains.LLMNarrativeGenerator` with an LLM provider. A templated generator writes the
narrative without an LLM, as a deterministic baseline that the same extraction and grading
can score.

## Feature importance

The prompt gives the predicted class label and the `top_k_features` contributions with the
largest `abs(importance)`, one line each, such as
`- debt_to_income = 0.41: importance=+0.37`. Contributions tied with the k-th one are
included as well. For an image the lines name segments, which have no value:
`- ball: importance=+0.37`.

{class}`~xains.TemplatedNarrativeGenerator` writes one sentence for the prediction and one per
top contribution, for example "The model predicts Defaulted. The most important feature is
debt_to_income (0.41), with a SHAP contribution of +0.37." Pass `method="SHAP"` to name the
method, and `lead_template` or `clause_template` to change the wording. Unlike the prompt
templates, it takes exactly `top_k_features` contributions and leaves out ties.

## Counterfactual

The prompt gives the predicted class label and one block for the counterfactual: the lead
`To change the prediction from <class> to <class>:` and one line per changed feature, such
as `  - savings_status: 100<=X<500 -> <100`. The system prompt asks the LLM to state each
value it changes from and to exactly as written.

{class}`~xains.TemplatedCounterfactualGenerator` writes one sentence: "To change the
prediction from Good credit risk to Bad credit risk, credit_history would need to change from
all paid to existing paid, and savings_status would need to change from 100<=X<500 to <100."
With `include_method=True`, the template and the generator append the counterfactual's
`method`, for example `(method: DiCE)`.

## Feature importance and counterfactual

The prompt has both blocks, the attributions first and the counterfactual second, and asks
for a narrative in two parts. {class}`~xains.TemplatedHybridGenerator` joins the two templated
narratives with a blank line.

The judge runs both extractions over the whole text, and each is expected to pick out its
own part. If the feature-importance extraction also picks up a claim from the counterfactual
part, such as a feature's counterfactual value, the feature-importance grades show it
({doc}`ADR 0040 <../decisions/0040-hybrid-dual-extraction>`).

```python
import xains
from xains.prompts import HybridTabularPromptTemplate

llm = xains.AnthropicProvider(model="claude-haiku-4-5", max_tokens=768)
explainer = xains.Explainer(
    schema=schema,
    generator=xains.LLMNarrativeGenerator(prompt_template=HybridTabularPromptTemplate(), llm=llm),
    config=xains.ExplanationConfig(mode="feature_importance_counterfactual"),
    judge_llm=llm,
)
result = explainer.explain(request)
grades = xains.grade_hybrid(
    result.narrative_extraction, result.counterfactual_extraction, request, schema, result.text
)
print(
    xains.render_grades(extraction=grades.feature_importance, counterfactual=grades.counterfactual)
)
```

## Editing the prompts

The three tabular templates and the image template take the keyword arguments
`system_template`, `user_template` and `extra_placeholders`. The defaults are the constants
`DEFAULT_SYSTEM_TEMPLATE` and `DEFAULT_USER_TEMPLATE` in each template's module, for example
`xains.prompts.feature_importance_tabular`. Placeholders are filled in one pass:

- every template: `{target_name}`, `{audience}`, `{tone}`, `{max_length_words}`,
  `{narrative_rules}` and `{prediction}`, the predicted class label,
- the feature-importance, hybrid and image templates: `{contributions}`,
- the counterfactual and hybrid templates: `{counterfactual}`.

`extra_placeholders` adds names of your own and may not reuse a built-in one. An unknown
`{name}` in a template raises `ValueError` when the prompt is rendered.
`ExplanationConfig.narrative_rules` defaults to {data}`~xains.config.DEFAULT_NARRATIVE_RULES`,
the four narrative rules of {cite:t}`cedro2026narrativity`.

```python
from xains.prompts import FeatureImportanceTabularPromptTemplate

template = FeatureImportanceTabularPromptTemplate(
    user_template="Prediction: {prediction}.\nEvidence:\n{contributions}\nWrite for {reader}.",
    extra_placeholders={"reader": "a loan officer"},
)
system, user = template.render(request, schema, xains.ExplanationConfig(mode="feature_importance"))
```

To change more than the wording, subclass {class}`~xains.prompts.PromptTemplate` and
implement `render(request, schema, config)`, which returns the system and user prompts. To
produce the text another way, subclass {class}`~xains.NarrativeGenerator`.
{class}`~xains.prompts.EchoPromptTemplate` renders the whole input as JSON, which is useful
for testing.
