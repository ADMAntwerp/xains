# Concepts

`xains` works on explanations that another tool has already computed. You describe the model
and one instance, and `xains` grades a narrative against the explanation it verbalizes. It
also writes narratives, so that there is something to grade.

## Data model

Three pydantic models carry the inputs. All of them reject unknown fields, so a malformed
input fails when it is built, before any LLM call.

{class}`~xains.DatasetSchema`
: Describes the model once: the target and its class labels ({class}`~xains.TargetSchema`),
  and each feature's name, type, description, unit and categories
  ({class}`~xains.FeatureSchema`). The judge LLM resolves the features a narrative mentions to
  these names.

{class}`~xains.TabularExplanationRequest`
: Describes one instance: its feature values (`features`), the model's
  {class}`~xains.Prediction`, the pre-computed attributions (`contributions`, a list of
  {class}`~xains.TabularContribution`) and an optional pre-computed counterfactual
  (`counterfactual`, one {class}`~xains.TabularCounterfactual`). It also stores
  `contrast_class` and `instance_id`, which the tabular prompt templates, the templated
  generators and the metrics do not use yet.
  {doc}`../user-guide/inputs` builds requests from SHAP, LIME and DiCE output.

{class}`~xains.ExplanationConfig`
: Holds the settings shared by many requests: the required `mode`, the audience, tone and
  length of the narrative, `top_k_features` (how many attributions the prompt shows, 5 by
  default), the narrative rules for the prompt, and the switches `run_guardrails` and
  `extract_narrative` (both on by default) that turn claim extraction on.

## Pipeline

```{mermaid}
flowchart TB
    subgraph upstream["Computed upstream"]
        ATT["Attributions<br/>SHAP, LIME, ..."]
        CF["Counterfactual<br/>DiCE, ..."]
    end
    ATT --> REQ["DatasetSchema +<br/>TabularExplanationRequest"]
    CF --> REQ
    REQ --> GEN["Generate<br/>LLM or template"]
    GEN --> TXT["Narrative"]
    ANY["Narrative from<br/>another source"] --> TXT
    TXT --> EXT["Extract claims<br/>judge LLM"]
    REQ --> EXT
    EXT --> FID["Verbalization fidelity<br/>grade_extraction<br/>grade_counterfactual<br/>grade_hybrid"]
    TXT --> NAR["Narrativity<br/>grade_narrativity"]
```

{meth}`Explainer.explain() <xains.Explainer.explain>` runs the generation and extraction
steps. It checks the request against the schema and the mode, calls the generator and, when
extraction is on, asks the judge LLM to extract the claims the narrative makes. It returns an
{class}`~xains.ExplanationResult` with the text, the extracted claims and audit metadata such
as the rendered prompt, the raw reply, token counts and latency.

Grading is a separate step. The verbalization-fidelity graders ({func}`~xains.grade_extraction`,
{func}`~xains.grade_counterfactual` and {func}`~xains.grade_hybrid`) are deterministic
functions of the extracted claims and the request, so stored claims can be graded again
without an LLM call.
To grade a narrative that `xains` did not write, pass its text to
{func}`~xains.guardrails.extract_narrative_claims` or
{func}`~xains.guardrails.extract_counterfactual_claims`.

## Modes

`ExplanationConfig.mode` selects what the narrative verbalizes, which claims the judge
extracts and which grader applies. {doc}`../user-guide/modes` lists what each mode needs.

- `"feature_importance"`: the narrative verbalizes the top attributions. The judge extracts a
  {class}`~xains.NarrativeExtraction`, and {func}`~xains.grade_extraction` grades it.
- `"counterfactual"`: the narrative verbalizes the counterfactual's changes. The judge extracts a
  {class}`~xains.CounterfactualExtraction`, and {func}`~xains.grade_counterfactual` grades it.
- `"feature_importance_counterfactual"`: the narrative verbalizes both, in two parts. The judge
  extracts both kinds of claims, and {func}`~xains.grade_hybrid` grades both.

## Two grading axes

Verbalization fidelity
: Does the text say what the explanation says? The metrics compare the extracted claims with
  the request: the direction and value of each effect, the order of importance, the coverage
  of the top attributions or of the changed features, and mentions of features that do not
  exist. See {doc}`../user-guide/grading`.

Narrativity
: Does the text read as a narrative? The seven metrics of {cite:t}`cedro2026narrativity` need
  only the text and a perplexity model. See {doc}`../user-guide/narrativity`.

Verbalization fidelity is not attribution faithfulness. Attribution faithfulness asks whether
the explanation reflects the model, a property of the upstream explainer that `xains` does not
measure.

## Supported data

Tabular data is supported end to end, and images in `"feature_importance"` mode. For an
image the explanation is a saliency map averaged over named segments, see
{doc}`../user-guide/inputs`. The text and graph types ({class}`~xains.TextExplanationRequest`,
{class}`~xains.GraphExplanationRequest` and their contribution, counterfactual and spec types)
are experimental placeholders without templates, extraction or metrics.
{class}`~xains.Explainer` raises `NotImplementedError` for their schemas.
