---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
mystnb:
  execution_mode: force
---

# Quickstart without an API key

This page is executed every time the documentation is built. Its code needs only
`pip install xains`, with no network access and no API key. It writes a narrative with a
deterministic template, has a judge extract the narrative's claims, and grades the claims
against the attributions.

:::{important}
The judge on this page is a {class}`~xains.MockLLMProvider` that returns a fixed reply written
by hand. It stands in for a judge LLM so that the page can run offline. The grades show how
the pieces fit together. They are not results about any model.
:::

## Describe the model and the instance

A {class}`~xains.DatasetSchema` describes the target and the features once per model. A
{class}`~xains.TabularExplanationRequest` carries one instance: its feature values, the
model's prediction and the pre-computed attributions.

```{code-cell} python
import json

import xains

schema = xains.DatasetSchema(
    modality=xains.Modality.TABULAR,
    name="credit_risk",
    description="Predicts 24-month default on personal loans.",
    target=xains.TargetSchema(
        name="default",
        description="Whether the applicant defaulted.",
        classes={0: "Repaid", 1: "Defaulted"},
    ),
    features=[
        xains.FeatureSchema(
            name="age", dtype="numeric", unit="years", description="Applicant age."
        ),
        xains.FeatureSchema(
            name="salary", dtype="numeric", unit="EUR", description="Annual salary."
        ),
        xains.FeatureSchema(
            name="debt_to_income", dtype="numeric", description="Debt-to-income ratio."
        ),
    ],
)

# One applicant, the model's prediction, and pre-computed attributions (for example SHAP values).
request = xains.TabularExplanationRequest(
    features={"age": 29, "salary": 52000, "debt_to_income": 0.41},
    prediction=xains.Prediction(predicted_class=1, probabilities={0: 0.2, 1: 0.8}),
    contributions=[
        xains.TabularContribution(name="debt_to_income", value=0.41, importance=0.37),
        xains.TabularContribution(name="salary", value=52000, importance=-0.21),
        xains.TabularContribution(name="age", value=29, importance=-0.12),
    ],
)
```

## Generate a narrative and extract its claims

{class}`~xains.TemplatedNarrativeGenerator` writes one sentence per attribution, without an
LLM. The {class}`~xains.Explainer` then sends the narrative to the judge, which returns one
claim per mentioned feature in JSON. A real judge reads the narrative. This one replies with
the claims a correct judge would extract.

```{code-cell} python
# Stand-in for a judge LLM. It does not read the narrative and returns this hand-written reply.
scripted_claims = {
    "features": {
        "debt_to_income": {"rank": 1, "sign": 1, "value": 0.41, "narrative_name": "debt_to_income"},
        "salary": {"rank": 2, "sign": -1, "value": 52000, "narrative_name": "salary"},
        "age": {"rank": 3, "sign": -1, "value": 29, "narrative_name": "age"},
    },
    "hallucinations": [],
}
judge = xains.MockLLMProvider(responses=[json.dumps(scripted_claims)], model_name="scripted-judge")

explainer = xains.Explainer(
    schema=schema,
    generator=xains.TemplatedNarrativeGenerator(method="SHAP"),
    config=xains.ExplanationConfig(mode="feature_importance"),
    judge_llm=judge,
)
result = explainer.explain(request)
print(result.text)
```

The extracted claims are typed records on the result:

```{code-cell} python
for name, claim in result.narrative_extraction.features.items():
    print(f"{name}: rank={claim.rank}, sign={claim.sign:+d}, value={claim.value}")
```

## Grade the narrative

{func}`~xains.grade_extraction` compares the claims with the attributions, and
{func}`~xains.render_grades` prints them with the direction of improvement (`↑` higher is
better, `↓` lower is better).

```{code-cell} python
grades = xains.grade_extraction(result.narrative_extraction, request, schema, result.text)
print(xains.render_grades(extraction=grades))
```

The templated narrative states every sign, value and rank as given, so every grade is at its
best. {doc}`../user-guide/grading` defines each metric.

## Grading catches mistakes

Grading needs only the claims, so you can also grade claims that you stored or wrote by hand.
Here are the claims a judge would extract from a flawed narrative:

```{code-cell} python
flawed_text = (
    "The model predicts Defaulted. A debt load of 0.45 and a salary of 52000 both raise the "
    "risk, and so does a short employment history."
)
flawed_claims = xains.NarrativeExtraction(
    features={
        "debt_to_income": xains.FeatureClaim(
            rank=1, sign=1, value=0.45, narrative_name="debt load", resolved_to="debt_to_income"
        ),
        "salary": xains.FeatureClaim(
            rank=2, sign=1, value=52000, narrative_name="salary", resolved_to="salary"
        ),
    },
    hallucinations=[xains.FeatureClaim(rank=3, sign=1, narrative_name="employment history")],
    prompt_version="hand-written",
    model_name="hand-written",
)
flawed_grades = xains.grade_extraction(flawed_claims, request, schema, flawed_text)
print(xains.render_grades(extraction=flawed_grades))
```

- `sign_faithfulness` is 0.50 because the narrative says salary raises the risk, while its
  attribution is negative.
- `value_faithfulness` is 0.50 because it cites a debt-to-income ratio of 0.45 instead of 0.41.
- `rank_correlation` is 1.00 because the two attributed features it mentions appear in the
  order of their attributions.
- `coverage` is 0.67 because it leaves out `age`, one of the three attributions the generator
  was shown.
- `hallucination_count` is 1 because "employment history" is not a feature in the schema.

## Use a real model for free

The code below is not executed when the documentation is built. It runs a local model through
[Ollama](https://ollama.com) as both the generator and the judge, so it needs no API key.
Install the server, run `ollama pull llama3.1`, and `pip install "xains[openai]"`.

```python
from xains.prompts import FeatureImportanceTabularPromptTemplate

llm = xains.LocalServerProvider(model="llama3.1", server="ollama", max_tokens=512)
explainer = xains.Explainer(
    schema=schema,
    generator=xains.LLMNarrativeGenerator(
        prompt_template=FeatureImportanceTabularPromptTemplate(), llm=llm
    ),
    config=xains.ExplanationConfig(mode="feature_importance"),
    judge_llm=llm,
)
result = explainer.explain(request)
print(result.text)
print(result.guardrails)  # the class-name check, and any extraction failure
if result.narrative_extraction is not None:
    grades = xains.grade_extraction(result.narrative_extraction, request, schema, result.text)
    print(xains.render_grades(extraction=grades))
```

A small model can return JSON that the extractor cannot parse. Then `narrative_extraction` is
`None` and `result.guardrails` holds an advisory failure with the raw reply.

Narrativity needs a perplexity model, which can also run locally. Install
`pip install "xains[narrativity,perplexity-hf]"`, download the {doc}`NLTK data <installation>`,
and score the narrative with a small model such as GPT-2 (about 500 MB, downloaded on first
use):

```python
ppl = xains.HuggingFacePerplexityProvider(model_name="gpt2")
narrativity = xains.grade_narrativity(result.text, ppl)
print(xains.render_grades(narrativity=narrativity, scored_only=True))
```

{doc}`../user-guide/providers` lists the hosted and local providers, and
{doc}`../user-guide/narrativity` explains the narrativity metrics.
