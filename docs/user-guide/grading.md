# Grading verbalization fidelity

Verbalization fidelity asks whether a narrative says what the explanation it was given says.
Grading has two steps. A judge LLM extracts the claims the narrative makes into typed records,
and deterministic functions compare those claims with the request.

:::{note}
These are verbalization-fidelity metrics. They do not measure attribution faithfulness, which
asks whether the attributions reflect the model and is a property of the upstream explainer.
The fields `sign_faithfulness` and `value_faithfulness` keep the word "faithfulness" in their
names for compatibility, but they measure verbalization fidelity.
:::

## Claim extraction

{class}`~xains.Explainer` runs extraction after generation when `run_guardrails` and
`extract_narrative` are both on, which is the default, and stores the result on the
{class}`~xains.ExplanationResult`. To grade a narrative from any other source, call the
extractors directly:

```python
from xains.guardrails import extract_counterfactual_claims, extract_narrative_claims

extraction, response, failure = extract_narrative_claims(text, request, schema, judge_llm)
cf_extraction, cf_response, cf_failure = extract_counterfactual_claims(
    text, request, schema, judge_llm
)
```

Each extractor makes one judge call and returns the extraction (or `None`), the judge's
{class}`~xains.LLMResponse` and a failure record (or `None`).

### What the judge sees

The feature-importance judge gets the schema's features, the prediction with its class label
and probabilities, every contribution's value and importance, and the narrative. It records
the direction of each claim relative to the predicted class label, so a feature that makes
the predicted class more likely is `+1` even when that class is an unfavorable outcome
({doc}`ADR 0042 <../decisions/0042-anchor-extraction-sign-on-predicted-class-label>`). For an
image it gets the name and importance of each segment instead of the features, and it does not
see the image.

The counterfactual judge gets the schema's features with their allowed categories, the
predicted class and the narrative. It does not see the counterfactual, so it cannot fill in
values that the narrative leaves out. For a categorical feature it maps the narrative's
wording to one of the allowed categories, or records `null`.

### Feature-importance claims

A {class}`~xains.NarrativeExtraction` holds one {class}`~xains.FeatureClaim` per feature the
narrative mentions, in the claim schema of {cite:t}`ichmoukhamedov2024good`:

`rank`
: The mention's position in the narrative's order of importance, starting at 1. Ranks run
  over all mentions, resolved and unresolved, without gaps.

`sign`
: `+1` if the narrative says the feature raises the probability of the predicted class, `-1`
  if it lowers it, `0` if the narrative does not commit to a direction.

`value`
: The feature value as the narrative cites it, or `None`.

`assumption`
: The narrative's reason or clause about the feature.

`narrative_name` and `resolved_to`
: The wording the narrative uses, and the schema feature name it resolves to.

### Counterfactual claims

A {class}`~xains.CounterfactualExtraction` holds one {class}`~xains.CounterfactualFeatureClaim`
per change the narrative states: `stated_before` and `stated_after`, the values the narrative
gives for the feature before and after the change (`None` when it gives none),
`stated_direction`, a word such as `"increased"` that is recorded but not scored, and
`narrative_name` and `resolved_to` as above.

### Resolution and hallucinations

The judge resolves each mention to a feature name in the schema. Resolved claims are keyed by
that name, in `NarrativeExtraction.features` or `CounterfactualExtraction.changes`. A mention
the judge cannot map with confidence goes to `hallucinations` or `invented` instead. The
judge is told to choose that when in doubt, because an unresolved mention shows up in the
grades while a wrong resolution would not.

### Failures

A reply that is not valid JSON, does not match the schema, uses a key that is not a schema
feature name or breaks the rank rule does not raise. The extraction is `None`, and an
advisory {class}`~xains.GuardrailResult` named `extract_narrative_claims` or
`extract_counterfactual_claims` records the failure, with the first 2,000 characters of the
reply in `details["raw"]`. Markdown code fences around the JSON are removed before parsing.

The judge is an LLM, so the claims can be wrong even when they parse. Read
`result.narrative_extraction` before trusting a grade. Because the grades depend only on the
claims and the request, stored claims can be graded again without another LLM call.

## Feature-importance metrics

{func}`~xains.grade_extraction` returns {class}`~xains.ExtractionGrades`. The metrics are
also available as functions. A resolved claim counts below only when the request has a
contribution for its feature.

| Metric | Definition | Range | Better | `None` when |
| --- | --- | --- | --- | --- |
| {func}`~xains.sign_faithfulness` | Fraction of resolved claims whose `sign` equals the sign of the contribution's importance (`0` for an importance of exactly 0) | 0 to 1 | higher | no resolved claim has a contribution |
| {func}`~xains.value_faithfulness` | Fraction of comparable claims whose cited value equals the contribution's `value` within an absolute tolerance of 1e-6 | 0 to 1 | higher | no comparable claim |
| {func}`~xains.rank_correlation` | Spearman's rho between the narrative's order and the order by `abs(importance)`, over the features the narrative mentions | -1 to 1 | higher | fewer than two such features, or one order is constant |
| {func}`~xains.coverage` | Fraction of the top-k attributions that the narrative mentions | 0 to 1 | higher | never |
| {func}`~xains.hallucination_count` | Number of mentions the judge could not resolve to a schema feature | 0 or more | lower | never |

Details:

- **value_faithfulness** compares a claim only when the contribution's value is an `int` or
  a `float` and the cited value is a number or a numeric string such as `"0.41"`, which is
  converted. Other claims are skipped. A rounded value, such as 0.4 for 0.41, counts as wrong.
- **rank_correlation** ranks both orders within the mentioned features, with average ranks
  for ties, so a narrative that mentions three of five features in the attributions' order
  scores 1.0. Leaving features out is measured by coverage.
- **coverage** takes as top-k the `k` contributions with the largest `abs(importance)`,
  widened to include every contribution tied with the k-th one. This is the selection the
  prompt templates show the generator
  ({doc}`ADR 0045 <../decisions/0045-coverage-counts-top-k-attributions>`). `k` defaults to
  5, the default `ExplanationConfig.top_k_features`. Pass the `top_k_features` that the
  narrative was generated with. Coverage is 0.0 when the request has no contributions.
- A mention of a schema feature that the request has no contribution for is resolved, so it
  is not a hallucination, and it affects no metric.

### Segment attributions of images

The narrative of an image's segment attributions is graded in the same way. The segments of
the request take the place of the features, so claims are keyed by segment name and a mention
of anything else is a hallucination. `value_faithfulness` is `None`, because a segment has no
value ({doc}`ADR 0047 <../decisions/0047-grade-image-narratives-by-segment>`).

## Counterfactual metrics

{func}`~xains.grade_counterfactual` returns {class}`~xains.CounterfactualGrades`. The ground
truth is the list of changed features of the request's counterfactual, with each feature's
value in the request (before) and in the counterfactual (after).

| Field | Function | Definition | Range | Better | `None` when |
| --- | --- | --- | --- | --- | --- |
| `change_fidelity` | {func}`~xains.metrics.change_fidelity` | Fraction of resolved claims about changed features whose `stated_before` and `stated_after` both match the ground truth | 0 to 1 | higher | no resolved claim is about a changed feature |
| `coverage` | {func}`~xains.metrics.cf_coverage` | Fraction of the changed features that the narrative mentions, 0.0 when nothing changed | 0 to 1 | higher | never |
| `invented_features` | {func}`~xains.metrics.invented_features` | Number of mentions the judge could not resolve to a schema feature | 0 or more | lower | never |

For a feature of dtype `"numeric"`, a stated value matches when it is a number or a numeric
string within 1e-6 of the ground truth. For the other dtypes it must be equal. Both values
must match, so a claim that states only the new value counts as wrong. A claim that a
feature changes when it did not is ignored by every metric.

```python
claims = xains.CounterfactualExtraction(
    changes={
        "debt_to_income": xains.CounterfactualFeatureClaim(
            narrative_name="debt-to-income ratio",
            resolved_to="debt_to_income",
            stated_before=0.41,
            stated_after="0.25",
        ),
        "age": xains.CounterfactualFeatureClaim(
            narrative_name="age", resolved_to="age", stated_before=29, stated_after=35
        ),
    },
    invented=[xains.CounterfactualFeatureClaim(narrative_name="credit score", stated_after="high")],
    prompt_version="hand-written",
    model_name="hand-written",
)
grades = xains.grade_counterfactual(claims, request, schema)
print(xains.render_grades(counterfactual=grades))
```

With a counterfactual that changes `debt_to_income` from 0.41 to 0.25 and `salary` from 52000
to 60000, this prints:

```text
Counterfactual fidelity
  change_fidelity ↑: 1.00
  coverage ↑: 0.50
  invented_features ↓: 1
```

The claim about `debt_to_income` matches, with `"0.25"` converted to a number. The claim
about `age` is ignored because `age` did not change. `salary` is not mentioned, and "credit
score" is not a feature.

## Hybrid grades

{func}`~xains.grade_hybrid` takes both extractions and returns {class}`~xains.HybridGrades`,
which holds an `ExtractionGrades` in `feature_importance` and a `CounterfactualGrades` in
`counterfactual`. A missing extraction leaves its half `None`. Pass the halves to
{func}`~xains.render_grades` as `extraction=` and `counterfactual=`.

## Guardrails

`ExplanationResult.guardrails` lists {class}`~xains.GuardrailResult` records, or is `None`.
Nothing in it raises: the narrative is always returned.

- `class_name_mentioned` passes when the label of the predicted class appears in the text,
  ignoring case. {class}`~xains.LLMNarrativeGenerator` runs it on every LLM narrative when
  `run_guardrails` is on, with severity `"failure"`. The match is a plain substring test, so a
  narrative about "default risk" fails for the label "Defaulted". The templated generators
  do not run it.
- An advisory record for each extraction that failed, as described above.

`ExplanationResult.guardrail_tokens_used` holds the judge's token counts, summed over both
extractions in the hybrid mode.

## Rendering

{func}`~xains.render_grades` prints any combination of `ExtractionGrades`,
`CounterfactualGrades` and `NarrativityGrades` as text, in the sections "Verbalization
fidelity", "Counterfactual fidelity" and "Narrativity". Each scored metric gets an arrow, `↑`
when higher is better and `↓` when lower is better, taken from
{data}`~xains.metrics.grader.EXTRACTION_GRADE_DIRECTIONS`,
{data}`~xains.metrics.grader.COUNTERFACTUAL_GRADE_DIRECTIONS` and
{data}`~xains.metrics.narrativity.NARRATIVITY_GRADE_DIRECTIONS`. Floats are rounded to two
decimals and `prompt_version` is left out. `scored_only=True` hides the narrativity fields that
have no direction.
