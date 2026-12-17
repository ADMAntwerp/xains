# 0045. Coverage counts the top-k attributions the generator was shown

Date: 2026-12-16
Status: Accepted

## Context
ADR 0007 moved feature-name resolution to extraction time and defined `coverage` over the resolved schema features: it counted the distinct schema features in `extraction.features` and divided by `min(k, number of schema features)`. That definition never read the request's attributions. A code audit found three consequences. A narrative that mentions three features with `k=2` scores 1.5, outside the [0, 1] range a fraction should stay in. With `k=1`, a narrative that mentions only `age` scores 1.0 even when the top attribution is `debt_to_income`, because any resolved feature counts. And `grade_extraction` defaulted to `k=10` while `ExplanationConfig.top_k_features` defaults to 5, so a narrative that covers exactly the five features the prompt showed, out of a 20-feature schema, scores 0.5 under default settings. The docstring promised the "fraction of (top-k of) schema features", which the code did not compute.

## Decision
`coverage(extraction, request, k)` is now `|resolved features in top_k| / |top_k|`. `top_k` is the set of features the generator is shown: the `k` contributions with the largest `abs(importance)`, widened to include every contribution tied with the k-th one. The selection lives in one private helper, `select_top_contributions` in `xains.prompts._blocks`, which both `build_contribution_block` and `coverage` call, so the metric and the prompt cannot drift apart. Resolved features outside `top_k` and hallucinations do not count. The result is always in [0, 1], it is 0.0 when `top_k` is empty, and `k <= 0` still raises `ValueError`. The second parameter changes from the schema to the request, because the attributions are what the metric needs. `grade_extraction` and `grade_hybrid` default `k` to `ExplanationConfig`'s default `top_k_features`, read from the config model rather than written as a literal. Their other parameters are unchanged.

## Rationale
- Coverage is a verbalization fidelity metric. It asks whether the narrative reports the attributions it was given, and the attributions the generator was given are the top-k it saw in the prompt. Counting schema features ignores the attributions altogether.
- Sharing the selection helper, tie widening included, makes "what the prompt showed" and "what coverage counts" the same set by construction. A tie at the k-th boundary puts more than k features in the prompt, and coverage counts all of them.
- Intersecting with `top_k` bounds the numerator by the denominator, so the value is a proper fraction. Mentioning extra features does not raise coverage. Whether those mentions are correct is what the other fidelity metrics and `hallucination_count` measure.
- Reading the default `k` from `ExplanationConfig` ties grading to generation. A caller who changes neither setting gets coverage over the same five features the prompt showed. A caller who generates with a different `top_k_features` passes the same value as `k`.

## Consequences
- Reported coverage values change. Scores above 1.0 no longer occur, narratives that mention only low-ranked features score lower, and narratives graded with default settings are measured against the default top 5 instead of up to 10 schema features. Coverage values computed before this change are not comparable with values computed after it.
- `coverage`'s signature changes from `(extraction, schema, k)` to `(extraction, request, k)`. Callers that pass arguments positionally must pass the request. `grade_extraction` and `grade_hybrid` keep their signatures, and only the default of `k` changes, from 10 to 5. `grade_extraction` keeps its `schema` and `narrative_text` parameters although no metric it calls reads them now.
- The prompt output is byte-identical. `build_contribution_block` delegates its ordering and cut to the shared helper and is otherwise unchanged.
- `TemplatedNarrativeGenerator` cuts at exactly k without tie widening, so on a tie at the k-th boundary a templated narrative names fewer features than `top_k` holds and cannot reach coverage 1.0. That generator is not changed here.
- `cf_coverage` (ADR 0032) is unaffected. It already counts against the request's ground truth.
- Tests pin the three audit cases, ties at the boundary, `k` larger than the number of contributions, an empty contribution list, agreement with the rendered prompt, and a property check over generated inputs that coverage stays in [0, 1].

## Rejected alternatives
- **Clamp the old value to 1.0.** Rejected: it hides the 1.5 case but still ignores the attributions, so a narrative about the wrong features keeps scoring high.
- **Select the top-k by the contributions' `rank` field.** Rejected: the prompt templates ignore `rank` and order by `abs(importance)`. Coverage must count what the generator saw.
- **Cut at exactly k without tie widening.** Rejected: on a tie the prompt shows more than k features, so the metric would count a different set than the one the generator was shown.
- **Keep `k=10` as the grading default.** Rejected: it grades against up to ten features while the default prompt shows five, which caps a narrative that covers everything it was shown at 0.5.
- **Keep the schema parameter.** Rejected: the metric reads only the request's contributions and the extraction, so the request is the honest parameter. A schema that the metric does not read would be a dead argument.

## References
- ADR 0007 - resolution at extraction time (defined coverage over resolved schema features, revised here).
- ADR 0032 - counterfactual fidelity scoring (`cf_coverage`, unchanged).
- ADR 0038 - shared prompt block builders (where the selection helper lives).
- ADR 0041 - hybrid grading composes (`grade_hybrid`, whose `k` default changes).
- `src/xains/metrics/coverage.py` - `coverage`.
- `src/xains/prompts/_blocks.py` - `select_top_contributions`.
- `src/xains/metrics/grader.py` - the `k` defaults.
- `tests/unit/test_metrics_coverage.py` - the pinning tests.
