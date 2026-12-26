# 0047. Grade image narratives by resolving claims to segments

Date: 2026-12-25
Status: Accepted

## Context
ADR 0046 turns an image's segment attribution table (SAT) into a narrative, but nothing checks that the narrative says what the table says. Claim extraction (ADR 0007) and the feature-importance metrics need the names a mention can resolve to, the signed importance of each name and, for `value_faithfulness` only, its value. A SAT has names and importances. Extraction takes the names from `schema.features`, which an image schema does not have, because a schema is set once per model and the segments differ per image. ADR 0006 left extraction for other modalities to a later change.

## Decision
`extract_narrative_claims`, `grade_extraction` and the feature-importance metrics also accept an `ImageExplanationRequest`. The segments of the request then take the place of the schema's features. The judge prompt lists their names as the resolution vocabulary and their importances as the contributions, and a reply that uses any other name as a key is a failed extraction. A new read-only property, `RegionContribution.name`, returns the `description` and raises `ValueError` when there is none. `value_faithfulness` is `None` for an image, because a segment has no value. The judge's system prompt, its reply format, `NarrativeExtraction` and `ExtractionGrades` do not change.

## Rationale
- A claim about a segment has the same parts as a claim about a feature: a name, a direction and a place in the order of importance. The metrics therefore keep their definitions, including the sign convention of ADR 0042 and the top-k selection of ADR 0045.
- The narrative and its grades rest on the same table. The generator and the judge see the same segment names, and coverage counts the segments the prompt shows.
- Each name stands alone on its line of the vocabulary. Segment names are free text, such as `wheel (left, front)`, and the judge has to copy them exactly.
- The judge does not see the image. Verbalization fidelity compares the text with the attributions it was given, not with the photo.

## Consequences
- The tabular judge prompt and the tabular grades are byte-identical.
- The judge knows a segment only by its name. If a custom template tells the generator more, such as a caption, a detail taken from it can count as a hallucination.
- Extraction raises `ValueError` before it calls the judge if a region has no `description`.
- `ImageExplanationRequest` raises `ValueError` when it is created with two regions that share a `description`. Claims are keyed by the name alone, so one region would silently replace the other in the grades. A region may still have no `description`.
- `Explainer` extracts the claims of an image narrative as it does for a tabular one. Counterfactual and hybrid grading stay tabular.

## Rejected alternatives
- **Turn the request into a tabular one before extraction and grading.** Rejected: the change is smaller, but the judge would read a dtype, a description and an empty value for each segment, and the metric functions would not accept an image request themselves.
- **Ask the caller for a schema that lists the segments as features.** Rejected: that is one schema per image, and ADR 0046 rejects it for generation too.
- **Search the text for the segment names instead of asking a judge.** Rejected: narratives reword the names. In a test on 30 narratives the search found 82% of the five most important segments, while the judge found all of them. It also says nothing about direction or order.
- **Add claim and grade types for images.** Rejected: they would repeat the existing types without the value, which is already optional.

## References
- ADR 0006 - guardrails and extraction (non-tabular extraction left for later).
- ADR 0007 - resolution at extraction time.
- ADR 0042 - extraction sign anchored on the predicted-class label.
- ADR 0045 - coverage counts the top-k attributions.
- ADR 0046 - image narratives from segment attribution tables.
- `src/xains/guardrails/extraction.py` - `extract_narrative_claims`.
- `src/xains/metrics/grader.py` - `grade_extraction`.
- `src/xains/types.py` - `RegionContribution.name` and the check for shared descriptions.
- `tests/unit/test_guardrails_extraction_image.py`, `tests/unit/test_metrics_grader_image.py` and `tests/unit/test_types.py` - the tests.
