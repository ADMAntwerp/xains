# 0046. Image narratives from segment attribution tables

Date: 2026-12-25
Status: Accepted

## Context
The image types exist (ADR 0003), but nothing builds an `ImageExplanationRequest` from the output of an image explainer, and no prompt template renders one. Image explainers such as Grad-CAM, integrated gradients and LRP give a saliency map, which is a feature-importance explanation with the pixels as features. A narrative cannot name pixels. Hinns & Martens (2025) summarise a saliency map in a segment attribution table (SAT), which holds the mean saliency of each named segment. A SAT is still a feature-importance explanation, now with the segments as features, and it has the shape of `ImageExplanationRequest.contributions`. An image narrative, here and in ADRs 0047 and 0048, is the narrative of such an explanation. It does not describe the image.

## Decision
`xains.integrations.from_saliency_map(saliency, segments, prediction, image_path)` averages a pre-computed saliency map over each segment and returns an `ImageExplanationRequest` whose contributions are the image's SAT. `segments` maps each segment's name to a mask of the map's shape. The name becomes the region's `description` and the signed mean its `importance`. `xains.prompts.SegmentAttributionImagePromptTemplate` renders the SAT for an LLM that does not see the image, with the placeholders and the top-k selection of the tabular template. `Explainer` accepts an image schema in `"feature_importance"` mode, so an image takes the same path as a table. ADR 0047 covers claim extraction and grading.

## Rationale
- Averaging given pixel scores aggregates an attribution rather than computing one, so the adapter stays within ADR 0001. The saliency method and the segmentation model both run upstream.
- Any source of segments fits a mapping from name to mask, as long as each segment has a name. The paper uses an open-set segmentation model, the tutorial an LLM, and masks can also be drawn by hand. Segments may overlap, which a label map cannot express.
- The mean does not grow with the size of a segment, as a sum would.
- The paper takes the absolute value of each mean. The adapter keeps the sign, because a narrative has to say which segments count against the prediction. The template orders the segments by absolute value, so their ranking is that of the paper.
- `RegionContribution.description` already holds "a caption or semantic label for the region", so the types need no new field.
- The adapter uses only operations that NumPy arrays and PyTorch tensors share. It imports neither, so the core dependencies do not change and no extra is needed.

## Consequences
- The template raises `ValueError` for any region without a `description`, because the LLM would have nothing to call it by. That includes the regions that the top-k cut leaves out. Claim extraction names those too, so the error would otherwise come after the LLM call.
- The adapter raises `ValueError` for an empty segment name, for a mask that has no pixels, another shape than the map or more than one nonzero value, and for a mean that is not finite. In a soft mask or a label map the nonzero pixels are not the segment, so their mean would be silently wrong. A caller whose segmentation model did not find a segment leaves it out.
- `Explainer` rejects an image schema with a counterfactual mode when it is created, because no template or metric covers a counterfactual image. It still rejects text and graph schemas.
- `select_top_contributions` also accepts region contributions. The tabular prompts are byte-identical.
- The tutorial notebook downloads its photos when it runs, unlike the stored sample of ADR 0010. The photos are from ImageNet, which shares them for non-commercial research and education only, so neither the repository nor the notebook's stored outputs hold a copy.

## Rejected alternatives
- **Compute the saliency map or the segments in the library.** Rejected: that runs a model, which ADR 0001 rules out.
- **Keep `Explainer` tabular and let callers run the generator and the extraction themselves.** Rejected: every caller would repeat what `Explainer.explain()` does, to save two checks in its constructor.
- **Describe the segments as features of a tabular schema.** Rejected: a schema is set once per model, while the segments differ per image.
- **Take a label map and a list of names.** Rejected: it cannot hold overlapping segments, and one comparison per label turns it into masks.
- **Call the template `FeatureImportanceImagePromptTemplate`, like its tabular counterpart.** Rejected: a saliency map is a feature-importance explanation too, and the template cannot render one. It renders a SAT, so its name says so.
- **Call the adapter `from_region_importance`.** Rejected: adapters are named by the shape of their input, and that name fits one score per region, such as LIME's superpixel weights.

## References
- Hinns, J., & Martens, D. (2025). Aggregating Local Saliency Maps for Semi-Global Explainable Image Classification. arXiv:2506.23247.
- ADR 0001 - scope boundary.
- ADR 0003 - data model (the image types).
- ADR 0010 - notebooks with stored data and outputs.
- ADR 0045 - coverage counts the top-k attributions (the shared selection helper).
- ADR 0047 - grading of image narratives.
- `src/xains/explainer.py` - the checks in `Explainer.__init__`.
- `src/xains/integrations/saliency_map.py` - `from_saliency_map`.
- `src/xains/prompts/segment_attribution_image.py` - `SegmentAttributionImagePromptTemplate`.
- `notebooks/segment_attribution_narratives.ipynb` - the tutorial.
- `tests/unit/test_integrations_saliency_map.py` - the adapter and end-to-end tests.
- `tests/unit/test_prompts_segment_attribution_image.py` - the template tests.
