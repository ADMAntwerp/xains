"""Adapter: saliency map + named segments → ``ImageExplanationRequest``.

Averages a saliency map over each named segment of an image. The contributions
are the image's local segment attribution table (SAT, Hinns & Martens 2025), one
row per segment. The paper takes the absolute value of each mean. The adapter
keeps the sign, so that a narrative can say what counts against the prediction.

Named by the *shape* of the input, not the upstream tool: the map can be any
signed per-pixel attribution (Grad-CAM, integrated gradients, LRP) and the
segments can come from any segmenter or be drawn by hand.

Scope limits:

* Both inputs are pre-computed. The adapter runs neither the classifier nor a
  segmentation model.
* One value per pixel. Attributions with a channel axis must first be reduced
  to a 2-D map, typically by summing over the channels.
"""

import math
from collections.abc import Mapping
from typing import Any

from xains.types import ImageExplanationRequest, Prediction, RegionContribution


def from_saliency_map(
    saliency: Any,
    segments: Mapping[str, Any],
    prediction: Prediction,
    image_path: str,
) -> ImageExplanationRequest:
    """Build an ``ImageExplanationRequest`` from a saliency map and named segments.

    ``saliency`` is a 2-D attribution map for the predicted class, where positive
    values support that class. ``segments`` maps each segment's name to a binary
    mask of the same shape, whose nonzero pixels belong to the segment. Both can be
    NumPy arrays or PyTorch tensors. Segments may overlap and need not cover the
    image. ``image_path`` is only stored in the request. Nothing reads the file.

    Each segment becomes one ``RegionContribution``, with the segment's name as
    ``description`` and its mean saliency as ``importance``. Contributions are
    emitted in ``segments`` iteration order. The adapter does not sort or assign
    ``rank``.

    Raises:
        ValueError: If ``segments`` is empty or holds an empty name, or a mask
            differs in shape from ``saliency``, has no nonzero pixels, has more than
            one nonzero value or covers non-finite saliency.
    """
    if not segments:
        raise ValueError("from_saliency_map: `segments` must contain at least one entry.")

    if not all(segments):
        raise ValueError("from_saliency_map: every segment needs a name, but one name is empty.")

    mismatched = [name for name, mask in segments.items() if mask.shape != saliency.shape]
    if mismatched:
        raise ValueError(
            f"from_saliency_map: `saliency` has shape {tuple(saliency.shape)}, which differs "
            f"from the masks of segments {sorted(mismatched)}."
        )

    empty = [name for name, mask in segments.items() if not mask.any()]
    if empty:
        raise ValueError(f"from_saliency_map: no pixels in the masks of segments {sorted(empty)}.")

    not_binary = [name for name, mask in segments.items() if (mask[mask != 0] != mask.max()).any()]
    if not_binary:
        raise ValueError(
            f"from_saliency_map: more than one nonzero value in the masks of segments "
            f"{sorted(not_binary)}. Threshold soft masks, and split a label map into one mask per "
            f"label."
        )

    importances = {name: float(saliency[mask != 0].mean()) for name, mask in segments.items()}

    non_finite = [name for name, val in importances.items() if not math.isfinite(val)]
    if non_finite:
        raise ValueError(
            f"from_saliency_map: non-finite mean saliency for segments {sorted(non_finite)}."
        )

    contributions = [
        RegionContribution(region_id=i, description=name, importance=val)
        for i, (name, val) in enumerate(importances.items())
    ]

    return ImageExplanationRequest(
        image_path=image_path,
        prediction=prediction,
        contributions=contributions,
    )
