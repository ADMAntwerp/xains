"""Unit tests for xains.integrations.saliency_map.

The adapter imports no array library. NumPy and PyTorch only build inputs here.
"""

import json
from typing import Any

import pytest

from xains import (
    DatasetSchema,
    Explainer,
    ImageExplanationRequest,
    LLMNarrativeGenerator,
    MockLLMProvider,
    Prediction,
    grade_extraction,
)
from xains.integrations import from_saliency_map
from xains.prompts import SegmentAttributionImagePromptTemplate

np = pytest.importorskip("numpy")

PREDICTION = Prediction(predicted_class="golf ball")
SALIENCY = np.array([[0.5, 0.25, -1.0], [0.75, 0.0, -0.5]])
BALL = np.array([[True, False, False], [True, False, False]])
GRASS = ~BALL


def _table(request: ImageExplanationRequest) -> list[tuple[str | None, float]]:
    return [(c.description, c.importance) for c in request.contributions]


# ---------------------------------------------------------------- happy path


def test_contributions_hold_the_signed_mean_saliency_per_segment() -> None:
    req = from_saliency_map(SALIENCY, {"ball": BALL, "grass": GRASS}, PREDICTION, "golf.png")
    assert isinstance(req, ImageExplanationRequest)
    assert req.image_path == "golf.png"
    assert req.prediction is PREDICTION
    # ball: (0.5 + 0.75) / 2, grass: (0.25 - 1.0 + 0.0 - 0.5) / 4
    assert _table(req) == [("ball", 0.625), ("grass", -0.3125)]


def test_contributions_keep_segment_order_and_carry_no_rank() -> None:
    req = from_saliency_map(SALIENCY, {"grass": GRASS, "ball": BALL}, PREDICTION, "golf.png")
    assert [(c.region_id, c.description) for c in req.contributions] == [(0, "grass"), (1, "ball")]
    assert all(c.rank is None for c in req.contributions)


def test_segments_may_overlap_and_leave_pixels_uncovered() -> None:
    top_row = np.array([[True, True, True], [False, False, False]])
    req = from_saliency_map(SALIENCY, {"ball": BALL, "top row": top_row}, PREDICTION, "golf.png")
    assert _table(req) == [("ball", 0.625), ("top row", pytest.approx(-0.25 / 3))]


@pytest.mark.parametrize("inside", [1, 255])
def test_integer_masks_select_their_nonzero_pixels(inside: int) -> None:
    """A mask read from a PNG is an integer array, which must not be used as row indices."""
    mask = BALL.astype("uint8") * inside
    req = from_saliency_map(SALIENCY, {"ball": mask}, PREDICTION, "golf.png")
    assert _table(req) == [("ball", 0.625)]


def test_accepts_torch_tensors() -> None:
    torch = pytest.importorskip("torch")
    req = from_saliency_map(
        torch.tensor([[0.5, 0.25], [0.75, 0.0]]),
        {"ball": torch.tensor([[True, False], [True, False]])},
        PREDICTION,
        "golf.png",
    )
    assert _table(req) == [("ball", 0.625)]


# ------------------------------------------------------------------ errors


def test_no_segments_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        from_saliency_map(SALIENCY, {}, PREDICTION, "golf.png")


@pytest.mark.parametrize("missing", ["", None])
def test_segment_without_a_name_raises(missing: Any) -> None:
    with pytest.raises(ValueError, match="needs a name"):
        from_saliency_map(SALIENCY, {"ball": BALL, missing: GRASS}, PREDICTION, "golf.png")


def test_mask_with_another_shape_raises() -> None:
    with pytest.raises(ValueError, match=r"\(2, 3\).*\['cropped'\]"):
        from_saliency_map(SALIENCY, {"ball": BALL, "cropped": BALL[:, :2]}, PREDICTION, "golf.png")


def test_saliency_with_a_channel_axis_raises() -> None:
    """(H, W, C) attributions would otherwise be averaged over the channels too."""
    with pytest.raises(ValueError, match="ball"):
        from_saliency_map(np.dstack([SALIENCY] * 3), {"ball": BALL}, PREDICTION, "golf.png")


def test_mask_without_pixels_raises() -> None:
    with pytest.raises(ValueError, match=r"no pixels.*\['flag'\]"):
        from_saliency_map(
            SALIENCY, {"ball": BALL, "flag": np.zeros_like(BALL)}, PREDICTION, "golf.png"
        )


@pytest.mark.parametrize(
    "mask",
    [np.where(BALL, 0.9, 0.1), np.array([[1, 2, 0], [1, 2, 0]])],
    ids=["soft mask", "label map"],
)
def test_mask_with_several_nonzero_values_raises(mask: Any) -> None:
    """Its nonzero pixels are not the segment, so their mean would be silently wrong."""
    with pytest.raises(ValueError, match=r"more than one nonzero value.*\['ball'\]"):
        from_saliency_map(SALIENCY, {"ball": mask, "grass": GRASS}, PREDICTION, "golf.png")


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_saliency_raises_only_for_the_segments_it_touches(bad: float) -> None:
    saliency = SALIENCY.copy()
    saliency[0, 0] = bad
    with pytest.raises(ValueError, match=r"non-finite.*\['ball'\]"):
        from_saliency_map(saliency, {"ball": BALL, "grass": GRASS}, PREDICTION, "golf.png")


# -------------------------------------------------------------- end to end


def test_saliency_map_and_segments_become_a_graded_narrative(image_schema: DatasetSchema) -> None:
    request = from_saliency_map(
        SALIENCY, {"left lung": BALL, "heart": GRASS}, Prediction(predicted_class=1), "xray.png"
    )
    claims = {"features": {"left lung": {"rank": 1, "sign": 1, "narrative_name": "The left lung"}}}
    llm = MockLLMProvider(["The left lung led the model to Pneumonia.", json.dumps(claims)])
    explainer = Explainer(
        schema=image_schema,
        generator=LLMNarrativeGenerator(
            prompt_template=SegmentAttributionImagePromptTemplate(), llm=llm
        ),
        judge_llm=llm,
    )
    result = explainer.explain(request)
    assert result.text == "The left lung led the model to Pneumonia."
    assert result.prompt is not None
    assert result.prompt.endswith("- left lung: importance=+0.625\n- heart: importance=-0.3125")

    assert result.narrative_extraction is not None
    grades = grade_extraction(result.narrative_extraction, request, image_schema, result.text)
    assert (grades.sign_faithfulness, grades.coverage) == (1.0, 0.5)  # the heart is left out
