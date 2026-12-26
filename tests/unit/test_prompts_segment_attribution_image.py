"""Tests for xains.prompts.segment_attribution_image."""

import pytest

from xains import (
    DatasetSchema,
    ExplanationConfig,
    ImageExplanationRequest,
    Prediction,
    RegionContribution,
    TabularExplanationRequest,
)
from xains.config import DEFAULT_NARRATIVE_RULES
from xains.prompts import SegmentAttributionImagePromptTemplate


def _request(
    *regions: tuple[str | None, float], predicted_class: int = 1
) -> ImageExplanationRequest:
    return ImageExplanationRequest(
        image_path="/tmp/xray_001.png",
        prediction=Prediction(predicted_class=predicted_class),
        contributions=[
            RegionContribution(region_id=i, description=description, importance=importance)
            for i, (description, importance) in enumerate(regions)
        ],
    )


def test_user_prompt_lists_signed_regions_by_abs_importance(image_schema: DatasetSchema) -> None:
    _, user = SegmentAttributionImagePromptTemplate().render(
        _request(("left lung", 0.1), ("right lung", -0.4), ("heart", 0.25)),
        image_schema,
        ExplanationConfig(mode="feature_importance"),
    )
    assert user == (
        "Prediction: Pneumonia.\n"
        "Top regions by importance magnitude:\n"
        "- right lung: importance=-0.4\n"
        "- heart: importance=+0.25\n"
        "- left lung: importance=+0.1"
    )


def test_top_k_cut_widens_at_tied_boundary(image_schema: DatasetSchema) -> None:
    _, user = SegmentAttributionImagePromptTemplate().render(
        _request(("heart", 0.1), ("left lung", 0.3), ("right lung", -0.3)),
        image_schema,
        ExplanationConfig(mode="feature_importance", top_k_features=1),
    )
    assert "left lung" in user
    assert "right lung" in user
    assert "heart" not in user


def test_system_prompt_reflects_schema_and_config(
    image_schema: DatasetSchema, image_request: ImageExplanationRequest
) -> None:
    config = ExplanationConfig(
        mode="feature_importance", audience="radiologist", tone="formal", max_length_words=77
    )
    system, _ = SegmentAttributionImagePromptTemplate().render(image_request, image_schema, config)
    for expected in ("pneumonia", "radiologist", "formal", "77", DEFAULT_NARRATIVE_RULES):
        assert expected in system


def test_custom_templates_and_extra_placeholders(
    image_schema: DatasetSchema, image_request: ImageExplanationRequest
) -> None:
    template = SegmentAttributionImagePromptTemplate(
        system_template="Target: {target_name}. Method: {method}.",
        user_template="{prediction}\n{contributions}",
        extra_placeholders={"method": "Grad-CAM"},
    )
    system, user = template.render(
        image_request, image_schema, ExplanationConfig(mode="feature_importance")
    )
    assert system == "Target: pneumonia. Method: Grad-CAM."
    assert user == "Pneumonia\n- Right lower lobe opacity: importance=+0.71"


def test_extra_placeholders_reserved_name_raises() -> None:
    with pytest.raises(ValueError, match="contributions"):
        SegmentAttributionImagePromptTemplate(extra_placeholders={"contributions": "spoof"})


def test_rejects_non_image_request(
    image_schema: DatasetSchema, tabular_request: TabularExplanationRequest
) -> None:
    with pytest.raises(TypeError, match="TabularExplanationRequest"):
        SegmentAttributionImagePromptTemplate().render(
            tabular_request, image_schema, ExplanationConfig(mode="feature_importance")
        )


@pytest.mark.parametrize("missing", [None, ""])
@pytest.mark.parametrize("importance", [0.3, 0.05], ids=["shown", "left out by the top-k cut"])
def test_region_without_description_raises(
    image_schema: DatasetSchema, missing: str | None, importance: float
) -> None:
    """The LLM does not see the image, so an unnamed region would mean nothing to it.

    Claim extraction needs the names of all regions. A region that the prompt leaves out must
    therefore fail here too, and not after the LLM call.
    """
    with pytest.raises(ValueError, match="region_id=1"):
        SegmentAttributionImagePromptTemplate().render(
            _request(("heart", 0.1), (missing, importance)),
            image_schema,
            ExplanationConfig(mode="feature_importance", top_k_features=1),
        )


def test_unknown_predicted_class_raises(image_schema: DatasetSchema) -> None:
    with pytest.raises(ValueError, match="99"):
        SegmentAttributionImagePromptTemplate().render(
            _request(("heart", 0.1), predicted_class=99),
            image_schema,
            ExplanationConfig(mode="feature_importance"),
        )
