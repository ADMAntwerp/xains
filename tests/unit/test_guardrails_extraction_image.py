"""Unit tests for extract_narrative_claims on image requests.

An image schema has no features, so claims resolve to the segments of the
request (ADR 0047). Parsing, ranks and failure records are shared with tabular
requests and tested in test_guardrails_extraction.py.
"""

import json

import pytest

from xains import DatasetSchema, ImageExplanationRequest, Prediction, RegionContribution
from xains.guardrails import extract_narrative_claims
from xains.guardrails.extraction import _build_user_prompt
from xains.providers import MockLLMProvider


def _request(*segments: tuple[str | None, float]) -> ImageExplanationRequest:
    return ImageExplanationRequest(
        image_path="xray.png",
        prediction=Prediction(predicted_class=1),
        contributions=[
            RegionContribution(region_id=i, description=name, importance=importance)
            for i, (name, importance) in enumerate(segments)
        ],
    )


def _reply(**names: str) -> str:
    """A judge reply that resolves each wording (key) to a segment name (value)."""
    return json.dumps(
        {
            "features": {
                name: {"rank": rank, "sign": 1, "narrative_name": wording}
                for rank, (wording, name) in enumerate(names.items(), start=1)
            }
        }
    )


def test_claims_resolve_to_the_names_of_the_segments(image_schema: DatasetSchema) -> None:
    extraction, _, failure = extract_narrative_claims(
        "The upper left lung and the heart point to pneumonia.",
        _request(("lung (left, top)", 0.4), ("heart", 0.1)),
        image_schema,
        MockLLMProvider(responses=[_reply(upper_lung="lung (left, top)", heart="heart")]),
    )
    assert failure is None
    assert extraction is not None
    assert list(extraction.features) == ["lung (left, top)", "heart"]
    claim = extraction.features["lung (left, top)"]
    assert (claim.narrative_name, claim.resolved_to) == ("upper_lung", "lung (left, top)")


def test_judge_gets_every_segment_by_name_with_its_importance(image_schema: DatasetSchema) -> None:
    """Each name stands alone on its line, so that the judge can copy it as a key."""
    prompt = _build_user_prompt(
        "Narrative.", _request(("lung (left, top)", 0.4), ("heart", -0.1)), image_schema
    )
    assert "## Resolution vocabulary (image segments)\n" in prompt
    assert "\n\n- lung (left, top)\n- heart\n\n" in prompt
    assert (
        "## Contributions\n- lung (left, top): importance=0.4\n- heart: importance=-0.1\n\n"
        in prompt
    )
    assert "relative to the predicted class `Pneumonia`" in prompt


def test_name_that_is_not_a_segment_of_the_image_fails(image_schema: DatasetSchema) -> None:
    extraction, _, failure = extract_narrative_claims(
        "The ribs point to pneumonia.",
        _request(("heart", 0.1)),
        image_schema,
        MockLLMProvider(responses=[_reply(ribs="ribs")]),
    )
    assert extraction is None
    assert failure is not None
    assert failure.details["reason"] == "could_not_parse_extraction_output"


def test_segment_without_a_name_raises_before_the_judge_is_called(
    image_schema: DatasetSchema,
) -> None:
    judge = MockLLMProvider(responses=lambda system, user: pytest.fail("the judge was called"))
    with pytest.raises(ValueError, match="region_id=1"):
        extract_narrative_claims(
            "Narrative.", _request(("heart", 0.1), (None, 0.3)), image_schema, judge
        )
