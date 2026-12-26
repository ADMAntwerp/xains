"""Unit tests for grade_extraction on image requests.

Each claim is compared with the segment of the same name in the image's segment
attribution table (SAT). See ADR 0047.
"""

import pytest

from xains import (
    DatasetSchema,
    FeatureClaim,
    ImageExplanationRequest,
    NarrativeExtraction,
    Prediction,
    RegionContribution,
)
from xains.metrics import grade_extraction


def _request(**importances: float) -> ImageExplanationRequest:
    return ImageExplanationRequest(
        image_path="xray.png",
        prediction=Prediction(predicted_class=1),
        contributions=[
            RegionContribution(region_id=i, description=name, importance=importance)
            for i, (name, importance) in enumerate(importances.items())
        ],
    )


def _claims(*named: tuple[str, int], invented: int = 0) -> NarrativeExtraction:
    """Claims about ``(segment, sign)`` pairs in narrative order, then invented segments."""
    return NarrativeExtraction(
        features={
            name: FeatureClaim(rank=rank, sign=sign, narrative_name=name, resolved_to=name)
            for rank, (name, sign) in enumerate(named, start=1)
        },
        hallucinations=[
            FeatureClaim(rank=len(named) + i, sign=1, narrative_name=f"invented {i}")
            for i in range(1, invented + 1)
        ],
        prompt_version="3",
        model_name="judge",
    )


def test_narrative_that_retells_the_table_gets_full_marks(image_schema: DatasetSchema) -> None:
    grades = grade_extraction(
        _claims(("lung", 1), ("heart", -1), ("ribs", 1)),
        _request(ribs=0.1, heart=-0.2, lung=0.4),
        image_schema,
        "text",
    )
    assert grades.sign_faithfulness == 1.0
    assert grades.rank_correlation == pytest.approx(1.0)
    assert grades.coverage == 1.0
    assert grades.hallucination_count == 0


def test_each_kind_of_error_lowers_its_own_grade(image_schema: DatasetSchema) -> None:
    """The heart counts against the prediction, the order is reversed and the ribs are left out."""
    grades = grade_extraction(
        _claims(("heart", 1), ("lung", 1), invented=2),
        _request(ribs=0.3, heart=-0.2, lung=0.4),
        image_schema,
        "text",
    )
    assert grades.sign_faithfulness == 0.5
    assert grades.rank_correlation == pytest.approx(-1.0)
    assert grades.coverage == pytest.approx(2 / 3)
    assert grades.hallucination_count == 2


def test_coverage_counts_the_segments_the_prompt_shows(image_schema: DatasetSchema) -> None:
    """With k=1, the tie widens the cut to lung and heart. The ribs are not among them."""
    grades = grade_extraction(
        _claims(("lung", 1), ("ribs", 1)),
        _request(ribs=0.1, heart=-0.4, lung=0.4),
        image_schema,
        "text",
        k=1,
    )
    assert grades.coverage == 0.5


def test_segments_have_no_value_to_compare(image_schema: DatasetSchema) -> None:
    claims = _claims(("lung", 1))
    claims.features["lung"].value = 0.4  # the judge may cite the importance as a value
    grades = grade_extraction(claims, _request(lung=0.4), image_schema, "text")
    assert grades.value_faithfulness is None
