"""Unit tests for coverage and hallucination_count metrics.

Coverage counts the top-k contributions by ``abs(importance)`` (ties at the
k-th boundary widen the cut), which is exactly the set the prompt templates
show the generator. See ADR 0045.
"""

import random

import pytest

from xains import (
    DatasetSchema,
    ExplanationConfig,
    FeatureClaim,
    FeatureSchema,
    Modality,
    NarrativeExtraction,
    Prediction,
    TabularContribution,
    TabularExplanationRequest,
    TargetSchema,
)
from xains.metrics import coverage, hallucination_count
from xains.prompts import FeatureImportanceTabularPromptTemplate

# ------------------------------------------------------ helpers


def _request(*contribs: tuple[str, float]) -> TabularExplanationRequest:
    """Build a request from (name, importance) pairs."""
    return TabularExplanationRequest(
        features={name: 1 for name, _ in contribs},
        prediction=Prediction(predicted_class=1),
        contributions=[
            TabularContribution(name=name, value=1, importance=imp) for name, imp in contribs
        ],
    )


def _schema(*names: str) -> DatasetSchema:
    return DatasetSchema(
        modality=Modality.TABULAR,
        name="test",
        description="test",
        target=TargetSchema(name="t", description="d", classes={0: "A", 1: "B"}),
        features=[FeatureSchema(name=n, dtype="numeric", description=f"feat {n}") for n in names],
    )


def _claim(name: str, *, rank: int) -> FeatureClaim:
    return FeatureClaim(rank=rank, sign=1, narrative_name=name, resolved_to=name)


def _hallucination(name: str, *, rank: int) -> FeatureClaim:
    return FeatureClaim(rank=rank, sign=1, narrative_name=name, resolved_to=None)


def _extraction(
    features: dict[str, FeatureClaim],
    hallucinations: list[FeatureClaim] | None = None,
) -> NarrativeExtraction:
    return NarrativeExtraction(
        features=features,
        hallucinations=hallucinations or [],
        prompt_version="2",
        model_name="test",
    )


def _mentioning(*names: str) -> NarrativeExtraction:
    """Extraction that resolves exactly ``names``, in narrative order."""
    return _extraction(features={n: _claim(n, rank=i) for i, n in enumerate(names, start=1)})


def _names_in_prompt(request: TabularExplanationRequest, schema: DatasetSchema, k: int) -> set[str]:
    """Feature names listed in the rendered feature-importance prompt."""
    config = ExplanationConfig(mode="feature_importance", top_k_features=k)
    _, user = FeatureImportanceTabularPromptTemplate().render(request, schema, config)
    return {line[2:].split(" = ")[0] for line in user.splitlines() if line.startswith("- ")}


# ------------------------------------------------------ coverage


def test_coverage_full_when_all_top_k_mentioned() -> None:
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.3))
    # top-3 = {a, b, c}, all mentioned.
    assert coverage(_mentioning("a", "b", "c"), req, k=3) == 1.0


def test_coverage_partial() -> None:
    req = _request(("a", 0.4), ("b", 0.3), ("c", 0.2), ("d", 0.1))
    # top-4 = {a, b, c, d}, 2 mentioned -> 0.5.
    assert coverage(_mentioning("a", "b"), req, k=4) == 0.5


def test_coverage_zero_when_no_resolved_features() -> None:
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.3))
    assert coverage(_extraction(features={}), req, k=3) == 0.0


def test_coverage_never_exceeds_one_when_more_features_than_k_are_mentioned() -> None:
    """Three mentioned features with k=2 used to score 1.5."""
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.3))
    # top-2 = {a, b}, both mentioned. c is outside top-k and does not count.
    assert coverage(_mentioning("a", "b", "c"), req, k=2) == 1.0


def test_coverage_counts_the_top_attribution_not_any_schema_feature() -> None:
    """With k=1, mentioning only a low-ranked feature used to score 1.0."""
    req = _request(("debt_to_income", 0.6), ("age", -0.1))
    assert coverage(_mentioning("age"), req, k=1) == 0.0
    assert coverage(_mentioning("debt_to_income"), req, k=1) == 1.0


def test_coverage_resolved_features_outside_top_k_do_not_count() -> None:
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.1))
    # top-2 = {a, b}. a counts, c does not -> 1/2.
    assert coverage(_mentioning("a", "c"), req, k=2) == 0.5


def test_coverage_ignores_hallucinations() -> None:
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.3))
    ext = _extraction(
        features={"a": _claim("a", rank=1)},
        hallucinations=[
            _hallucination("ghost1", rank=2),
            _hallucination("ghost2", rank=3),
        ],
    )
    # 1 of top-3 -> 1/3.
    assert coverage(ext, req, k=3) == pytest.approx(1.0 / 3.0)


def test_coverage_ties_at_the_k_th_boundary_widen_the_denominator() -> None:
    # |b| == |c| == 0.3 ties at the k=2 boundary, so top-k = {a, b, c}.
    req = _request(("a", 0.5), ("b", 0.3), ("c", -0.3), ("d", 0.1))
    assert coverage(_mentioning("a", "b"), req, k=2) == pytest.approx(2.0 / 3.0)
    assert coverage(_mentioning("a", "b", "c"), req, k=2) == 1.0
    assert coverage(_mentioning("d"), req, k=2) == 0.0


def test_coverage_no_widening_when_the_tie_is_below_the_boundary() -> None:
    # The tie between c and d sits below the k=2 cut, so top-k = {a, b}.
    req = _request(("a", 0.5), ("b", 0.4), ("c", 0.2), ("d", 0.2))
    assert coverage(_mentioning("a", "b"), req, k=2) == 1.0


def test_coverage_k_larger_than_number_of_contributions() -> None:
    req = _request(("a", 0.5), ("b", 0.4))
    # k=10 but only two contributions -> top-k = {a, b}.
    assert coverage(_mentioning("a"), req, k=10) == 0.5
    assert coverage(_mentioning("a", "b"), req, k=10) == 1.0


def test_coverage_zero_when_request_has_no_contributions() -> None:
    req = TabularExplanationRequest(
        features={"a": 1}, prediction=Prediction(predicted_class=1), contributions=[]
    )
    assert coverage(_mentioning("a"), req, k=3) == 0.0


def test_coverage_invalid_k_raises() -> None:
    req = _request(("a", 0.5))
    ext = _extraction(features={})
    with pytest.raises(ValueError):
        coverage(ext, req, k=0)
    with pytest.raises(ValueError):
        coverage(ext, req, k=-1)


def test_coverage_is_one_for_the_five_features_shown_from_a_20_feature_schema() -> None:
    """Default settings: the prompt shows 5 of 20 features. Covering them scores 1.0.

    This used to score 0.5 (5 of min(10, 20)).
    """
    names = [f"f{i:02d}" for i in range(20)]
    req = _request(*[(n, (i + 1) / 100) for i, n in enumerate(names)])
    k = ExplanationConfig(mode="feature_importance").top_k_features
    shown = _names_in_prompt(req, _schema(*names), k)
    assert len(shown) == 5
    assert coverage(_mentioning(*sorted(shown)), req, k=k) == 1.0


@pytest.mark.parametrize(
    ("contribs", "k"),
    [
        ((("a", 0.5), ("b", 0.4), ("c", 0.3), ("d", 0.2)), 2),  # no ties
        ((("a", 0.5), ("b", 0.3), ("c", -0.3), ("d", 0.1)), 2),  # tie at the boundary
        ((("a", 0.3), ("b", 0.3), ("c", 0.3), ("d", 0.3)), 1),  # all tied
        ((("a", 0.5), ("b", -0.4)), 5),  # k larger than the contributions
    ],
)
def test_coverage_counts_exactly_the_features_the_prompt_shows(
    contribs: tuple[tuple[str, float], ...], k: int
) -> None:
    req = _request(*contribs)
    shown = sorted(_names_in_prompt(req, _schema(*(n for n, _ in contribs)), k))
    # Mentioning every shown feature scores 1.0 ...
    assert coverage(_mentioning(*shown), req, k=k) == 1.0
    # ... and dropping any one of them lowers the score, so each shown feature counts.
    for dropped in shown:
        rest = [n for n in shown if n != dropped]
        assert coverage(_mentioning(*rest), req, k=k) == pytest.approx(len(rest) / len(shown))


def test_coverage_is_always_between_zero_and_one() -> None:
    """Property check over many generated inputs, including ties and duplicates."""
    rng = random.Random(20261216)
    pool = [f"f{i}" for i in range(10)]
    importances = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    for _ in range(1000):
        contribs = [
            (
                rng.choice(pool),
                rng.choice(importances) if rng.random() < 0.5 else rng.uniform(-1, 1),
            )
            for _ in range(rng.randint(0, 8))
        ]
        req = _request(*contribs)
        mentioned = rng.sample(pool, rng.randint(0, len(pool)))
        n_ghosts = rng.randint(0, 3)
        ext = _extraction(
            features={n: _claim(n, rank=i) for i, n in enumerate(mentioned, start=1)},
            hallucinations=[
                _hallucination(f"ghost{j}", rank=len(mentioned) + j) for j in range(1, n_ghosts + 1)
            ],
        )
        k = rng.randint(1, 10)

        result = coverage(ext, req, k=k)

        assert 0.0 <= result <= 1.0
        if contribs:
            assert coverage(_mentioning(*{n for n, _ in contribs}), req, k=k) == 1.0
        else:
            assert result == 0.0


# ------------------------------------------------------ hallucination_count


def test_hallucination_count_zero_when_empty() -> None:
    ext = _extraction(features={})
    assert hallucination_count(ext) == 0


def test_hallucination_count_matches_list_length() -> None:
    ext = _extraction(
        features={"a": _claim("a", rank=1)},
        hallucinations=[
            _hallucination("g1", rank=2),
            _hallucination("g2", rank=3),
            _hallucination("g3", rank=4),
        ],
    )
    assert hallucination_count(ext) == 3
