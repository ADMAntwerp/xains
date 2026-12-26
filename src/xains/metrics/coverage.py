"""Coverage and hallucination-count metrics."""

from collections.abc import Sequence

from xains.guardrails.types import NarrativeExtraction
from xains.prompts._blocks import select_top_contributions
from xains.types import (
    ImageExplanationRequest,
    RegionContribution,
    TabularContribution,
    TabularExplanationRequest,
)


def coverage(
    extraction: NarrativeExtraction,
    request: TabularExplanationRequest | ImageExplanationRequest,
    k: int,
) -> float:
    """Fraction of the top-k attributed features that the narrative resolved.

    ``top_k`` is the set of features the generator is shown: the ``k``
    contributions in ``request.contributions`` with the largest
    ``abs(importance)``, widened to include every contribution tied with the
    k-th one. This is the same selection the prompt templates use. Then::

        coverage = |resolved features in top_k| / |top_k|

    where the resolved features are the keys of ``extraction.features``.
    Hallucinations and resolved features outside ``top_k`` do not count.
    Pass the ``top_k_features`` the narrative was generated with as ``k``.

    The result is always in ``[0, 1]``. Returns 0.0 when ``top_k`` is empty
    (the request has no contributions). Raises ``ValueError`` when ``k <= 0``
    (caller bug, not degenerate input). See ADR 0045.
    """
    if k <= 0:
        raise ValueError(f"coverage: k must be >= 1; got {k}.")
    contributions: Sequence[TabularContribution | RegionContribution] = request.contributions
    top_k = {c.name for c in select_top_contributions(contributions, k)}
    if not top_k:
        return 0.0
    resolved = sum(1 for name in top_k if name in extraction.features)
    return resolved / len(top_k)


def hallucination_count(extraction: NarrativeExtraction) -> int:
    """Number of unresolved feature mentions in the extraction."""
    return len(extraction.hallucinations)
