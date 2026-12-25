"""Per-instance request and response types.

All polymorphic families (contributions, counterfactuals, requests) are
discriminated unions keyed on a ``type`` / ``modality`` field so that
callers can pass any member of the family through a single parameter and
pydantic parses the right concrete model.

See docs/decisions/0003-data-model.md for the rationale.
"""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from xains.schema import Modality

# =========================================================================
# Prediction
# =========================================================================


class Prediction(BaseModel):
    """The model's output for the instance under explanation."""

    model_config = ConfigDict(extra="forbid")

    predicted_class: int | str
    probabilities: dict[int | str, float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    """Model confidence in ``predicted_class``, between 0 and 1. Stored with the
    request but not used yet. The tabular prompt templates, the templated
    generators, claim extraction and the metrics ignore it. A custom
    ``PromptTemplate`` can read it from the ``request`` passed to ``render()``."""


# =========================================================================
# Contributions (polymorphic, discriminated by `type`)
# =========================================================================


class _BaseContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    importance: float
    rank: int | None = Field(default=None, ge=0)
    """Optional rank supplied by the caller. Not used yet. The tabular prompt
    templates, the templated generators, claim extraction and the metrics ignore
    it and order contributions by ``abs(importance)`` where they need an order.
    A custom ``PromptTemplate`` can read it from the ``request`` passed to
    ``render()``."""


class TabularContribution(_BaseContribution):
    """Pre-computed attribution for one tabular feature.

    ``name`` is the feature's name in the schema, ``value`` its value for this
    instance and ``importance`` its signed attribution score from the upstream
    method, for example a SHAP value or a LIME coefficient.
    """

    type: Literal["tabular"] = "tabular"
    name: str = Field(min_length=1)
    value: Any


class TokenContribution(_BaseContribution):
    """Attribution for one token of a text (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    type: Literal["token"] = "token"
    token: str
    span: tuple[int, int]  # character offsets into the original text


class RegionContribution(_BaseContribution):
    """Pre-computed attribution for one region of an image, such as a named segment."""

    type: Literal["region"] = "region"
    region_id: int = Field(ge=0)
    # (x_min, y_min, x_max, y_max) if applicable
    bbox: tuple[int, int, int, int] | None = None
    # A caption or semantic label for the region (text-LLM-friendly).
    description: str | None = None

    @property
    def name(self) -> str:
        """The ``description``, by which prompts and claims refer to the region.

        Raises ``ValueError`` for a region without one.
        """
        if not self.description:
            raise ValueError(
                f"Contribution region_id={self.region_id} has no description to name it by."
            )
        return self.description


class NodeContribution(_BaseContribution):
    """Attribution for one node of a graph (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    type: Literal["node"] = "node"
    node_id: str = Field(min_length=1)
    features: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None


class EdgeContribution(_BaseContribution):
    """Attribution for one edge of a graph (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    type: Literal["edge"] = "edge"
    src: str = Field(min_length=1)
    dst: str = Field(min_length=1)
    edge_type: str | None = None


#: Any contribution type, told apart by its ``type`` field.
Contribution = Annotated[
    TabularContribution
    | TokenContribution
    | RegionContribution
    | NodeContribution
    | EdgeContribution,
    Field(discriminator="type"),
]


# =========================================================================
# Counterfactuals (polymorphic, discriminated by `type`)
# =========================================================================


class _BaseCounterfactual(BaseModel):
    model_config = ConfigDict(extra="forbid")

    predicted_class: int | str
    probabilities: dict[int | str, float] | None = None
    """Class probabilities the model gives the counterfactual. Stored with the
    request but not used yet. The tabular prompt templates, the templated
    generators, claim extraction and the metrics ignore it. A custom
    ``PromptTemplate`` can read it from the ``request`` passed to ``render()``."""
    distance: float | None = Field(default=None, ge=0.0)
    """Distance between the counterfactual and the factual instance, as reported
    by the method that found it. Stored with the request but not used yet. The
    tabular prompt templates, the templated generators, claim extraction and the
    metrics ignore it. A custom ``PromptTemplate`` can read it from the
    ``request`` passed to ``render()``."""
    method: str | None = None  # e.g. "DiCE", "Wachter" — provenance only


class TabularCounterfactual(_BaseCounterfactual):
    """Pre-computed counterfactual for a tabular instance.

    ``predicted_class`` is the class the model predicts for the counterfactual.
    ``features`` holds its feature values, either all of them or only the
    changed ones. When ``changed_features`` is ``None``, the changed features
    are the keys of ``features`` whose value differs from the request's
    ``features``, and every key must exist there. When it is set, the listed
    names count as changed without a value comparison, and each must be a key
    of both ``features`` and the request's ``features``.
    """

    type: Literal["tabular"] = "tabular"
    features: dict[str, Any]
    # If None, the Explainer may compute changed_features as the diff vs the factual.
    changed_features: list[str] | None = None


class TextCounterfactual(_BaseCounterfactual):
    """Pre-computed counterfactual text (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    type: Literal["text"] = "text"
    text: str


class ImageCounterfactual(_BaseCounterfactual):
    """Pre-computed counterfactual image, given by its file path (experimental).

    :class:`~xains.Explainer` supports images only in ``"feature_importance"`` mode,
    which does not use it.
    """

    type: Literal["image"] = "image"
    # Filesystem path to the counterfactual image. We do not pass bytes around in v0.
    image_path: str
    changed_regions: list[int] | None = None


class GraphCounterfactual(_BaseCounterfactual):
    """Pre-computed counterfactual graph, given as changes to the factual graph (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    type: Literal["graph"] = "graph"
    # Changed node features, keyed by node id. Only changed nodes need be present.
    node_features: dict[str, dict[str, Any]] | None = None
    added_edges: list[tuple[str, str]] | None = None
    removed_edges: list[tuple[str, str]] | None = None


#: Any counterfactual type, told apart by its ``type`` field.
CounterfactualInstance = Annotated[
    TabularCounterfactual | TextCounterfactual | ImageCounterfactual | GraphCounterfactual,
    Field(discriminator="type"),
]


# =========================================================================
# Explanation requests (polymorphic, discriminated by `modality`)
# =========================================================================


class _BaseExplanationRequest(BaseModel):
    """Base for per-instance explanation requests.

    ``counterfactual`` carries a SINGLE pre-computed counterfactual (which
    may itself change multiple features), not a list of alternatives. See
    ADR 0031 (supersedes the list-of-instances decision in ADR 0004).
    """

    model_config = ConfigDict(extra="forbid")

    prediction: Prediction
    counterfactual: CounterfactualInstance | None = None
    contrast_class: int | str | None = None
    """Class to contrast the prediction with. Stored with the request but not
    used yet. The tabular prompt templates, the templated generators, claim
    extraction and the metrics ignore it. A custom ``PromptTemplate`` can read it
    from the ``request`` passed to ``render()``."""
    instance_id: str | None = None
    """Caller's identifier for the instance. Stored with the request but not used
    yet, and ``ExplanationResult`` does not carry it. The tabular prompt
    templates, the templated generators, claim extraction and the metrics ignore
    it. A custom ``PromptTemplate`` can read it from the ``request`` passed to
    ``render()``."""


class TabularExplanationRequest(_BaseExplanationRequest):
    """Explanation request for one tabular instance.

    ``features`` holds the instance's raw feature values and ``contributions``
    its pre-computed attributions. ``contributions`` may be empty in
    ``"counterfactual"`` mode. The other modes need at least one, and
    ``Explainer.explain`` raises ``ValueError`` otherwise. ``counterfactual``
    holds at most one pre-computed counterfactual.
    ``xains.integrations.from_feature_importance`` builds a request from a
    mapping of per-feature importance scores.
    """

    modality: Literal[Modality.TABULAR] = Modality.TABULAR
    features: dict[str, Any]
    # May be empty for a counterfactual-only request. Explainer requires at least
    # one contribution in the modes that verbalize attributions.
    contributions: list[TabularContribution] = Field(default_factory=list)


class TextExplanationRequest(_BaseExplanationRequest):
    """Explanation request for one text instance (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    modality: Literal[Modality.TEXT] = Modality.TEXT
    text: str = Field(min_length=1)
    contributions: list[TokenContribution] = Field(min_length=1)


class ImageExplanationRequest(_BaseExplanationRequest):
    """Explanation request for one image.

    ``contributions`` holds the pre-computed attributions of the image's regions.
    Two regions cannot share a ``description``, because prompts, claims and grades
    refer to a region by it. :func:`~xains.integrations.from_saliency_map` builds a
    request from a saliency map and named segments. :class:`~xains.Explainer`
    supports images only in ``"feature_importance"`` mode.
    """

    modality: Literal[Modality.IMAGE] = Modality.IMAGE
    image_path: str = Field(min_length=1)
    saliency_overlay_path: str | None = None
    contributions: list[RegionContribution] = Field(min_length=1)

    @model_validator(mode="after")
    def _descriptions_are_unique(self) -> Self:
        given = [c.description for c in self.contributions if c.description]
        shared = sorted({description for description in given if given.count(description) > 1})
        if shared:
            raise ValueError(
                f"ImageExplanationRequest: several regions share a description: {shared}. "
                f"Prompts, claims and grades refer to a region by it, so each needs its own."
            )
        return self


class GraphExplanationRequest(_BaseExplanationRequest):
    """Explanation request for a prediction on one graph node (experimental).

    The text and graph types are experimental. :class:`~xains.Explainer` does not
    support them yet and raises ``NotImplementedError`` for their schemas.
    """

    modality: Literal[Modality.GRAPH] = Modality.GRAPH
    target_node_id: str = Field(min_length=1)
    subgraph_description: str | None = None
    # Graph contributions can be nodes, edges, or both.
    contributions: list[NodeContribution | EdgeContribution] = Field(min_length=1)


#: Any explanation request type, told apart by its ``modality`` field.
#: ``Explainer`` supports the tabular and the image one.
ExplanationRequest = Annotated[
    TabularExplanationRequest
    | TextExplanationRequest
    | ImageExplanationRequest
    | GraphExplanationRequest,
    Field(discriminator="modality"),
]


# =========================================================================
# Result
# =========================================================================


#: The three explanation modes. ``ExplanationConfig.mode`` takes one of them.
ExplanationMode = Literal[
    "feature_importance", "counterfactual", "feature_importance_counterfactual"
]


class ExplanationResult(BaseModel):
    """Output of ``Explainer.explain``. Includes audit metadata."""

    model_config = ConfigDict(extra="forbid")

    text: str
    mode: ExplanationMode
    prompt: str | None  # the rendered prompt sent to the LLM; None for non-LLM generators
    raw_llm_response: str | None
    model_name: str | None
    tokens_used: dict[str, int] | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    guardrails: "list[GuardrailResult] | None" = None
    narrative_extraction: "NarrativeExtraction | None" = None
    counterfactual_extraction: "CounterfactualExtraction | None" = None
    guardrail_tokens_used: dict[str, int] | None = None


from xains.guardrails.types import (  # noqa: E402
    CounterfactualExtraction,
    GuardrailResult,
    NarrativeExtraction,
)

ExplanationResult.model_rebuild()
