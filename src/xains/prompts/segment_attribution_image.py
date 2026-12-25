"""SegmentAttributionImagePromptTemplate: verbalise an image's segment attributions."""

from xains._substitution import substitute
from xains.config import ExplanationConfig
from xains.prompts._blocks import select_top_contributions
from xains.prompts.base import PromptTemplate
from xains.schema import DatasetSchema
from xains.types import ExplanationRequest, ImageExplanationRequest

#: Default ``system_template`` of ``SegmentAttributionImagePromptTemplate``.
DEFAULT_SYSTEM_TEMPLATE = (
    "You are explaining an image classifier's prediction for the '{target_name}' target. "
    "You cannot see the image. Instead you are given named regions of it, each with an "
    "importance score from an attribution method: a positive score means the region pushed "
    "the model towards the prediction, a negative score means it pushed against it. "
    "Refer to regions by the names given and do not describe any region that is not listed. "
    "Audience: {audience}. Tone: {tone}. "
    "Keep the explanation under {max_length_words} words."
    "\n\n"
    "{narrative_rules}"
)

#: Default ``user_template`` of ``SegmentAttributionImagePromptTemplate``.
DEFAULT_USER_TEMPLATE = (
    "Prediction: {prediction}.\nTop regions by importance magnitude:\n{contributions}"
)

_BUILTIN_NAMES = frozenset(
    {
        "target_name",
        "audience",
        "tone",
        "max_length_words",
        "narrative_rules",
        "prediction",
        "contributions",
    }
)


class SegmentAttributionImagePromptTemplate(PromptTemplate):
    """Render an image's segment attribution table (SAT) for an LLM that does not see the image.

    The request's contributions are the rows of the SAT, as built by
    :func:`~xains.integrations.from_saliency_map`. Prompts and claims name a
    segment by its ``description``, so every segment needs one.

    Segments are selected top-k by ``abs(importance)`` descending. Ties at the
    k-th boundary widen the cut to include all tied segments. The ``rank`` field
    on each contribution is ignored.

    The arguments and built-in placeholders are those of
    :class:`~xains.prompts.FeatureImportanceTabularPromptTemplate`.
    ``{contributions}`` holds one line per segment.
    """

    def __init__(
        self,
        *,
        system_template: str = DEFAULT_SYSTEM_TEMPLATE,
        user_template: str = DEFAULT_USER_TEMPLATE,
        extra_placeholders: dict[str, str] | None = None,
    ) -> None:
        extra = dict(extra_placeholders) if extra_placeholders else {}
        conflicts = sorted(_BUILTIN_NAMES & extra.keys())
        if conflicts:
            raise ValueError(
                f"extra_placeholders may not rebind built-in placeholder names: "
                f"{', '.join(conflicts)}."
            )
        self._system_template = system_template
        self._user_template = user_template
        self._extra = extra

    def render(
        self,
        request: ExplanationRequest,
        schema: DatasetSchema,
        config: ExplanationConfig,
    ) -> tuple[str, str]:
        """Return the ``(system_prompt, user_prompt)`` pair for a feature-importance explanation.

        Raises:
            TypeError: If ``request`` is not an ``ImageExplanationRequest``.
            ValueError: If any segment has no ``description``, the predicted class is
                not in ``schema.target.classes``, or a template holds an unknown
                ``{placeholder}``.
        """
        if not isinstance(request, ImageExplanationRequest):
            raise TypeError(
                f"SegmentAttributionImagePromptTemplate requires an ImageExplanationRequest, "
                f"got {type(request).__name__}."
            )

        # Claim extraction names every segment, also those that the top-k cut leaves out. One
        # without a name must fail here, before the LLM call.
        for c in request.contributions:
            _ = c.name

        predicted_class = request.prediction.predicted_class
        if predicted_class not in schema.target.classes:
            raise ValueError(
                f"Prediction predicted_class={predicted_class!r} is not in schema.target.classes."
            )
        class_label = schema.target.classes[predicted_class]

        lines = []
        for c in select_top_contributions(request.contributions, config.top_k_features):
            sign = "+" if c.importance >= 0 else "-"
            lines.append(f"- {c.name}: importance={sign}{abs(c.importance):g}")

        values: dict[str, str] = {
            "target_name": schema.target.name,
            "audience": config.audience,
            "tone": config.tone,
            "max_length_words": str(config.max_length_words),
            "narrative_rules": config.narrative_rules,
            "prediction": str(class_label),
            "contributions": "\n".join(lines),
        }
        values.update(self._extra)

        system = substitute(self._system_template, values)
        user = substitute(self._user_template, values)
        return system, user
