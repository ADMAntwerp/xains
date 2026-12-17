"""User-facing knobs for the Explainer.

Deployment-wide settings (audience, tone, length, mode) live here. Per-call
inputs (features, prediction, attributions) live in ``types.py``. Keeping
these separate means the same Explainer can run many requests without
rebuilding.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from xains.types import ExplanationMode

# Audience and Tone are open vocabularies: any string is accepted and passed
# through to the prompt. The listed values are common suggestions that editors
# surface as autocomplete; a custom value such as "regulator" or "playful" is valid.
Audience = Literal["technical", "business", "end_user"] | str
Tone = Literal["neutral", "empathetic", "formal"] | str


# Verbatim multi-line paper-quote (Cedro & Martens 2026). The rule sentences exceed
# the line-length limit on purpose — wrapping would alter the LLM-facing text — so
# E501 is suppressed for this file via [tool.ruff.lint.per-file-ignores] in pyproject.toml.
#: Default ``ExplanationConfig.narrative_rules``, the four narrative rules of Cedro and
#: Martens (2026).
DEFAULT_NARRATIVE_RULES = """Generate a narrative explanation (an XAI Narrative) based on the following rules:
1. An XAI Narrative should establish a continuous structure by following a clear narrative arc with a beginning, middle, and end, while using explicit linguistic connectives so that individual events can be seen in the perspective of the others.
2. An XAI Narrative should explicitly identify the underlying cause-effect mechanisms to clarify why the system made a particular prediction.
3. An XAI Narrative should explain model's prediction with linguistic fluency, avoiding repetitive, list-like structures.
4. An XAI Narrative should use a lexically diverse vocabulary with an emphasis on active verbs to express how specific features influence the final prediction."""


class ExplanationConfig(BaseModel):
    """Knobs governing how the Explainer talks to the LLM."""

    model_config = ConfigDict(extra="forbid")

    audience: Audience = "end_user"
    """Who the narrative is for. The prompt templates pass it to the LLM verbatim,
    so any string works. The templated generators ignore it."""
    language: str = "en"
    """Language for the narrative. Not used yet. The tabular prompt templates, the
    templated generators, claim extraction and the metrics ignore it. A custom
    ``PromptTemplate`` can read it from the ``config`` passed to ``render()``."""
    max_length_words: int = Field(default=150, gt=0)
    """Word limit the prompt templates ask the LLM to stay under. The templated
    generators ignore it."""
    tone: Tone = "neutral"
    """Tone of the narrative. The prompt templates pass it to the LLM verbatim, so
    any string works. The templated generators ignore it."""

    top_k_features: int = Field(default=5, gt=0)
    """How many contributions, those with the largest ``abs(importance)``, the
    feature-importance and hybrid prompt templates show the LLM. They also keep
    the contributions tied with the k-th one. ``TemplatedNarrativeGenerator`` and
    ``TemplatedHybridGenerator`` take exactly k. Pass the same value as ``k`` to
    ``grade_extraction`` or ``grade_hybrid``."""

    mode: ExplanationMode
    """Whether the narrative explains the feature-importance contributions
    (``"feature_importance"``), the counterfactual (``"counterfactual"``) or both
    (``"feature_importance_counterfactual"``). ``Explainer`` checks that the
    request has what the mode needs and runs the matching claim extraction. Pair
    it with a generator that writes the same kind of narrative."""

    run_guardrails: bool = True
    """Run the guardrails. ``LLMNarrativeGenerator`` then checks that the
    narrative names the predicted class, and ``Explainer`` extracts the
    narrative's claims if ``extract_narrative`` is also on."""
    extract_narrative: bool = True
    """Extract the narrative's claims with the ``judge_llm`` for grading. It takes
    effect only when ``run_guardrails`` is on, and ``Explainer`` then requires a
    ``judge_llm``."""

    narrative_rules: str = DEFAULT_NARRATIVE_RULES
    """Rules the prompt templates insert into the system prompt through the
    ``{narrative_rules}`` placeholder. The templated generators ignore them."""
