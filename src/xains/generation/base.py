"""NarrativeGenerator ABC + GenerationResult dataclass.

A NarrativeGenerator produces a narrative (plus audit metadata) from a
request + schema + config. Post-generation activities that don't depend
on HOW the text was produced (judge-based narrative extraction, grading)
live in ``Explainer`` and consume only the produced text.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from xains.config import ExplanationConfig
from xains.guardrails.types import GuardrailResult
from xains.schema import DatasetSchema
from xains.types import ExplanationRequest


@dataclass(frozen=True)
class GenerationResult:
    """Output of ``NarrativeGenerator.generate()``.

    The LLM path populates all fields, except ``tokens_used`` when the
    provider reports no usage and ``guardrails`` when ``config.run_guardrails``
    is off. The templated generators leave ``prompt``, ``model_name``,
    ``raw_llm_response``, ``tokens_used`` and ``guardrails`` as ``None``. The
    first four describe the LLM call specifically, not "what was generated".
    """

    text: str
    prompt: str | None
    model_name: str | None
    raw_llm_response: str | None
    tokens_used: dict[str, int] | None
    latency_ms: float | None
    guardrails: list[GuardrailResult] | None


class NarrativeGenerator(ABC):
    """Produce a narrative (plus audit metadata) from a request."""

    @abstractmethod
    def generate(
        self,
        request: ExplanationRequest,
        schema: DatasetSchema,
        config: ExplanationConfig,
    ) -> GenerationResult:
        """Return the generated text and the audit envelope around it."""
