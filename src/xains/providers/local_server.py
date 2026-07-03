"""LocalServerProvider: OpenAI-compatible local inference servers.

Talks to a local server that exposes an OpenAI-compatible ``/v1`` endpoint
(Ollama, vLLM, LM Studio) for both generation and scoring. Thin subclass
of :class:`OpenAICompatibleProvider` following the ``OpenRouterProvider``
precedent: resolve config, forward to ``super().__init__``.

Local servers ignore the ``Authorization`` header but the OpenAI SDK requires
a non-empty API key. When ``api_key`` is omitted a placeholder is sent, so
users need not set any environment variable to point ``xains`` at a local
server.
"""

from typing import Literal

from xains.providers.openai_compatible import OpenAICompatibleProvider

_KNOWN_SERVERS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8000/v1",
    "lmstudio": "http://localhost:1234/v1",
}

_LOCAL_API_KEY_PLACEHOLDER = "not-needed"


class LocalServerProvider(OpenAICompatibleProvider):
    """OpenAI-compatible local server preset (Ollama / vLLM / LM Studio).

    Pass either ``server=`` (a known preset name) or ``base_url=`` (an
    explicit endpoint), never both and never neither. Local servers do not
    require an API key; ``api_key`` defaults to a placeholder so the OpenAI
    SDK's non-empty-key requirement is satisfied without any environment
    variable set. If ``api_key`` is passed it is honored.
    """

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        server: Literal["ollama", "vllm", "lmstudio"] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        if (server is None) == (base_url is None):
            raise ValueError(
                "Provide exactly one of `server` (ollama, vllm, lmstudio) or `base_url`."
            )
        resolved_url = base_url if base_url is not None else _KNOWN_SERVERS[server]  # type: ignore[index]
        resolved_key = api_key if api_key is not None else _LOCAL_API_KEY_PLACEHOLDER
        super().__init__(
            base_url=resolved_url,
            model=model,
            max_tokens=max_tokens,
            api_key=resolved_key,
        )
