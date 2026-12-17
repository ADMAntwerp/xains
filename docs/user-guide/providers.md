# LLM providers

A provider connects `xains` to an LLM. {class}`~xains.LLMNarrativeGenerator` uses one to write
narratives, and {class}`~xains.Explainer` uses the `judge_llm` provider to extract claims. The
generator and the judge can share one provider or use different ones.

## Provider matrix

| Class | Extra | API key | Where the model runs |
| --- | --- | --- | --- |
| {class}`~xains.AnthropicProvider` | `anthropic` | `ANTHROPIC_API_KEY`, read by the `anthropic` SDK | Anthropic API |
| {class}`~xains.OpenAIProvider` | `openai` | `OPENAI_API_KEY` | OpenAI API |
| {class}`~xains.OpenRouterProvider` | `openai` | `OPENROUTER_API_KEY` | OpenRouter |
| {class}`~xains.OpenAICompatibleProvider` | `openai` | the variable named by `api_key_env_var`, `OPENAI_API_KEY` by default | any OpenAI-compatible endpoint, hosted or local |
| {class}`~xains.LocalServerProvider` | `openai` | none | a local server: Ollama, vLLM or LM Studio |
| {class}`~xains.LocalModelProvider` | `local` | none | in your Python process, with `transformers` |
| {class}`~xains.MockLLMProvider` | none | none | nowhere: it returns scripted replies |

The constructor arguments are:

| Class | Required | Optional |
| --- | --- | --- |
| `AnthropicProvider` | `model`, `max_tokens` | `api_key` |
| `OpenAIProvider` | `model`, `max_tokens` | `api_key` |
| `OpenRouterProvider` | `model`, `max_tokens` | `api_key`, `referer`, `title` |
| `OpenAICompatibleProvider` | `base_url`, `model`, `max_tokens` | `api_key`, `api_key_env_var`, `default_headers` |
| `LocalServerProvider` | `model`, `max_tokens`, and either `server` or `base_url` | `api_key` |
| `LocalModelProvider` | `model` | `max_new_tokens` (512), `temperature`, `do_sample` (`False`), `device_map`, `torch_dtype`, and keyword arguments for `model.generate()` |
| `MockLLMProvider` | none | `responses`, `model_name` |

`max_tokens` has no default, so every call through these classes has an explicit length
limit. The OpenAI-compatible classes and `LocalModelProvider` take keyword arguments only.

```python
import xains

llm = xains.AnthropicProvider(model="claude-haiku-4-5", max_tokens=512)
llm = xains.OpenAIProvider(model="gpt-4o-mini", max_tokens=512)
llm = xains.OpenRouterProvider(model="meta-llama/llama-3.3-70b-instruct", max_tokens=512)
llm = xains.OpenAICompatibleProvider(
    base_url="https://api.together.xyz/v1",
    api_key_env_var="TOGETHER_API_KEY",
    model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    max_tokens=512,
)
```

## API keys and errors

- `OpenAIProvider`, `OpenRouterProvider` and `OpenAICompatibleProvider` look up the key when
  they are constructed: `api_key` if given, otherwise the environment variable. Without either
  they raise a `ValueError` that names the variable.
- `AnthropicProvider` passes `api_key` to the `anthropic` SDK client, which it creates on the
  first `generate()` call. With `api_key=None` the SDK reads `ANTHROPIC_API_KEY`.
- `xains` never reads a `.env` file. To keep keys in one, install the `dotenv` extra and call
  `dotenv.load_dotenv()` before creating the providers. The repository's `.env.example` lists
  the variables.
- The SDK is imported on the first `generate()` call, and by `LocalModelProvider` when it is
  constructed. If it is missing, an `ImportError` names the extra to install. Errors from the
  SDKs, such as rate limits, propagate unchanged.

## Local models

Both local options need no API key and work as generator and as judge.

{class}`~xains.LocalServerProvider` talks to a local server that exposes an
OpenAI-compatible `/v1` endpoint. Name a preset with `server`, or give the endpoint with
`base_url`, but not both. The presets are `"ollama"` (`http://localhost:11434/v1`), `"vllm"`
(`http://localhost:8000/v1`) and `"lmstudio"` (`http://localhost:1234/v1`). Local servers
usually ignore the key, so the provider sends a placeholder unless you pass `api_key`.

```bash
ollama pull llama3.1
```

```python
llm = xains.LocalServerProvider(model="llama3.1", server="ollama", max_tokens=512)
llm = xains.LocalServerProvider(
    model="qwen2.5", base_url="http://localhost:8000/v1", max_tokens=512
)
```

{class}`~xains.LocalModelProvider` loads a Hugging Face chat model into your process with
`transformers` when it is constructed, on the GPU if `device_map="auto"` finds one. The
model's tokenizer must have a chat template, so use an instruct or chat model. Decoding is
greedy unless you pass `do_sample=True`.

```python
llm = xains.LocalModelProvider(model="meta-llama/Llama-3.1-8B-Instruct")
```

A judge must answer with JSON in the extraction schema. Small models sometimes return text
that does not parse. The extraction is then `None` and `ExplanationResult.guardrails` holds
an advisory failure with the raw reply, as {doc}`grading` describes.

## Writing your own provider

{class}`~xains.LLMProvider` is a protocol with one method, `generate(system, user)`, which
returns an {class}`~xains.LLMResponse`. Any object with that method works, without
subclassing. `LLMResponse` has the reply `text`, a non-empty `model_name`, and `tokens_used`,
which is `None` or a dict with the keys `"input"`, `"output"` and `"total"`.

```python
import xains


class MyProvider:
    """Adapter for a backend that xains does not ship."""

    def __init__(self, client, model: str) -> None:
        self.client = client
        self.model = model

    def generate(self, system: str, user: str) -> xains.LLMResponse:
        text = self.client.complete(system=system, prompt=user)  # call your backend here
        return xains.LLMResponse(text=text, model_name=self.model)
```

Perplexity models for the narrativity metrics use a separate protocol,
{class}`~xains.PerplexityProvider`. See {doc}`narrativity`.

## Tests without an LLM

{class}`~xains.MockLLMProvider` never touches the network. Give it a list of replies, which
it serves in order and repeats when the list runs out, or a function of the system and user
prompts that returns the reply. With no `responses` it always answers `"mock response"`.

```python
import json

judge = xains.MockLLMProvider(
    responses=[json.dumps({"features": {}, "hallucinations": []})], model_name="test-judge"
)
writer = xains.MockLLMProvider(responses=lambda system, user: "The model predicts Defaulted.")
```

The {doc}`../getting-started/quickstart` uses a scripted judge in the same way.
