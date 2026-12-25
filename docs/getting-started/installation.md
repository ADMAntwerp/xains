# Installation

`xains` supports Python 3.11 to 3.14. The core library depends only on
[pydantic](https://docs.pydantic.dev/), and everything else is an optional extra.

::::{tab-set}
:::{tab-item} pip
```bash
pip install xains
```
:::
:::{tab-item} uv
```bash
uv add xains
```
:::
::::

The core install is enough for the {doc}`quickstart`, the templated generators and every
verbalization-fidelity metric. The generator and judge LLMs come from the provider extras
below, or from {doc}`a provider class you write <../user-guide/providers>`.

## Optional extras

Install extras in brackets, for example `pip install "xains[anthropic,narrativity]"`.
A class or function whose extra is missing can still be imported. Using it raises an
`ImportError` that names the extra to install, with one exception:
{func}`~xains.grade_narrativity` returns `None` for the metrics whose packages are missing.

| Extra | Packages | Enables |
| --- | --- | --- |
| `anthropic` | `anthropic>=0.96,<1.0` | {class}`~xains.AnthropicProvider` |
| `openai` | `openai>=1.30,<2` | {class}`~xains.OpenAIProvider`, {class}`~xains.OpenRouterProvider`, {class}`~xains.OpenAICompatibleProvider` and {class}`~xains.LocalServerProvider` |
| `local` | `accelerate>=0.30,<2`, `torch>=2.0,<3`, `transformers>=4.40,<5` | {class}`~xains.LocalModelProvider` |
| `narrativity` | `nltk>=3.9,<4`, `scipy>=1.13,<2` | {func}`~xains.grade_narrativity` and the seven narrativity metrics |
| `perplexity-hf` | `transformers>=4.40,<5`, `torch>=2.0,<3` | {class}`~xains.HuggingFacePerplexityProvider` |
| `perplexity-api` | `openai>=1.30,<2` | {class}`~xains.OpenAICompatibleEchoProvider` |
| `textstat` | `textstat>=0.7,<1` | {func}`~xains.readability` |
| `image` | `pillow>=11,<14` | The saliency map in {func}`~xains.render_narrative` |
| `dotenv` | `python-dotenv>=1.0` | `load_dotenv()` for keeping API keys in a `.env` file. `xains` never reads `.env` itself. |
| `notebook` | `xains[anthropic,openai,narrativity,image,dotenv]`, `jupyter>=1.1,<2`, `shap>=0.46,<1`, `scikit-learn>=1.5,<2`, `pandas>=2.2,<3`, `dice-ml>=0.12,<1`, `huggingface-hub>=0.34,<3` | Everything the four {doc}`tutorial notebooks <../tutorials/index>` use |
| `dev` | `pytest>=8.0`, `pytest-cov>=4.1`, `mypy==2.4.1`, `ruff==0.17.7`, `pre-commit>=3.6`, `anthropic>=0.96,<1.0`, `vcrpy>=8.1,<9`, `pytest-recording>=0.13,<0.14`, `textstat>=0.7,<1`, `nltk>=3.9,<4`, `scipy>=1.13,<2`, `transformers>=4.40,<5`, `torch>=2.0,<3`, `openai>=1.30,<2`, `jupyter>=1.1,<2`, `shap>=0.46,<1`, `scikit-learn>=1.5,<2`, `pandas>=2.2,<3`, `pillow>=11,<14` | Running the tests, linters and type checks |

The `dev` extra installs `torch` and `transformers`, so it is large.

## NLTK data

The narrativity metrics split sentences and tag verbs with NLTK, and {func}`~xains.readability`
counts syllables through `textstat`, which uses NLTK's CMU dictionary. Download the data once:

```bash
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng cmudict
```

If the data is missing, `xains` and `textstat` try to download it on first use. Without
network access the download fails and NLTK raises a `LookupError`.

## Development install

```bash
git clone https://github.com/ADMAntwerp/xains.git
cd xains
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

{doc}`../project/support` explains how to run the tests and build this documentation.
