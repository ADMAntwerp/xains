# `xains`

[![PyPI version](https://img.shields.io/pypi/v/xains.svg)](https://pypi.org/project/xains/)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://github.com/ADMAntwerp/xains/actions/workflows/ci.yml/badge.svg)](https://github.com/ADMAntwerp/xains/actions/workflows/ci.yml)

[![Python](https://img.shields.io/pypi/pyversions/xains.svg)](https://pypi.org/project/xains/)
[![Downloads](https://static.pepy.tech/badge/xains)](https://pepy.tech/project/xains)

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Last commit](https://img.shields.io/github/last-commit/ADMAntwerp/xains)](https://github.com/ADMAntwerp/xains/commits/master)
[![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Code of Conduct](https://img.shields.io/badge/code%20of%20conduct-Contributor%20Covenant-blue.svg)](CODE_OF_CONDUCT.md)

<!-- TODO (add as each service comes online for ADMAntwerp/xains):
[![codecov](https://codecov.io/gh/ADMAntwerp/xains/branch/master/graph/badge.svg)](https://codecov.io/gh/ADMAntwerp/xains)
[![Read the Docs](https://readthedocs.org/projects/xains/badge/?version=latest)](https://xains.readthedocs.io/en/latest/)
-->

`xains` generates explainable AI (XAI) Narratives - hence the name. It turns technical XAI outputs, feature-importance attributions (SHAP or LIME) and counterfactuals (like DiCE), into clear natural-language narrative that makes the model's decision understandable to a broad audience.

## Installation
`xains` is intended to work with **Python 3.11 and above**.
Installation can be done via `pip` :
```sh
pip install xains
```

Or via `uv` :

```sh
uv add xains
```

The core depends only on `pydantic`. Optional features come as extras:

| Extra | Installs | Enables |
| --- | --- | --- |
| `anthropic` | `anthropic` | `AnthropicProvider` |
| `openai` | `openai` | `OpenAIProvider`, `OpenRouterProvider`, `OpenAICompatibleProvider`, `LocalServerProvider` |
| `local` | `torch`, `transformers`, `accelerate` | `LocalModelProvider` |
| `narrativity` | `nltk`, `scipy` | `grade_narrativity` and the seven narrativity metrics |
| `perplexity-hf` | `torch`, `transformers` | `HuggingFacePerplexityProvider` |
| `perplexity-api` | `openai` | `OpenAICompatibleEchoProvider` |
| `textstat` | `textstat` | `readability` |
| `image` | `pillow` | the saliency map in `render_narrative` |
| `dotenv` | `python-dotenv` | loading API keys from a `.env` file |
| `notebook` | the extras above that the notebooks use, plus `jupyter`, `shap`, `scikit-learn`, `pandas`, `dice-ml`, `huggingface-hub` | the notebooks in `notebooks/` |
| `dev` | test, lint and type-check tools | development |

The quickstart below calls Claude, so it needs the `anthropic` extra:

```sh
pip install "xains[anthropic]"
```

The narrativity metrics also need NLTK data, downloaded once:

```sh
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng cmudict
```

## Quickstart

Imagine a classifier flagged this applicant as a likely default. The raw feature importances (for example from SHAP) are: `{debt_to_income: +0.37, salary: -0.21, age: -0.12}`. Accurate, but is that understandable to a broad audience? `xains` turns it into a narrative.

`xains` needs three things: a `schema` (what the features and target mean), a `request` (this instance plus its importances), and an `explainer` (which model verbalizes it).

This example calls the Anthropic API and needs `ANTHROPIC_API_KEY`. The [documentation](https://xains.readthedocs.io) has a quickstart that runs offline, without an API key.

```python
import xains
import xains.prompts

schema = xains.DatasetSchema(
    modality=xains.Modality.TABULAR,
    name="credit_risk",
    description="Predicts 24-month default on personal loans.",
    target=xains.TargetSchema(
        name="default",
        description="Whether the applicant defaulted.",
        classes={0: "Repaid", 1: "Defaulted"},
    ),
    features=[
        xains.FeatureSchema(
            name="age", dtype="numeric", unit="years", description="Applicant age at application."
        ),
        xains.FeatureSchema(
            name="salary", dtype="numeric", unit="EUR", description="Annual gross salary."
        ),
        xains.FeatureSchema(
            name="debt_to_income", dtype="numeric", description="Debt-to-income ratio."
        ),
    ],
)

request = xains.TabularExplanationRequest(
    features={"age": 29, "salary": 52000, "debt_to_income": 0.41},
    prediction=xains.Prediction(predicted_class=1, probabilities={0: 0.2, 1: 0.8}),
    contributions=[
        xains.TabularContribution(name="debt_to_income", value=0.41, importance=0.37),
        xains.TabularContribution(name="salary", value=52000, importance=-0.21),
        xains.TabularContribution(name="age", value=29, importance=-0.12),
    ],
)

llm = xains.AnthropicProvider(model="claude-haiku-4-5", max_tokens=512)
explainer = xains.Explainer(
    schema=schema,
    generator=xains.LLMNarrativeGenerator(
        prompt_template=xains.prompts.FeatureImportanceTabularPromptTemplate(),
        llm=llm,
    ),
    config=xains.ExplanationConfig(
        mode="feature_importance",
        audience="end_user",
        max_length_words=40,
        extract_narrative=True,
    ),
    judge_llm=llm,  # required when extract_narrative=True
)

result = explainer.explain(request)
print(result.text)
```

One run produced this XAIN (XAI narrative). LLM output varies from run to run:

```text
Your profile indicates elevated default risk. A debt-to-income ratio of 0.41
substantially increases this concern, signaling that your debt obligations
consume a meaningful portion of earnings. Although your salary of EUR 52,000
and relatively young age of 29 provide some protective factors that work
against default, they ultimately prove insufficient to offset the debt burden
weighing on your financial stability.
```

### Scoring the narrative

A narrative is only useful if it is faithful to the attributions and reads well. `xains` scores both. `grade_extraction` checks the claims the narrative makes against the input attributions - sign, value, and rank fidelity, coverage, and hallucination count:

```python
grades = xains.grade_extraction(
    extraction=result.narrative_extraction,
    request=request,
    schema=schema,
    narrative_text=result.text,
    k=5,
)
print(xains.render_grades(extraction=grades))
```

For the narrative above, the judge's extraction gave these grades. The judge is an LLM too, so they can vary:

```text
Verbalization fidelity
  sign_faithfulness ↑: 1.00
  value_faithfulness ↑: 1.00
  rank_correlation ↑: 1.00
  coverage ↑: 1.00
  hallucination_count ↓: 0
```

Arrows mark the desired direction for each metric (`↑` higher is better, `↓` lower is better). `render_grades` also accepts a `narrativity=` argument and emits a second `Narrativity` section.

`grade_narrativity` scores how well the text reads as a narrative, using the metrics from Cedro & Martens 2026. It needs the `narrativity` extra, the NLTK data above, and a perplexity provider. `HuggingFacePerplexityProvider` runs a Hugging Face model locally (`perplexity-hf` extra), and `OpenAICompatibleEchoProvider` uses any OpenAI-compatible completions endpoint that returns prompt logprobs, such as Together (`perplexity-api` extra). This example runs GPT-2 locally:

```python
ppl = xains.HuggingFacePerplexityProvider(model_name="gpt2")
narrativity = xains.grade_narrativity(result.text, ppl)
print(xains.render_grades(narrativity=narrativity, scored_only=True))
```

For the narrative above, this prints:

```text
Narrativity
  csr ↑: -0.12
  dcpr ↓: 4.14
  ccpr ↓: 1600.35
  cecpr ↓: None
  fdr ↑: 0.24
  ttcpr ↓: 6.52
  vcpr ↓: 177.82
```

`cecpr` is `None` because the narrative uses no cause-effect marker such as "because" or "therefore". The values depend on the perplexity model, so compare narratives graded with the same one.

These are the seven Cedro & Martens 2026 narrativity metrics. `scored_only=True` hides the nine auxiliary primitives (`ppl_ordered`, `ttr`, `n_sentences`, ...) which `grade_narrativity` also captures for paper replication; omit the flag to see them.

### End-to-end notebooks

- **Feature-importance** ([`notebooks/feature_importance_narratives.ipynb`](notebooks/feature_importance_narratives.ipynb)): load German Credit, train a RandomForest, compute SHAP, generate the narrative, extract structured claims, and score verbalization fidelity and narrativity.
- **Counterfactual** ([`notebooks/counterfactual_narratives.ipynb`](notebooks/counterfactual_narratives.ipynb)): generate a counterfactual with DiCE, verbalize it two ways, and score change-fidelity, coverage, and invented features.
- **Hybrid** ([`notebooks/hybrid_narratives.ipynb`](notebooks/hybrid_narratives.ipynb)): compute both SHAP contributions and a DiCE counterfactual on one model's prediction, generate a two-section narrative, run dual extraction, and score both halves with `grade_hybrid`.
- **Segment attribution** ([`notebooks/segment_attribution_narratives.ipynb`](notebooks/segment_attribution_narratives.ipynb)): load two ImageNet photos with their saliency maps and named segments, build the segment attribution tables, generate the narratives, score verbalization fidelity, and show a narrative with or without the photo and the map.

### API keys

The remote LLM providers need API keys (set them in your environment or a `.env` file; see `.env.example`).

## Choosing a model

Any `LLMProvider` drops into `xains.LLMNarrativeGenerator(llm=...)` - pick the provider for the model you want:

```python
import xains

# Anthropic (reads ANTHROPIC_API_KEY)
llm = xains.AnthropicProvider(model="claude-haiku-4-5", max_tokens=512)

# OpenAI (reads OPENAI_API_KEY)
llm = xains.OpenAIProvider(model="gpt-4o-mini", max_tokens=512)

# OpenRouter - Llama, and many others (reads OPENROUTER_API_KEY)
llm = xains.OpenRouterProvider(model="meta-llama/llama-3.3-70b-instruct", max_tokens=512)

# Any OpenAI-compatible endpoint (Together, Groq, vLLM, ...) - set base_url + the env var to read
llm = xains.OpenAICompatibleProvider(
    base_url="https://api.together.xyz/v1",
    api_key_env_var="TOGETHER_API_KEY",
    model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
    max_tokens=512,
)
# Local model on your own GPU via a local server (no API key, no hosted API)
llm = xains.LocalServerProvider(model="llama3.1", server="ollama", max_tokens=512)
```

### Running local models
Run open models on your own GPU with no hosted API and no API key. There are two ways, and both work for generation and scoring (pass the provider as `llm=` and `judge_llm=`).
**Option 1 - a local server (`LocalServerProvider`).** You run a local OpenAI-compatible server ([Ollama](https://ollama.com), [vLLM](https://docs.vllm.ai), or LM Studio) and `xains` talks to it over HTTP. The server loads and manages the model.
```sh
ollama serve
ollama pull llama3.1
```
```python
import xains

# Name your server, "ollama", "vllm" or "lmstudio" (resolves to its default local endpoint):
llm = xains.LocalServerProvider(model="llama3.1", server="ollama", max_tokens=512)
# Or any OpenAI-compatible endpoint by URL:
llm = xains.LocalServerProvider(
    model="qwen2.5", base_url="http://localhost:8000/v1", max_tokens=512
)
```
This uses the `openai` extra: `pip install "xains[openai]"`.
**Option 2 - in-process weights (`LocalModelProvider`).** `xains` loads the HuggingFace model directly in your Python process with `transformers`, no separate server. Good for a self-contained pipeline.
```python
import xains

llm = xains.LocalModelProvider(model="meta-llama/Llama-3.1-8B-Instruct")
# Greedy by default; set do_sample=True for sampled variety.
```
The model loads on your GPU (`device_map="auto"`) at construction and must be an instruct/chat model. This uses the `local` extra: `pip install "xains[local]"` (torch, transformers, accelerate).

## Citing

If you use `xains` in your work, please cite it. The citation metadata is in [`CITATION.cff`](CITATION.cff), and GitHub offers it under "Cite this repository". The [documentation](https://xains.readthedocs.io) also lists the papers behind the metrics.

## License

MIT - see [`LICENSE`](LICENSE).
