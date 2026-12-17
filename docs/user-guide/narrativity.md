# Narrativity metrics

Verbalization fidelity asks whether a narrative is correct. Narrativity asks whether it reads
as a story, with sentences that build on each other, rather than as a list of facts.
{func}`~xains.grade_narrativity` computes the seven narrativity metrics of
{cite:t}`cedro2026narrativity` from the text alone. It needs no request and no judge, but it
needs a language model that scores perplexity.

```bash
pip install "xains[narrativity,perplexity-hf]"
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng cmudict
```

Then grade any text, here the narrative of an {class}`~xains.ExplanationResult`:

```python
import xains

provider = xains.HuggingFacePerplexityProvider(model_name="gpt2")
grades = xains.grade_narrativity(result.text, provider)
print(xains.render_grades(narrativity=grades, scored_only=True))
```

The values depend on the perplexity model. Compare narratives only when they were graded with
the same provider and model.

## Building blocks

Sentences
: The NLTK sentence splitter, which needs the `punkt_tab` data.

Words
: Lowercase runs of the letters a to z. Numbers and punctuation are not words.

`PPL`
: The perplexity of a text, from the perplexity provider.

`r`
: The context progression rate. `xains` computes the perplexity of each prefix of the text
  (the first sentence, the first two, and so on), fits `y = A·exp(-b·x) + C` to these values
  with SciPy, and takes `r = b`.

`Dist2`, `TTR`
: Distinct word bigrams divided by all bigrams, and distinct words divided by all words.

`VR`
: Verbs, words with a Penn Treebank tag starting with `VB` from the NLTK tagger, divided by
  all words. The tagger needs the `averaged_perceptron_tagger_eng` data.

`CR`, `CER`
: Occurrences of the 142 connectives of {cite:t}`das2018constructing`, and of the 19
  cause-effect markers of {cite:t}`cedro2026narrativity`, divided by all words. Matching
  ignores case, respects word boundaries and prefers the longest phrase, so "as a result of"
  counts once. The markers are: accordingly, as a result, as a result of, because, because
  of, consequently, due to, given, given that, hence, in response to, in this way, in turn,
  since, so, so that, thereby, therefore, thus.

## The seven metrics

| Field | Name | Definition | Better | Group |
| --- | --- | --- | --- | --- |
| `csr` | Continuous Structure Rate | `(PPL_shuffled - PPL_ordered) / PPL_ordered` | higher | continuous structure |
| `dcpr` | Diversity-adjusted Context Progression Rate | `r / Dist2²` | lower | continuous structure |
| `ccpr` | Connectives-adjusted Context Progression Rate | `r / CR²` | lower | continuous structure |
| `cecpr` | Cause-Effect-adjusted Context Progression Rate | `r / CER²` | lower | cause-effect |
| `fdr` | Fluency-Diversity Rate | `Dist2² / ln(PPL_ordered)` | higher | linguistic fluency |
| `ttcpr` | Type-Token-adjusted Context Progression Rate | `r / TTR²` | lower | lexical diversity |
| `vcpr` | Verb-adjusted Context Progression Rate | `r / VR²` | lower | lexical diversity |

`PPL_shuffled` is the perplexity of the sentences in a fixed random order (seed 42).
`grade_narrativity` takes `PPL_ordered` from its last prefix, the sentences joined by single
spaces. The standalone functions {func}`~xains.csr`, {func}`~xains.dcpr` and so on each call
the provider again. {func}`~xains.csr` and {func}`~xains.fdr` compute `PPL_ordered` from the
text as given, so their values can differ slightly for text with line breaks between sentences.

{class}`~xains.NarrativityGrades` also keeps the values the metrics are built from:
`ppl_ordered`, `ppl_shuffled`, `decay_constant` (`r`), `dist2`, `ttr`, `vr`, `cr`, `cer` and
`n_sentences`. {func}`~xains.render_grades` prints them after the metrics, without an arrow,
unless `scored_only=True`.

## When a metric is `None`

Each field is computed on its own and is `None` when it is undefined:

- `csr`: the text has fewer than two sentences, a perplexity is `None`, or `PPL_ordered` is 0.
- `dcpr`, `ccpr`, `cecpr`, `ttcpr`, `vcpr`: `r` is `None`, or the ratio they divide by is 0.
  `r` is `None` when the text has fewer than three sentences, when a perplexity is `None`,
  when the last prefix's perplexity is not lower than the first one's, when the fit fails or
  when it finds `b ≤ 0`. A narrative without a cause-effect marker has `CER = 0`, so its
  `cecpr` is `None`. A narrative without a connective has `ccpr` `None`.
- `fdr`: `PPL_ordered` is `None` or at most 1, or the text has fewer than two words.

With a missing package (NLTK or SciPy), `grade_narrativity` sets the fields that need it to
`None` instead of raising. The standalone functions raise `ImportError`. Missing NLTK data is
different: `xains` tries to download it, and without network access NLTK raises `LookupError`.

## Perplexity providers

| Class | Extra | How it works |
| --- | --- | --- |
| {class}`~xains.HuggingFacePerplexityProvider` | `perplexity-hf` | Runs a causal language model from Hugging Face in your process. Loads it on construction, on CUDA when available. Returns `exp` of the mean token loss. |
| {class}`~xains.OpenAICompatibleEchoProvider` | `perplexity-api` | Calls a `/v1/completions` endpoint with `echo=True` and `logprobs=1`, such as Together. Returns `exp` of minus the mean token log probability. |
| {class}`~xains.DisabledProvider` | none | Returns `None`, so only the text-only values are computed. |

`grade_narrativity` makes at most `N + 1` provider calls for a text of `N` sentences: one per
prefix and one for the shuffled text. Both providers return `None` for empty text, and the
Hugging Face provider also for a text of one token. `HuggingFacePerplexityProvider` cuts
texts longer than `max_length` tokens, by default the model's context size, and warns once.
`OpenAICompatibleEchoProvider` returns `None` when the API call fails, and resolves its key
like the OpenAI-compatible LLM providers (see {doc}`providers`).

```python
provider = xains.OpenAICompatibleEchoProvider(
    "https://api.together.xyz/v1",
    api_key_env_var="TOGETHER_API_KEY",
    model="meta-llama/Meta-Llama-3-8B-Instruct-Lite",
)
```

{cite:t}`cedro2026narrativity` use `meta-llama/Llama-3.1-8B`. It is gated on Hugging Face and
not served by Together's serverless API, so replication runs it locally with
`HuggingFacePerplexityProvider(model_name="meta-llama/Llama-3.1-8B")`. `gpt2` is a small
model for trying the metrics out. To use another backend, write a class with a
`compute(text)` method that returns the perplexity or `None`. It satisfies
{class}`~xains.PerplexityProvider` without subclassing.

## Readability

{func}`~xains.readability` returns the Flesch reading ease of the text from `textstat`, where
higher means easier to read. It needs the `textstat` extra and the NLTK `cmudict` data. It is
not part of `NarrativityGrades`. Its first argument, an extraction, is not used.
