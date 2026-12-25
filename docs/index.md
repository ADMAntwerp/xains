# xains

**Grade natural-language narratives against the explanations they verbalize, and generate them.**

`xains` checks whether a narrative says what a pre-computed explanation says. The explanation
is a set of signed per-feature attributions (for example SHAP or LIME values), a
counterfactual instance (for example from DiCE), or both. A judge LLM extracts the
narrative's claim about each feature into a typed record, and deterministic metrics compare
the claims with the explanation: is each effect's direction right, are the cited values
right, is the order of importance kept, are the top features covered, and is any feature
invented? Further metrics score how well the text reads as a narrative. To have narratives
to grade, `xains` also generates them, with an LLM through an editable prompt template or
with deterministic templates that serve as baselines.

```bash
pip install xains
```

## Statement of need

Explanation methods such as SHAP {cite:p}`lundberg2017unified`, LIME {cite:p}`ribeiro2016should`
and DiCE {cite:p}`mothilal2020explaining` describe a prediction with numbers. Large language
models increasingly turn these numbers into readable narratives {cite:p}`martens2025tell`, but
a narrative can misstate its explanation: it can reverse an effect, cite a wrong value,
reorder features or mention a feature that the explanation does not contain. Methods for
this evaluation are published: an LLM extracts the rank, sign and value claimed for each
feature and compares them with the explanation {cite:p}`ichmoukhamedov2024good`, and seven
metrics score how well the text reads as a narrative {cite:p}`cedro2026narrativity`. `xains`
turns them into typed, tested functions that grade narratives from any LLM, prompt or
template in the same way.

`xains` is for researchers who benchmark explanation generators and for practitioners who
audit narratives before they reach users. It measures **verbalization fidelity**: whether the
text reflects the explanation it was given. It does not measure attribution faithfulness,
whether the explanation reflects the model, which is a property of the upstream explainer.

`xains` is not an explainer. It never trains or runs the model being explained, never computes
attributions and never searches for counterfactuals. It consumes the outputs of SHAP, LIME,
DiCE and similar tools as plain data. Tabular data is supported end to end, and so are
feature-importance explanations for images, given as a saliency map and named segments.

::::{grid} 1 2 2 3
:gutter: 2

:::{grid-item-card} Install
:link: getting-started/installation
:link-type: doc
The core needs only `pydantic`. LLM providers and narrativity metrics are optional extras.
:::

:::{grid-item-card} Quickstart (no API key)
:link: getting-started/quickstart
:link-type: doc
Generate, extract and grade offline, then swap in a real model.
:::

:::{grid-item-card} Grading
:link: user-guide/grading
:link-type: doc
How claims are extracted, and the definition of every metric.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc
Every public class and function.
:::

:::{grid-item-card} Tutorials
:link: tutorials/index
:link-type: doc
SHAP, DiCE and Claude on the German Credit data.
:::

:::{grid-item-card} Cite
:link: project/citing
:link-type: doc
The software and the method papers.
:::
::::

The source code is on [GitHub](https://github.com/ADMAntwerp/xains) and releases are on
[PyPI](https://pypi.org/project/xains/). The package is MIT-licensed.

```{toctree}
:hidden:
:caption: Getting started
:maxdepth: 1

getting-started/installation
getting-started/quickstart
getting-started/concepts
```

```{toctree}
:hidden:
:caption: User guide
:maxdepth: 1

user-guide/inputs
user-guide/modes
user-guide/grading
user-guide/narrativity
user-guide/providers
```

```{toctree}
:hidden:
:caption: Tutorials
:maxdepth: 1

tutorials/index
```

```{toctree}
:hidden:
:caption: Reference
:maxdepth: 2

api/index
```

```{toctree}
:hidden:
:caption: Design
:maxdepth: 1

design
decisions/index
```

```{toctree}
:hidden:
:caption: Project
:maxdepth: 1

project/support
project/citing
project/changelog
project/contributing
project/code-of-conduct
references
```
