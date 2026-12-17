# Tutorials

Three notebooks run the whole workflow on the German Credit data. Each trains a random
forest, computes the explanation upstream (SHAP values, a DiCE counterfactual, or both), has
an LLM write the narrative and grades it.

:::{important}
The notebooks are shown with their stored outputs. They are not executed when this
documentation is built, because they call paid APIs. All three need `ANTHROPIC_API_KEY`, for
Claude Haiku 4.5 as writer and judge. The feature-importance notebook also needs
`TOGETHER_API_KEY`, for the perplexity model of the narrativity metrics.

The stored outputs come from runs in June and July 2026, before the 0.2.0 release. Since
then, `coverage`, `rank_correlation` and `value_faithfulness` have been corrected (see the
{doc}`changelog <../project/changelog>`), so a new run can report different grades, apart
from the usual variation in LLM output.
:::

To run them, install the `notebook` extra from a clone of the repository, put the keys in a
`.env` file (the notebooks load it with `python-dotenv`, and `.env.example` lists the
variables) and start Jupyter in `notebooks/`, because the notebooks read
`data/german_credit_sample.csv` relative to it.

```bash
pip install -e ".[notebook]"
cp .env.example .env
cd notebooks
jupyter lab
```

```{toctree}
:maxdepth: 1

generated/feature_importance_narratives
generated/counterfactual_narratives
generated/hybrid_narratives
```

## Data

The notebooks use a 30-row sample of the Statlog (German Credit Data) dataset
{cite:p}`hofmann1994german` from the UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[doi:10.24432/C5NC77](https://doi.org/10.24432/C5NC77). The sample was drawn from the OpenML
copy of the dataset, `credit-g`, by `scripts/generate_german_credit_sample.py`.
`notebooks/data/README.md` describes how.
