# Tutorials

Three notebooks run the whole workflow on the German Credit data. Each trains a random
forest, computes the explanation upstream (SHAP values, a DiCE counterfactual, or both), has
an LLM write the narrative and grades it. A fourth notebook does the same for the
classification of two ImageNet photos. Their explanations are saliency maps averaged over named
segments, and the maps and the segments were computed beforehand.

:::{important}
The notebooks are shown with their stored outputs. They are not executed when this
documentation is built, because they call paid APIs. All four need `ANTHROPIC_API_KEY`, for
Claude as writer and judge: Haiku 4.5 in the German Credit notebooks and Sonnet 5.5 in the
image notebook. The feature-importance notebook also needs
`TOGETHER_API_KEY`, for the perplexity model of the narrativity metrics.

The stored outputs of the German Credit notebooks come from runs in June and July 2026, before
the 0.2.0 release. Since then, `coverage`, `rank_correlation` and `value_faithfulness` have
been corrected (see the {doc}`changelog <../project/changelog>`), so a new run can report
different grades, apart from the usual variation in LLM output.
:::

To run them, install the `notebook` extra from a clone of the repository, put the keys in a
`.env` file (the notebooks load it with `python-dotenv`, and `.env.example` lists the
variables) and start Jupyter in `notebooks/`, because the notebooks read their files in
`data/` relative to it.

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
generated/segment_attribution_narratives
```

## Data

The German Credit notebooks use a 30-row sample of the Statlog (German Credit Data) dataset
{cite:p}`hofmann1994german` from the UCI Machine Learning Repository, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[doi:10.24432/C5NC77](https://doi.org/10.24432/C5NC77). The sample was drawn from the OpenML
copy of the dataset, `credit-g`, by `scripts/generate_german_credit_sample.py`.
`notebooks/data/README.md` describes how.

The image notebook uses two photos from the validation set of ImageNet
{cite:p}`russakovsky2015imagenet`. ImageNet shares its photos for non-commercial research and
education only, so the notebook downloads the photos when it runs, and the stored outputs leave
them out. The saliency maps and segments of the photos are in the repository, and
`notebooks/data/README.md` describes them too.
