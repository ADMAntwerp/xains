---
title: 'xains: Grading and generating natural-language narratives from explainable AI outputs'
tags:
  - Python
  - explainable AI
  - natural language generation
  - large language models
  - evaluation
authors:
  - name: Mateusz Cedro
    orcid: 0000-0000-0000-0000
    corresponding: true
    affiliation: 1
  - name: David Martens
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - name: 'TODO(author): department, university, country'
    index: 1
    ror: '000000000'
date: 15 December 2026
bibliography: paper.bib
---

<!-- TODO(author): replace the placeholder ORCID 0000-0000-0000-0000 of Mateusz Cedro with their ORCID iD. -->
<!-- TODO(author): replace the placeholder ORCID 0000-0000-0000-0000 of David Martens with their ORCID iD. -->
<!-- TODO(author): replace the affiliation name with the department, university and country, and confirm that it applies to both authors. -->
<!-- TODO(author): replace the placeholder ROR ID 000000000 with the ROR ID of the top-level organisation, or delete the ror line. -->
<!-- TODO(author): update the date to the submission date. -->

# Summary

Explanation methods such as SHAP [@lundberg2017unified], LIME [@ribeiro2016should] and DiCE [@mothilal2020explaining] describe a model's prediction with numbers: a signed importance score per feature, or a counterfactual instance that would change the outcome. Large language models (LLMs) increasingly turn these numbers into readable narratives [@martens2025tell], but a narrative can misstate its explanation by reversing an effect, citing a wrong value, reordering features or mentioning a feature that the explanation does not contain.

`xains` is a Python package for researchers and practitioners who need to check such narratives. Given a pre-computed explanation, an LLM judge extracts the narrative's claims about each feature into typed records, and deterministic metrics compare them with the explanation. `xains` also scores how well the text reads as a narrative and generates narratives, with an LLM or with deterministic templates that serve as baselines. Only tabular data is supported. The package is MIT-licensed and distributed on PyPI.

# Statement of need

Two questions arise when an explanation is put into words. Attribution faithfulness asks whether the attribution reflects the model, a property of the upstream explainer. Verbalization fidelity asks whether the text reflects the explanation it was given, a distinction that @feldhus2023saliency also draw for saliency maps. `xains` addresses only the second question. It never trains or runs the model being explained, computes attributions or searches for counterfactuals, and it consumes the outputs of SHAP, LIME, DiCE and similar tools as plain data.

Methods for this evaluation are published. @ichmoukhamedov2024good use an LLM to extract rank, sign and value claims from narratives and compare them with the SHAP explanation, and @cedro2026narrativity propose seven metrics of narrative quality. The reference code of the former, SHAPnarrative-metrics, is experiment code for that paper, and later studies by @he2026agentic and @vandenbulck2026fairness implement extraction-based checks in their own scripts. `xains` turns these methods into typed, tested functions that grade narratives from any LLM, prompt or template in the same way. It targets researchers who benchmark explanation generators and practitioners who audit narratives before release.

# State of the field

<!-- TODO(author): re-check this section shortly before submission, because the tools and their maintenance status change quickly. -->

The mainstream Python toolkits we examined, including shap, InterpretML [@nori2019interpretml] and Captum [@kokhlikyan2020captum], produce attributions or counterfactuals but do not generate narratives. The GPT explainer of OmniXAI [@yang2022omnixai] verbalized SHAP values and counterfactuals that the library computed itself, with one fixed OpenAI prompt and no evaluation, and its repository was archived in December 2026. XAIstories [@martens2025tell] and contextualSHAP [@dwiyanti2025contextualshap] narrate SHAP outputs without grading them, and XAIstories computes the SHAP values itself. TalkToEBM [@bordt2024data] and the newer EBaMl^[<https://pypi.org/project/ebaml/>] verbalize only Explainable Boosting Machines, a glass-box model class.

Some tools generate and grade. Explingo [@zytek2024explingo] adds an LLM grader that gives rubric scores rather than per-feature claims, declares no license and has not changed since October 2024. narrashap^[<https://pypi.org/project/narrashap/>], first released in October 2026 after `xains` 0.1.0, matches feature names and direction words with keywords and regular expressions, accepts only SHAP input and has an unclear license. Verify-and-refine pipelines such as PONTE [@vineis2026ponte], the two-stage framework of @mermigkis2026twostage and SHAPnarrative-agents [@he2026agentic] check and revise narratives inside research code, whereas `xains` grades narratives and leaves regeneration to the caller.

RAGAS [@es2024ragas] and DeepEval^[<https://github.com/confident-ai/deepeval>] use LLM judges, in the line of FActScore [@min2023factscore] and G-Eval [@liu2023geval], to check whether the claims in a text are supported by a free-text context. They do not compare typed values numerically with an attribution table or a counterfactual, and have no notion of sign, rank or values before and after a change.

We built a new package rather than contribute to these projects for four reasons. Explingo and PONTE declare no license, and SHAPnarrative-metrics, SHAPnarrative-agents and the two-stage framework are experiment code for single papers rather than libraries to extend. Narrators that compute their own explanations or target one model class or toolkit would need a new data model to accept arbitrary pre-computed outputs. narrashap did not exist when `xains` was designed, and its core depends on shap, pandas and NumPy. Grading typed claims as a RAGAS or DeepEval custom metric would tie the grading to a large evaluation stack, whereas the `xains` core depends only on pydantic.

# Software design

`xains` accepts explanations as pydantic models rather than model objects, so it works with any upstream explainer, needs no machine learning framework and can be tested without models. The cost is that users run the explainer themselves. Provider SDKs, transformers, NLTK and SciPy sit in optional extras imported lazily, and a missing extra raises an `ImportError` that names it. The adapter `from_feature_importance` accepts any signed per-feature scores, such as SHAP values or LIME coefficients.

A `DatasetSchema` describes the target classes and each feature's type, unit and categories once per model. A request carries one instance with its feature values and prediction, plus attributions, one counterfactual that may change several features, or both. Requests, contributions and counterfactuals are discriminated unions keyed on a modality or type field, and every model rejects unknown fields, so malformed input fails at construction rather than inside an LLM call. An `ExplanationConfig` sets the mode (feature importance, counterfactual or a hybrid of both), the audience and the number k of top attributions shown to the generator. Text, image and graph request types are experimental placeholders without templates, extraction or metrics, and the `Explainer` rejects their schemas at construction.

The `Explainer` is a synchronous orchestrator, which keeps notebook use and stack traces simple at the cost of batch throughput. It validates the request, calls a generator, optionally runs claim extraction with an explicitly supplied judge LLM, and returns the text with audit metadata such as the prompt and token counts. The LLM generator fills an editable prompt template, which by default carries the narrative rules of @cedro2026narrativity, and calls an `LLMProvider`. This one-method protocol is implemented for the Anthropic API, OpenAI-compatible endpoints, local servers such as Ollama, in-process transformers models and a mock for offline tests. Three templated generators write feature-importance, counterfactual and hybrid narratives without an LLM, like `describe()` in the R package iBreakDown [@gosiewska2019do], and serve as baselines under the same extraction and grading.

Feature-importance extraction is one judge call that returns JSON in the claim schema of @ichmoukhamedov2024good: for each mentioned feature, its rank in the narrative, the claimed sign, the cited value and the stated reason. Counterfactual extraction instead records the before and after values stated for each change. The judge resolves each mention to a schema feature name or, when in doubt, lists it as a hallucination. Resolution happens here, not in the metrics, because telling a synonym from an invented feature is a semantic judgement that string matching gets wrong. Malformed replies become advisory records rather than exceptions. The feature-importance judge sees the attributions, which helps resolution, whereas the counterfactual judge is not shown the counterfactual, so it cannot fill in values that the narrative omits.

Grading is deterministic given the extracted claims, so stored extractions can be re-graded when a metric changes. For feature-importance narratives, the verbalization-fidelity metrics `sign_faithfulness` and `value_faithfulness` are the fractions of resolved claims whose sign matches the attribution's sign and of cited numeric values that match the feature value supplied with the attribution. `rank_correlation` is the Spearman correlation between the narrative's order and the order by absolute attribution, over the features the narrative mentions. `coverage` is the fraction of the top-k attributions shown to the generator (k = `top_k_features`, default 5) that the narrative mentions, and `hallucination_count` counts mentions that resolve to no schema feature. For counterfactual narratives, `change_fidelity` is the fraction of resolved claims about changed features whose stated before and after values match the instance and the counterfactual, `coverage` is the fraction of changed features mentioned, and `invented_features` counts unresolved mentions. Hybrid narratives receive both sets of grades.

Narrativity grading needs only the text and a perplexity provider. The seven metrics of @cedro2026narrativity combine the perplexity of the text and of a sentence-shuffled copy, the decay of perplexity over growing sentence prefixes, and the rates of distinct bigrams, word types, verbs, discourse connectives [@das2018constructing] and cause-effect markers. The `PerplexityProvider` protocol has implementations for local transformers models, OpenAI-compatible completion endpoints and a disabled mode.

More than 40 architecture decision records document these choices and the alternatives considered. Three notebooks run each mode end to end on a sample of the Statlog German Credit data [@hofmann1994german].

# Research impact statement

`xains` implements the claim-extraction schema and the sign and value agreement checks of @ichmoukhamedov2024good, and the seven narrativity metrics and the narrative generation rules of @cedro2026narrativity.

<!-- TODO(author): research impact. JOSS asks for realized impact (publications using the software, external use, integrations) or credible near-term significance. Statements about potential future use do not count. Verified community-readiness facts you may add: four PyPI releases (0.0.1 on 23 June 2026 to 0.2.0 on 6 July 2026), CI on Python 3.11 to 3.14, an offline test suite that uses a mock LLM provider, and CONTRIBUTING.md and CODE_OF_CONDUCT.md files. -->

# AI usage disclosure

**Tools and models.** `CLAUDE.md`, an instruction file for Anthropic's Claude Code agent, has been in the repository since its first commit on 23 April 2026. Three commits from 6 July 2026 carry a `Co-Authored-By: Claude Opus 4.8` trailer, and earlier commits carry no such trailer. The December 2026 work on the repository, consisting of bug fixes, documentation and drafts of this paper, was done with Claude Code using Claude Opus 5.5 (model ID `claude-opus-5-5`).

<!-- TODO(author): the December 2026 work is not committed yet, so git cannot show it. Confirm the sentence above, and keep the Co-Authored-By trailers on the December 2026 commits so that reviewers can verify it in the history. -->
<!-- TODO(author): name the tools and models, with versions, used from April to July 2026, which the repository does not record, and say where each was used. -->

**Nature and scope of the assistance.**

<!-- TODO(author): describe the scope of AI assistance in each area: code, tests, documentation, architecture decision records and this paper. -->

**Human review and responsibility.**

<!-- TODO(author): describe how the authors reviewed and validated the AI output, for example by reviewing every diff, running the test suite and checking the metric code against the reference equations. -->
<!-- TODO(author): confirm that the authors made the core design decisions, such as the scope boundary, the data model, the metric definitions and the decisions recorded in the architecture decision records. -->

# Acknowledgements

<!-- TODO(author): name every funding source, with grant numbers. -->
<!-- TODO(author): add a sentence on the role, if any, of each sponsor in the design, implementation and writing. -->

# References
