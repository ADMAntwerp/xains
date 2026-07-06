# xains: Architecture Flow (Overview)

The main path, at a glance: precomputed **feature-importance and/or counterfactual**
explanations go in, `Explainer.explain()` verbalizes them into a narrative, then you
score that narrative on two axes: **faithfulness** and **narrativity**. Scoring is a
separate call on the result.

```mermaid
flowchart TB
    classDef inputs fill:#e3f2fd,stroke:#1565c0,color:#0d47a1;
    classDef explain fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20;
    classDef result fill:#fff8e1,stroke:#f9a825,color:#e65100;
    classDef grade fill:#fce4ec,stroke:#c2185b,color:#880e4f;

    subgraph INPUTS["Precomputed explanation data — FI and/or CF (hybrid)"]
        FI["Feature-importance attributions (e.g. SHAP, LIME)"]
        CF["Counterfactual (e.g. DiCE)"]
    end

    REQ["ExplanationRequest (+ DatasetSchema + ExplanationConfig)"]

    subgraph CALL1["explain() — one call"]
        EXP["Explainer.explain() — generate narrative (NarrativeGenerator + LLMProvider)"]
    end

    RES["ExplanationResult (narrative text + extracted claims)"]

    subgraph CALL2["scoring — separate call"]
        FAITH["Faithfulness: grade_extraction / grade_counterfactual / grade_hybrid"]
        NARR["Narrativity: text-quality metrics"]
    end

    FI --> REQ
    CF --> REQ
    REQ --> EXP
    EXP --> RES
    RES --> FAITH
    RES --> NARR

    class FI,CF,REQ inputs;
    class EXP explain;
    class RES result;
    class FAITH,NARR grade;
```

<!-- Re-render the PNG export from this file's mermaid block.
     WSL/Linux: headless Chromium needs --no-sandbox (see docs/puppeteer-config.json).
       awk '/```mermaid/{f=1;next} f&&/```/{exit} f' docs/architecture.md > /tmp/arch.mmd
       npx -y @mermaid-js/mermaid-cli -i /tmp/arch.mmd -o docs/architecture.png -b white -s 3 -p docs/puppeteer-config.json
-->
