# 0048. Show a narrative with its image and saliency map

Date: 2026-12-25
Status: Accepted

## Context
An image narrative is easiest to judge next to the image and the saliency map. `Explainer` returns text, so every notebook and page would have to colour the signed map and lay out the three parts itself. `docs/design.md` rules out a UI, and `render_grades` (ADR 0024) is a precedent for a small function that makes a result readable.

## Decision
`xains.render_narrative(text, image=None, saliency=None)` returns a `NarrativeView`. The narrative always shows, and each picture only when it is given. Jupyter shows the view through `_repr_html_`. Other code takes its parts: `text`, `image`, `saliency` (the map in colour) and `html` (the whole view). The pictures are Pillow images. Pillow is imported only to colour a map and comes with the new `image` extra.

## Rationale
- One call covers both uses. A notebook shows the view, and a page or figure takes the parts it needs, so the function needs no layout options.
- HTML keeps the narrative as text, which can be selected, searched and read aloud by a screen reader. The styles are inline and there are no scripts, so the view also shows in a notebook that Jupyter does not trust.
- Blue supports the prediction, red counts against it and grey is neutral. The strongest 0.5% of the pixels get the full colour, because a few extreme pixels would otherwise make the rest too pale to see.
- The map is read with operations that NumPy arrays and PyTorch tensors share, as in `from_saliency_map`, so neither is imported.

## Consequences
- The core still depends only on `pydantic`. Without Pillow, `render_narrative` raises an `ImportError` that names the extra, but only for a call with a saliency map.
- A map with a NaN or infinite score raises a `ValueError`. Such a score has no colour, and NaN would otherwise come out red, as if it counted against the prediction.
- A 16-bit, 32-bit or float greyscale image is shown with its lowest value in black and its highest in white. Pillow would cut the values off at 0 and 255 instead, which turns a 16-bit X-ray almost entirely white. `NarrativeView.image` stays the image as given.
- The view has the classes `mathjax_ignore` and `tex2jax_ignore`. Jupyter runs MathJax on HTML outputs, which would set the text between two dollar signs as a formula. The MathJax 4 in JupyterLab skips the first class, and the MathJax 2 in notebooks exported to HTML the second.
- The HTML holds the pictures themselves, scaled down to at most 448 pixels a side. A stored notebook output therefore contains the image, which matters when its licence does not allow copies (ADR 0046).
- This is a view of one result, not a UI. Pages, interaction and dashboards stay out of scope.

## Rejected alternatives
- **Leave the display to each notebook.** Rejected: it took 35 lines in a draft of the tutorial, and every user would copy them.
- **Draw the three parts in a Matplotlib figure.** Rejected: the narrative would become pixels, and Matplotlib is a larger dependency than Pillow.
- **Return an HTML string.** Rejected: Jupyter shows a string as source code, and callers could not reach the coloured map.
- **Add flags that switch the pictures on and off.** Rejected: leaving out the argument does the same.

## References
- ADR 0001 - scope boundary.
- ADR 0024 - `render_grades`.
- ADR 0046 - image narratives from segment attribution tables.
- `src/xains/display.py` - `render_narrative` and `NarrativeView`.
- `tests/unit/test_display.py` - the tests.
