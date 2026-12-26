"""Show a narrative, with or without its image and saliency map. See ADR 0048."""

import base64
import io
import math
from dataclasses import dataclass
from html import escape
from typing import Any

_MISSING_PILLOW_MESSAGE = (
    "Showing a saliency map requires Pillow, an optional dependency.\n"
    'Install with: pip install "xains[image]"'
)

# Colours of a saliency map: against the prediction, neutral, for the prediction.
_RED, _GREY, _BLUE = (198, 47, 48), (239, 239, 239), (23, 87, 172)

# Width of a picture on the page, in pixels.
_WIDTH = 224


@dataclass(frozen=True)
class NarrativeView:
    """A narrative and its optional pictures, built by :func:`~xains.render_narrative`.

    Jupyter shows it when it is the last line of a cell. ``html`` holds the same view
    for a web page. For another layout, take the parts: ``text`` is the narrative,
    ``image`` the image as given and ``saliency`` the saliency map in colour. The
    pictures are Pillow images, or ``None`` when left out.
    """

    text: str
    image: Any = None
    saliency: Any = None

    @property
    def html(self) -> str:
        """The view as one HTML element that holds its pictures and needs no other files."""
        parts = []
        if self.image is not None:
            parts.append(_figure(self.image, "Image"))
        if self.saliency is not None:
            caption = "Saliency map: blue supports the prediction, red counts against it"
            parts.append(_figure(self.saliency, caption))
        parts.append(
            '<p style="flex: 1 1 280px; max-width: 560px; margin: 0; font-size: 16px; '
            f'line-height: 1.5; white-space: pre-line">{escape(self.text)}</p>'
        )
        # Jupyter runs MathJax on HTML outputs, which would turn dollar amounts into formulas.
        # MathJax skips an element with the first class, and its version 2 one with the second.
        return (
            '<div class="mathjax_ignore tex2jax_ignore" '
            f'style="display: flex; flex-wrap: wrap; gap: 24px">{"".join(parts)}</div>'
        )

    def _repr_html_(self) -> str:
        return self.html


def render_narrative(text: str, image: Any = None, saliency: Any = None) -> NarrativeView:
    """Return a view of a narrative, next to the image and the saliency map if given.

    The narrative always shows. ``image`` is a Pillow image. A 16-bit, 32-bit or float
    greyscale image, such as an X-ray, is shown with its lowest value in black and its
    highest in white. ``saliency`` is a 2-D map as taken by
    :func:`~xains.integrations.from_saliency_map`, a NumPy array or a PyTorch tensor. It
    is drawn in blue where it supports the prediction and in red where it counts
    against it.

    Raises:
        ImportError: If ``saliency`` is given and Pillow is not installed (``image``
            extra).
        ValueError: If ``saliency`` holds a score that is NaN or infinite.
    """
    return NarrativeView(
        text=text, image=image, saliency=None if saliency is None else _coloured(saliency)
    )


def _coloured(saliency: Any) -> Any:
    """Return a signed 2-D map as a Pillow image."""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ImportError(_MISSING_PILLOW_MESSAGE) from exc

    height, width = saliency.shape
    values = saliency.flatten().tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("render_narrative: `saliency` holds scores that are NaN or infinite.")
    magnitudes = sorted(abs(value) for value in values)
    # The strongest 0.5% of the pixels get the full colour, so that an outlier does not make
    # the others too pale to see. A map with fewer nonzero pixels is scaled by its largest.
    full = magnitudes[int(0.995 * len(magnitudes))] or magnitudes[-1] or 1.0
    levels = bytes(round(127 + 127 * max(-1.0, min(value / full, 1.0))) for value in values)
    return ImageOps.colorize(
        Image.frombytes("L", (width, height), levels),
        black=_RED,
        mid=_GREY,
        white=_BLUE,
        whitepoint=254,
    )


def _figure(picture: Any, caption: str) -> str:
    """Return a Pillow image as an HTML figure that holds the picture itself."""
    if picture.mode.startswith(("I", "F")):  # 16-bit, 32-bit or float greyscale
        # Pillow would cut the values off at 0 and 255, so scale them to that range first.
        picture = picture.convert("F")
        low, high = picture.getextrema()
        picture = picture.point(lambda value: (value - low) * (255 / (high - low or 1)))
    preview = picture.convert("RGB")
    preview.thumbnail((2 * _WIDTH, 2 * _WIDTH))  # twice the shown size, for sharp screens
    png = io.BytesIO()
    preview.save(png, "PNG")
    data = base64.b64encode(png.getvalue()).decode()
    return (
        f'<figure style="width: {_WIDTH}px; margin: 0">'
        f'<img src="data:image/png;base64,{data}" alt="{caption}" style="width: 100%">'
        f'<figcaption style="font-size: 12px">{caption}</figcaption></figure>'
    )
