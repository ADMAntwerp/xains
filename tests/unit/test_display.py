"""Unit tests for xains.display.

``render_narrative`` imports no array library. NumPy and PyTorch only build inputs here.
"""

import base64
import io
import re
import sys
from html import escape
from typing import Any

import pytest

from xains import render_narrative

Image = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

TEXT = "The <ball> pushed the model towards 'golf ball' & the hole pushed against it."
PHOTO = Image.new("RGB", (4, 3), "green")
SALIENCY = np.array([[2.0, -2.0, 0.0]])
BLUE, RED, GREY = (23, 87, 172), (198, 47, 48), (239, 239, 239)


def _pixels(picture: Any) -> list[tuple[int, ...]]:
    return [tuple(pixel) for pixel in np.asarray(picture).reshape(-1, 3).tolist()]


def _embedded(html: str) -> list[Any]:
    """The pictures inside the HTML, in order."""
    sources = re.findall(r'<img src="data:image/png;base64,([^"]+)"', html)
    return [Image.open(io.BytesIO(base64.b64decode(source))) for source in sources]


# --------------------------------------------------------------- the four setups


@pytest.mark.parametrize("image", [None, PHOTO])
@pytest.mark.parametrize("saliency", [None, SALIENCY])
def test_narrative_always_shows_and_each_picture_only_when_given(image: Any, saliency: Any) -> None:
    html = render_narrative(TEXT, image=image, saliency=saliency).html
    assert escape(TEXT) in html
    sizes = [picture.size for picture in _embedded(html)]
    assert sizes == [(4, 3)] * (image is not None) + [(3, 1)] * (saliency is not None)


def test_jupyter_shows_the_html() -> None:
    view = render_narrative(TEXT, image=PHOTO, saliency=SALIENCY)
    assert view._repr_html_() == view.html


def test_dollar_signs_are_not_read_as_maths() -> None:
    """Jupyter runs MathJax on HTML outputs, where ``$...$`` is a formula.

    MathJax skips an element with the first class since version 3, which JupyterLab uses, and
    one with the second in version 2, which notebooks exported to HTML use.
    """
    html = render_narrative("A credit of $5,000 and savings under $100 raised the risk.").html
    outer = re.match(r'<div class="([^"]*)"', html)
    assert outer is not None
    assert outer[1].split() == ["mathjax_ignore", "tex2jax_ignore"]


def test_parts_are_available_on_their_own() -> None:
    view = render_narrative(TEXT, image=PHOTO, saliency=SALIENCY)
    assert (view.text, view.image) == (TEXT, PHOTO)
    assert _pixels(view.saliency) == _pixels(_embedded(view.html)[1])

    view = render_narrative(TEXT)
    assert (view.text, view.image, view.saliency) == (TEXT, None, None)


# ------------------------------------------------------------------ saliency map


def test_blue_supports_the_prediction_and_red_counts_against_it() -> None:
    assert _pixels(render_narrative(TEXT, saliency=SALIENCY).saliency) == [BLUE, RED, GREY]


@pytest.mark.parametrize("sign", [1, -1])
def test_weaker_pixels_are_paler(sign: int) -> None:
    saliency = sign * np.array([[4.0, 2.0, 1.0, 0.0]])
    greens = [pixel[1] for pixel in _pixels(render_narrative(TEXT, saliency=saliency).saliency)]
    assert greens == sorted(set(greens)) and len(greens) == 4


@pytest.mark.parametrize(
    ("rest", "one_pixel", "expected"),
    [(1.0, 1000.0, BLUE), (0.0, 0.001, GREY), (0.0, 0.0, GREY)],
    ids=["outlier", "one nonzero pixel", "all zero"],
)
def test_one_pixel_does_not_hide_the_rest_or_vanish(
    rest: float, one_pixel: float, expected: tuple[int, ...]
) -> None:
    saliency = np.full((20, 20), rest)
    saliency[0, 0] = one_pixel
    first, *others = _pixels(render_narrative(TEXT, saliency=saliency).saliency)
    assert set(others) == {expected}
    assert first == (BLUE if one_pixel else GREY)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_a_score_that_is_not_finite_raises(score: float) -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        render_narrative(TEXT, saliency=np.array([[2.0, score, 0.0]]))


def test_accepts_a_pytorch_tensor() -> None:
    torch = pytest.importorskip("torch")
    saliency = torch.tensor(SALIENCY.tolist(), requires_grad=True)
    assert _pixels(render_narrative(TEXT, saliency=saliency).saliency) == [BLUE, RED, GREY]


# ------------------------------------------------------------------------- image


def test_a_large_image_is_embedded_as_a_preview() -> None:
    photo = Image.new("CMYK", (3000, 1500))  # a mode that PNG does not have
    view = render_narrative(TEXT, image=photo)
    assert _embedded(view.html)[0].size == (448, 224)
    assert view.image.size == (3000, 1500)


@pytest.mark.parametrize(
    ("dtype", "values", "shown"),
    [
        ("<u2", [0, 819, 2457, 4095], [0, 51, 153, 255]),
        (">u2", [0, 13107, 39321, 65535], [0, 51, 153, 255]),
        ("int32", [-1000, -200, 1400, 3000], [0, 51, 153, 255]),
        ("float32", [0.0, 0.2, 0.6, 1.0], [0, 51, 153, 255]),
        ("<u2", [500, 500], [0, 0]),
    ],
    ids=["16-bit", "16-bit big-endian", "32-bit", "float", "a single value"],
)
def test_an_image_with_more_than_8_bits_is_scaled_to_its_range(
    dtype: str, values: list[float], shown: list[int]
) -> None:
    """Such as an X-ray. Pillow would cut its values off at 0 and 255 instead."""
    photo = Image.fromarray(np.array([values], dtype=dtype))
    view = render_narrative(TEXT, image=photo)
    assert _pixels(_embedded(view.html)[0]) == [(level, level, level) for level in shown]
    assert view.image is photo


# ------------------------------------------------------------------- no Pillow


def test_missing_pillow_raises_helpful_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ImportError, match=r'pip install "xains\[image\]"'):
        render_narrative(TEXT, saliency=SALIENCY)
    assert escape(TEXT) in render_narrative(TEXT).html  # the narrative alone needs no Pillow
