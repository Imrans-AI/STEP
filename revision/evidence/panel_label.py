"""
One on-page size for every panel letter.

matplotlib's `fontsize` is in points of the *figure*, and Word scales each
figure to the width stored in its drawing extent. The two are not the same
thing, so a single `fontsize=14` across figures of different widths prints at
different sizes: Figure 3 is 16.4 in wide shown at 6.50 in, so its 14 pt lands
at 5.5 pt on the page, while Figure 5 is 9.0 in shown at 6.50 in and lands at
10.1 pt. Same code, nearly a factor of two apart on paper.

So the figure-space size is derived from the target instead:

    fontsize = TARGET_PT x (saved width in inches) / (printed width in inches)

The numerator is the *saved* width, not `figsize`. Every figure but Figure 5
and S11 is written with `bbox_inches='tight'`, which trims whitespace, so the
raster is narrower than the figure and it is the raster that Word scales. The
trim in turn depends slightly on how big the letters are, so this is mildly
circular: `measure()` records each saved raster's width in panel_label_cal.json
and `fontsize()` reads it back, which lets the driver re-render until the two
agree. Before any calibration exists the figsize is used, which is within about
1% and converges in one extra pass.

Printed widths are read from the documents: 5943600 EMU (6.500 in) for the two
main figures, 6120130 EMU (6.693 in) for the supplementary ones.
"""
import json
from pathlib import Path

TARGET_PT = 10.0            # what every panel letter should measure on the page
DPI = 900
CAL = Path(__file__).with_name('panel_label_cal.json')

EMU_PER_IN = 914400
PRINT_W_IN = {
    'fig3': 5943600 / EMU_PER_IN,
    'fig5': 5943600 / EMU_PER_IN,
    's4': 6120130 / EMU_PER_IN,
    's7': 6120130 / EMU_PER_IN,
    's8': 6120130 / EMU_PER_IN,
    's9': 6120130 / EMU_PER_IN,
    's11': 6120130 / EMU_PER_IN,
}


def _cal():
    return json.loads(CAL.read_text()) if CAL.exists() else {}


def fontsize(key, figsize_w_in):
    """Figure-space point size that renders as TARGET_PT on the printed page."""
    saved_w = _cal().get(key, figsize_w_in)
    return TARGET_PT * saved_w / PRINT_W_IN[key]


def measure(key, png_path):
    """Record a rendered raster's width; returns (previous, new, on-page pt)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    w_in = Image.open(png_path).size[0] / DPI
    c = _cal()
    prev = c.get(key)
    c[key] = w_in
    CAL.write_text(json.dumps(c, indent=1, sort_keys=True))
    used = fontsize(key, w_in) if prev is None else TARGET_PT * prev / PRINT_W_IN[key]
    return prev, w_in, used * PRINT_W_IN[key] / w_in


def report():
    c = _cal()
    rows = []
    for k in ('fig3', 'fig5', 's4', 's7', 's8', 's9', 's11'):
        if k not in c:
            continue
        fs = fontsize(k, c[k])
        rows.append((k, c[k], PRINT_W_IN[k], fs, fs * PRINT_W_IN[k] / c[k]))
    return rows
