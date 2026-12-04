"""
Figure S1, rebuilt to the submitted layout with corrected content.

Geometry, palette and proportions were measured off the submitted artwork
(word/media/image1.png of revision/as_submitted/STEP_Supplementary_FINAL.docx,
7140x5824) rather than estimated: every fill is the exact colour sampled from
it, and every box keeps the submitted width/height as a percentage of the
canvas. Positions are given top-down in percent, as measured.

Content changes only, plus the two layout changes asked for:
  - four source boxes instead of three, with the span rebalanced so none is
    cramped and no connector crosses another;
  - the cancer container centred under the datasets lane (the previous rebuild
    had it at centre 31 against a lane centre of 51).

One structural addition the corrected pipeline requires: a whitespace-repair
step between the pool and the split, and a third dataset column, since the
split now yields three peers (train / validation / test) rather than two.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path('/home/muhammad-imran/PhD_data/TCR_Module_1/revision/evidence/figures')

# ---- palette sampled from the submitted artwork ---------------------------
RAW, PROC, POS = '#CFE2F3', '#FCE5CD', '#D9EAD3'
NEG, TRAIN, TEST = '#F4CCCC', '#B6D7A8', '#A4C2F4'
CANCER, PRIOR = '#D5A6BD', '#EAD1DC'
SHADOW, INK = '#E0E0E0', '#000000'
ARROW, LANE, DASH, NOTE = '#404040', '#8C8C8C', '#AAAAAA', '#777777'

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'savefig.dpi': 900, 'figure.facecolor': 'white'})

fig, ax = plt.subplots(figsize=(11.9, 10.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
Y = lambda v: 100 - v                      # measured percentages run top-down


def box(x, y, w, h, lines, fc, fs=10.0, lead=1.80, dashed=False):
    """x, y are the top-left corner in top-down percent, as measured."""
    style = 'round,pad=0,rounding_size=1.1'
    if not dashed:
        ax.add_patch(FancyBboxPatch((x + 0.30, Y(y + h) - 0.38), w, h,
                                    boxstyle=style, fc=SHADOW, ec='none', zorder=1))
    ax.add_patch(FancyBboxPatch((x, Y(y + h)), w, h, boxstyle=style, fc=fc,
                                ec=DASH if dashed else INK,
                                lw=1.0 if dashed else 0.8,
                                linestyle=(0, (4, 3)) if dashed else '-', zorder=2))
    n = len(lines)
    total = (n - 1) * lead
    for k, (txt, bold) in enumerate(lines):
        yy = Y(y + h / 2) + total / 2 - k * lead
        ax.text(x + w / 2, yy, txt, ha='center', va='center',
                fontsize=fs + (0.7 if bold else 0), color=INK,
                fontweight='bold' if bold else 'normal', zorder=3)


def elbow(x0, y0, xr, x1, y1, dashed=False):
    """Orthogonal connector: down to the rail, across, then down with a head."""
    kw = dict(color=ARROW, lw=1.1, zorder=1,
              linestyle=(0, (4, 3)) if dashed else '-')
    ax.plot([x0, x0], [Y(y0), Y(xr)], **kw)
    ax.plot([x0, x1], [Y(xr), Y(xr)], **kw)
    ax.add_patch(FancyArrowPatch((x1, Y(xr)), (x1, Y(y1)), arrowstyle='-|>',
                                 mutation_scale=11, lw=1.1, color=ARROW,
                                 shrinkA=0, shrinkB=0, zorder=1))


def straight(x, y0, y1):
    ax.add_patch(FancyArrowPatch((x, Y(y0)), (x, Y(y1)), arrowstyle='-|>',
                                 mutation_scale=11, lw=1.1, color=ARROW,
                                 shrinkA=0, shrinkB=0, zorder=1))


def lane(label, y0, y1):
    # matplotlib has no letterspacing property; the submitted labels are
    # tracked out, so thin spaces stand in for it
    ax.text(2.2, Y((y0 + y1) / 2), ' '.join(label), rotation=90,
            ha='center', va='center', fontsize=9.5, color=LANE, fontweight='bold')


# ---- SOURCES: four boxes, span rebalanced from 83% to 89% -----------------
# Centres must lie inside the merge box span (19.3..84.6) for every
# connector to drop straight in: they land on 24 / 42 / 60 / 78.
SRC_Y, SRC_H, SW, GAP = 3.0, 7.3, 16.0, 2.0
SRC_X0 = 16.0
srcs = [('VDJdb', '82,617 pairs'), ('UniPMT', '8,256 pairs'),
        ('McPAS-TCR', '6,585 pairs'), ('IEDB', '2,185 pairs')]
src_cx = []
for i, (nm, n) in enumerate(srcs):
    x = SRC_X0 + i * (SW + GAP)
    box(x, SRC_Y, SW, SRC_H, [(nm, True), (n, False)], RAW, fs=9.6)
    src_cx.append(x + SW / 2)

# ---- CURATION -------------------------------------------------------------
MERGE_Y, MERGE_H = 13.4, 8.2
box(19.3, MERGE_Y, 65.3, MERGE_H,
    [('Cross-database merge → filtering → deduplication', True),
     ('human, MHC-I; CDR3β 8–20 aa; epitopes 8–15 aa', False)], PROC, fs=9.8)

POOL_Y, POOL_H = 24.6, 7.7
box(27.2, POOL_Y, 49.6, POOL_H,
    [('99,643 unique positive pairs', True),
     ('93,654 unique CDR3β  ·  1,281 epitopes', False)], POS, fs=9.8)

box(80.3, 23.1, 16.2, 10.8,
    [('Structural', True), ('contact prior', False),
     ('198 PDB', False), ('(STCRdab)', False)], PRIOR, fs=9.0, lead=2.1, dashed=True)

REP_Y, REP_H = 35.4, 7.0
box(24.2, REP_Y, 55.5, REP_H,
    [('Whitespace normalisation', True),
     ('4 contaminated spellings merged → 1,276 epitopes', False)], PROC, fs=9.8)

SPLIT_Y, SPLIT_H = 45.4, 8.2
box(22.2, SPLIT_Y, 59.5, SPLIT_H,
    [('Epitope-disjoint split  (by epitope)', True),
     ('600 training   ·   100 validation   ·   576 held-out test epitopes', False)],
    PROC, fs=9.8)

# ---- DATASETS: three columns ---------------------------------------------
CW, CGAP = 27.6, 3.1                      # three equal columns, 6.5..95.5
C1X = 6.5
C2X = C1X + CW + CGAP
C3X = C2X + CW + CGAP
c1, c2, c3 = C1X + CW / 2, C2X + CW / 2, C3X + CW / 2

ROWA_Y = 58.5
box(C1X, ROWA_Y, CW, 7.3, [('+ 34,496 random negatives', True)], NEG, fs=9.4)
box(C3X, ROWA_Y, CW, 9.9,
    [('Imbalanced test', True), ('29,703 samples', False),
     ('1,657 pos / 28,046 neg (5.6%)', False), ('576 epi', False)],
    TEST, fs=9.0, lead=1.70)

ROWB_Y = 71.8
box(C1X, ROWB_Y, CW, 9.9,
    [('TRAINING SET', True), ('130,067 samples', False),
     ('95,571 pos + 34,496 neg', False), ('600 epi', False)], TRAIN,
    fs=9.0, lead=1.70)
box(C2X, ROWB_Y, CW, 9.9,
    [('VALIDATION', True), ('5,227 samples', False),
     ('308 pos (5.9%)', False), ('100 epi', False)], TEST, fs=9.0, lead=1.70)
box(C3X, ROWB_Y, CW, 9.9,
    [('Balanced test  (PRIMARY)', True), ('3,314 samples', False),
     ('1,657 pos / 1,657 neg', False), ('576 epi', False)], TEST,
    fs=9.0, lead=1.70)

# ---- CANCER: container centred under the datasets lane --------------------
LANE_C = (C1X + C3X + CW) / 2             # centre of the three columns
CONT_W, CONT_H, CONT_Y = 70.0, 11.5, 83.4
CONT_X = LANE_C - CONT_W / 2
ax.add_patch(FancyBboxPatch((CONT_X, Y(CONT_Y + CONT_H)), CONT_W, CONT_H,
                            boxstyle='round,pad=0,rounding_size=1.0', fc='none',
                            ec=DASH, lw=1.0, linestyle=(0, (4, 3)), zorder=0))
ax.text(CONT_X + 1.6, Y(CONT_Y + 2.1), 'Cancer-specific held-out evaluation',
        ha='left', va='center', fontsize=8.8, style='italic', color=NOTE)
CB_Y, CB_H = CONT_Y + 3.6, 6.4
box(LANE_C - 31.0, CB_Y, 28.0, CB_H,
    [('Melanoma', True), ('1,582  (791/791)', False)], CANCER, fs=9.6)
box(LANE_C + 3.0, CB_Y, 28.0, CB_H,
    [('Lung', True), ('170  (85/85)', False)], CANCER, fs=9.6)

# ---- connectors -----------------------------------------------------------
# All four routed identically: a plain vertical from the box centre into
# the merge box. With the centres aligned to the entry points the
# horizontal run is zero-length, which is the only way all four can be the
# same shape; no rail is drawn rather than drawing one for some of them.
for cx in src_cx:
    straight(cx, SRC_Y + SRC_H, MERGE_Y)
straight(52.0, MERGE_Y + MERGE_H, POOL_Y)
straight(52.0, POOL_Y + POOL_H, REP_Y)
straight(52.0, REP_Y + REP_H, SPLIT_Y)

# dashed prior connector, horizontal into the pool box
ax.add_patch(FancyArrowPatch((80.3, Y(POOL_Y + POOL_H / 2)),
                             (76.8, Y(POOL_Y + POOL_H / 2)), arrowstyle='-|>',
                             mutation_scale=11, lw=1.1, color=ARROW,
                             linestyle=(0, (4, 3)), shrinkA=0, shrinkB=0, zorder=1))

RAIL2 = SPLIT_Y + SPLIT_H + 2.3
elbow(52.0, SPLIT_Y + SPLIT_H, RAIL2, c1, ROWA_Y)
elbow(52.0, SPLIT_Y + SPLIT_H, RAIL2, c2, ROWB_Y)        # column 2 row A is empty
elbow(52.0, SPLIT_Y + SPLIT_H, RAIL2, c3, ROWA_Y)
straight(c1, ROWA_Y + 7.3, ROWB_Y)
straight(c3, ROWA_Y + 9.9, ROWB_Y)
ax.text(c3 + 1.1, Y((ROWA_Y + 9.9 + ROWB_Y) / 2), 'negatives\ndownsampled',
        ha='left', va='center', fontsize=8.0, style='italic', color=NOTE,
        linespacing=1.25)

# ---- lanes ----------------------------------------------------------------
lane('SOURCES', SRC_Y, SRC_Y + SRC_H)
lane('CURATION', MERGE_Y, REP_Y + REP_H)
lane('SPLIT', SPLIT_Y, SPLIT_Y + SPLIT_H)
lane('DATASETS', ROWA_Y - 1, ROWB_Y + 9.9)
lane('CANCER', CONT_Y, CONT_Y + CONT_H)

# ---- legend ---------------------------------------------------------------
LEG = [((RAW, 'Raw databases'), (PROC, 'Processing')),
       ((POS, 'Positive pairs'), (NEG, 'Negative sampling')),
       ((TRAIN, 'Training set'), (TEST, 'Held-out (validation / test)')),
       ((CANCER, 'Cancer-specific set'), (PRIOR, 'Model prior'))]
LX = [15.0, 32.0, 50.5, 73.0]
for col, (top, bot) in zip(LX, LEG):
    for row, (fc, label) in ((96.3, top), (98.3, bot)):
        ax.add_patch(FancyBboxPatch((col, Y(row + 1.4)), 1.1, 1.4,
                                    boxstyle='square,pad=0', fc=fc, ec=INK, lw=0.6))
        ax.text(col + 1.8, Y(row + 0.7), label, ha='left', va='center',
                fontsize=8.6, color=INK)

for ext in ('png', 'pdf'):
    fig.savefig(OUT / ('Figure_S1_dataset_flow_v3.' + ext), dpi=900,
                bbox_inches='tight', facecolor='white')
print('wrote', OUT / 'Figure_S1_dataset_flow_v3.png')
