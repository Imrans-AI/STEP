"""
Figure 6 rebuilt on the corrected (v2) checkpoints.

Panel by panel, what moves and what does not:

  a  actual Calpha distance from 4QOK -- structural, model-independent, unchanged
  b  attribution map -- recomputed; reuses EAAGIGILTV_4QOK_cam_v2.npy, the mean
     over the three corrected v2 seeds that fig_cam_4qok_v2.py produced for
     Figure 5, so Figures 5 and 6 show the same map
  c  position preference over the top-400 predicted 9-mers -- recomputed from
     the v2 scan
  d  binding-score density over the scanned 9-mers -- recomputed from the v2 scan
  e  PyMOL render of the CDR3beta-MART-1 interface -- structural, unchanged
  f  the same interface rotated -- structural, unchanged

Everything about the drawing is carried over from FIG_STRUCT_NOVELTY.py: the
palette, the colour maps, the 3 x 2 grid, the box aspect, the dashed borders on
e and f, the <8 A contact outlines on b.

Two things are brought into line with the rest of the revision rather than
copied: the panel letters use the (-0.10, 1.06) 14 pt convention through
panel_label.py, and the output is 900 dpi flattened to RGB.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde

sys.path.insert(0, 'revision/evidence')
from panel_label import TARGET_PT, PRINT_W_IN                  # noqa: E402

BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
OUT = BASE / 'revision/evidence/figures'
DPI = 900
FIGSIZE = (13, 15)
PANEL_PT = TARGET_PT * FIGSIZE[0] / PRINT_W_IN['fig3']         # fig 6 prints at 6.5 in

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'DejaVu Sans'],
                     'font.size': 9, 'axes.linewidth': 0.8,
                     'savefig.dpi': DPI, 'figure.facecolor': 'white'})
NMI = {'steel': '#7B9DBF', 'coral': '#CC7B7B', 'ochre': '#D4A574', 'sage': '#8FB58F'}
contact = LinearSegmentedColormap.from_list(
    'c', ['#F7FBFF', '#C6DBEF', '#6BAED6', '#2171B5', '#08306B'])
CDR3, EPI = 'CAWSETGLGTGELFF', 'EAAGIGILTV'

cam = np.load(OUT / 'EAAGIGILTV_4QOK_cam_v2.npy')[:15, :10]
dist = np.load(BASE / 'results/fig6_scorecam/EAAGIGILTV_4QOK_actual_dist.npy')
scan = pd.read_csv(OUT / 'mel5_scan_scores_v2.csv')

fig = plt.figure(figsize=FIGSIZE)
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.36, wspace=0.28)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
axE, axF = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])


def lab(ax, l):
    ax.text(-0.10, 1.06, l, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left')


im = axA.imshow(dist, cmap=contact.reversed(), aspect='auto', vmin=4, vmax=20)
axA.set_box_aspect(0.82)
axA.set_xticks(range(10)); axA.set_xticklabels(list(EPI), fontsize=8)
axA.set_yticks(range(15)); axA.set_yticklabels(list(CDR3), fontsize=7)
axA.set_xlabel('Epitope (EAAGIGILTV)'); axA.set_ylabel('CDR3β')
axA.set_title('Actual Cα distance (4QOK)', fontsize=9)
fig.colorbar(im, ax=axA, fraction=0.046, pad=0.04, label='Å'); lab(axA, 'a')

im2 = axB.imshow(cam, cmap=contact, aspect='auto', vmin=0, vmax=1)
axB.set_box_aspect(0.82)
axB.set_xticks(range(10)); axB.set_xticklabels(list(EPI), fontsize=8)
axB.set_yticks(range(15)); axB.set_yticklabels(list(CDR3), fontsize=7)
axB.set_xlabel('Epitope (EAAGIGILTV)'); axB.set_ylabel('CDR3β')
axB.set_title('STEP attribution score', fontsize=9)
for i in range(15):
    for j in range(10):
        if dist[i, j] < 8:
            axB.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                    edgecolor='#2b8a3e', lw=1.2))
fig.colorbar(im2, ax=axB, fraction=0.046, pad=0.04, label='score'); lab(axB, 'b')

nine = scan[scan.epitope.str.len() == 9].nlargest(400, 'score')
order = 'ACDEFGHIKLMNPQRSTVWY'
pos = np.zeros((20, 9))
for s in nine.epitope:
    for j, a in enumerate(s):
        if a in order:
            pos[order.index(a), j] += 1
pos /= pos.sum(0, keepdims=True) + 1e-9
im3 = axC.imshow(pos, cmap=contact, aspect='auto'); axC.set_box_aspect(0.82)
axC.set_yticks(range(20)); axC.set_yticklabels(list(order), fontsize=7)
axC.set_xticks(range(9)); axC.set_xticklabels(range(1, 10))
axC.set_xlabel('Peptide position'); axC.set_ylabel('Amino acid')
axC.set_title('Position preference (top-400 binders)', fontsize=9)
fig.colorbar(im3, ax=axC, fraction=0.046, pad=0.04, label='freq'); lab(axC, 'c')

axD.hist(scan.score, bins=60, color=NMI['steel'], alpha=0.5, density=True, edgecolor='none')
xs = np.linspace(0, 1, 300)
axD.plot(xs, gaussian_kde(scan.score)(xs), color=NMI['steel'], lw=1.8)
marks = [('EAAGIGILTV', NMI['coral']), ('AAGIGILTV', NMI['ochre']),
         ('LLLGIGILVL', NMI['sage']), ('NLSALGIFST', '0.45')]
axD.set_xlim(0, 1.02)
summary = []
for k, (p, c) in enumerate(marks):
    if p in scan.epitope.values:
        sv = float(scan[scan.epitope == p].score.values[0])
        pct = float((scan.score >= sv).mean() * 100)
        summary.append((p, sv, pct))
        axD.axvline(sv, color=c, lw=1.6, ls='--')
        axD.text(0.97, 0.94 - k * 0.10, f'{p}  top {pct:.1f}%',
                 transform=axD.transAxes, fontsize=7.5, color=c,
                 fontweight='bold', ha='right', va='top')
n9 = int((scan.epitope.str.len() == 9).sum())
axD.set_xlabel('STEP binding score vs MART-1 TCR'); axD.set_ylabel('Density')
axD.set_box_aspect(0.82)
axD.set_title(f'Peptide scan (n={n9:,} IEDB 9-mers)', fontsize=9); lab(axD, 'd')

for ax, fn, l, t, col in [(axE, BASE / 'results/figures/c_view1.png', 'e',
                           'CDR3β–MART-1 interface', '#2b8a3e'),
                          (axF, BASE / 'results/figures/c_view2.png', 'f',
                           'Contact residues (rotated)', '#D4A574')]:
    ax.imshow(mpimg.imread(str(fn)), aspect='auto')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_box_aspect(0.82)
    for s in ax.spines.values():
        s.set_visible(True); s.set_linestyle((0, (6, 4)))
        s.set_linewidth(1.6); s.set_edgecolor(col)
    ax.set_title(t, fontsize=9); lab(ax, l)

png = OUT / 'Figure_6_v2.png'
fig.savefig(png, dpi=DPI, bbox_inches='tight', facecolor='white')
fig.savefig(OUT / 'Figure_6_v2.pdf', bbox_inches='tight', facecolor='white')
plt.close(fig)

from PIL import Image                                          # noqa: E402
Image.MAX_IMAGE_PIXELS = None
im_out = Image.open(png)
if im_out.mode != 'RGB':
    bg = Image.new('RGB', im_out.size, 'white')
    bg.paste(im_out, mask=im_out.split()[-1] if im_out.mode == 'RGBA' else None)
    bg.save(png)
    im_out = Image.open(png)
print(f'wrote {png} {im_out.size} {im_out.mode}, panel letters {PANEL_PT:.2f} pt')
for p, sv, pct in summary:
    print(f'  {p:<12} {sv:.4f}  top {pct:.1f}%')
print(f'  9-mers in scan: {n9:,}')
