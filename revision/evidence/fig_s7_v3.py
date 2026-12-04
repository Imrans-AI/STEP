"""
Figure S7 rebuilt: two panels of equal size, one font size, one label style.

What was wrong in fig_s7_s3.py: the gridspec gave b 2.25x a's width; the letters
sat at different places and different offsets - a at (-0.30, 1.08) against b at
(-0.52, 1.20) - so they were neither aligned with each other nor with the rest
of the figures; and five type sizes were in use (9.5, 9, 8.5, 8, 7.5).

Now: width_ratios [1, 1]; every piece of text at FONT; both letters at
(-0.10, 1.06) in their own panel's axes fraction at FONT + 4, which is the
convention Figure 5 uses. Panel b's five heat maps live inside an invisible
container axes, so "panel b" has a single frame to align the letter against and
to measure equality by, and its colorbar is an inset so that attaching it does
not shrink b relative to a.

Values are unchanged: the stored SHAP array still reproduces
results/shap_physchem_summary_CORRECTED.csv in model order.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('s7', 14.0)
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
OUT = BASE / 'revision/evidence/figures'
INK, MUTED, GRID, ACCENT = '#1A1A1A', '#6B7280', '#9AA7B1', '#2C6E8F'
FONT = 10.0
DPI = 900

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['DejaVu Sans', 'Arial'],
                     'savefig.dpi': DPI, 'figure.facecolor': 'white'})

CH = ['hydrophobicity', 'charge', 'flexibility', 'refractivity', 'area loss']
MODEL_ORDER = ['hydrophobicity', 'charge', 'flexibility', 'refractivity', 'area_loss']
shap = np.load(BASE / 'results/shap_values_physchem.npy')
assert shap.shape[1] == 5
mean_abs = np.abs(shap).mean(axis=(0, 2, 3))
ref = pd.read_csv(BASE / 'results/shap_physchem_summary_CORRECTED.csv')
ref_by_name = dict(zip(ref.Channel, ref.Mean_Abs_SHAP))
assert np.allclose(mean_abs, [ref_by_name[c] for c in MODEL_ORDER], atol=1e-6)
print('channel means still reproduce shap_physchem_summary_CORRECTED.csv')
order = np.argsort(-mean_abs)

fig = plt.figure(figsize=(14.0, 5.4))
# left leaves room for the longest channel name, right for the inset colorbar
# and its label; both panels keep identical widths either way
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.26,
                      left=0.105, right=0.88, top=0.88, bottom=0.14)


def letter(ax, ch):
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left', color=INK)


# ---- a -------------------------------------------------------------------
ax = fig.add_subplot(gs[0])
ypos = np.arange(5)[::-1]
ax.barh(ypos, mean_abs[order], height=0.58, color=ACCENT, edgecolor='none')
for yy, v in zip(ypos, mean_abs[order]):
    ax.text(v + mean_abs.max() * 0.025, yy, f'{v:.5f}', va='center',
            fontsize=FONT, color=INK)
ax.set_yticks(ypos)
ax.set_yticklabels([CH[k] for k in order], fontsize=FONT, color=INK)
ax.set_xlabel('mean |SHAP|', fontsize=FONT, color=INK)
ax.set_xlim(0, mean_abs.max() * 1.33)
ax.grid(axis='x', color=GRID, alpha=0.3, lw=0.6)
ax.set_axisbelow(True)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color(MUTED)
ax.tick_params(labelsize=FONT, colors=INK, length=0)
letter(ax, 'a')

# ---- b: an invisible container of the same size, holding five maps --------
bax = fig.add_subplot(gs[1])
bax.set_xticks([]); bax.set_yticks([])
for s in bax.spines.values():
    s.set_visible(False)
bax.patch.set_alpha(0)
letter(bax, 'b')

inner = gs[1].subgridspec(1, 5, wspace=0.18)
pos = np.abs(shap).mean(axis=0)
vmax = pos.max()
for k, ch in enumerate(order):
    a2 = fig.add_subplot(inner[k])
    im = a2.imshow(pos[ch], cmap='Blues', vmin=0, vmax=vmax, aspect='auto')
    a2.set_title(CH[ch], fontsize=FONT, color=INK, pad=5)
    a2.set_xticks([0, 7, 14])
    a2.set_xticklabels(['1', '8', '15'], fontsize=FONT, color=INK)
    if k == 0:
        a2.set_yticks([0, 9, 19])
        a2.set_yticklabels(['1', '10', '20'], fontsize=FONT, color=INK)
        a2.set_ylabel('CDR3β position', fontsize=FONT, color=INK)
    else:
        a2.set_yticks([])
    a2.tick_params(length=0, labelsize=FONT, colors=INK)
    for s in a2.spines.values():
        s.set_color(GRID)
    if k == 2:
        a2.set_xlabel('Epitope position', fontsize=FONT, color=INK)

cax = inset_axes(bax, width='2.6%', height='62%', loc='lower left',
                 bbox_to_anchor=(1.015, 0.19, 1, 1), bbox_transform=bax.transAxes,
                 borderpad=0)
cb = fig.colorbar(im, cax=cax)
cb.set_label('mean |SHAP| at position', fontsize=FONT, color=INK)
cb.ax.tick_params(labelsize=FONT, colors=INK, length=2)
cb.outline.set_edgecolor(GRID)

png = OUT / 'Figure_S7_v3.png'
fig.savefig(png, dpi=DPI)
fig.savefig(OUT / 'Figure_S7_v3.pdf')

# equality check, in figure coordinates
pa = ax.get_position(); pb = bax.get_position()
print('panel a %.4f x %.4f   panel b %.4f x %.4f   widths equal: %s  heights equal: %s'
      % (pa.width, pa.height, pb.width, pb.height,
         abs(pa.width - pb.width) < 1e-9, abs(pa.height - pb.height) < 1e-9))

im2 = Image.open(png)
if im2.mode != 'RGB':
    im2 = im2.convert('RGBA')
    flat = Image.new('RGB', im2.size, 'white')
    flat.paste(im2, mask=im2.split()[-1])
    flat.save(png, optimize=True)
print('wrote', png, Image.open(png).size, Image.open(png).mode)
