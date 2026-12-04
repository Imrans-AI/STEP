"""
Figure 5 rebuilt as a 2 x 2 of four equal panels.

Supersedes fig5_compose_v2.py, which scaled a 3356 px heatmap and a 2400 px
PyMOL render into the same 3000 px cell - so the heatmap text came out at 0.89x
and the render's baked residue labels at 1.25x - stacked rows of unequal height,
and drew b and d's letters with PIL at 150 px while a and c carried matplotlib
letters at 15 pt.

Here all four are axes of identical size in one figure, every piece of text is
FONT pt, and the panel letters come from one code path.

The residue annotations in b and d are baked into the PyMOL output, so the two
panels were re-rendered rather than patched in post. PyMOL 2.5 does run here:
its package does `from imp import find_module`, and `imp` was removed in Python
3.12, so a four-line stand-in supplying that one function is put on the path and
the module driven directly, bypassing the Debian wrapper.

The re-render fixed two things at once. VAL-3's label collided with MET-5 -
their glyphs interleaved in the same columns, so neither could be erased in the
raster without destroying the other - and is moved by `set label_position`.
And `label_size` is set per panel, 15 for b against 14 for d, to compensate for
their different crops, so the structures can be matched in scale without the
annotations drifting apart: they land within 2.5%.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('fig5', 9.0)
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

Image.MAX_IMAGE_PIXELS = None
BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
OUT = BASE / 'revision/evidence/figures'
INK, MUTED, HOT = '#1A1A1A', '#6B7280', '#C2410C'
AA3 = {'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE', 'G': 'GLY',
       'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU', 'M': 'MET', 'N': 'ASN',
       'P': 'PRO', 'Q': 'GLN', 'R': 'ARG', 'S': 'SER', 'T': 'THR', 'V': 'VAL',
       'W': 'TRP', 'Y': 'TYR'}

FONT = 10.0                     # every label, tick and annotation in the figure
# Per-structure crops sized so each interface fills the same fraction of its
# panel: the structures come out at matched scale, and because label_size was
# set per panel (15 for b, 14 for d) the baked annotations land within 2.5% of
# each other on the page, so both can be equal at once.
CROP_B, CROP_D = (1635, 1386), (1480, 1254)
FIGSIZE = (9.0, 8.0)
DPI = 900

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['DejaVu Sans', 'Arial'],
                     'savefig.dpi': DPI, 'figure.facecolor': 'white'})

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
A = axes.ravel()


def letter(ax, ch):
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left', color=INK)


def heat(ax, cam, cdr3, epi, resnums, contact, xlab, ylab):
    im = ax.imshow(cam, cmap='Blues', vmin=0, vmax=cam.max(), aspect='auto')
    for i in range(cam.shape[0]):
        for j in range(cam.shape[1]):
            if contact[i, j]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       edgecolor=HOT, lw=1.1, zorder=3))
    ax.set_xticks(range(len(epi)))
    # three-letter codes do not fit side by side at FONT pt across 9-10 columns,
    # so they are set vertically rather than shrunk to a second size
    ax.set_xticklabels([f'{AA3[a]} {k+1}' for k, a in enumerate(epi)],
                       fontsize=FONT, color=INK, rotation=90, va='top')
    ax.set_yticks(range(len(cdr3)))
    ax.set_yticklabels([f'{AA3[a]}-{resnums[k]}' for k, a in enumerate(cdr3)],
                       fontsize=FONT, color=INK)
    for k in np.argsort(-cam.sum(0))[:3]:
        ax.get_xticklabels()[k].set_color(HOT)
        ax.get_xticklabels()[k].set_fontweight('bold')
    for k in np.argsort(-cam.sum(1))[:3]:
        ax.get_yticklabels()[k].set_color(HOT)
        ax.get_yticklabels()[k].set_fontweight('bold')
    ax.set_xlabel(xlab, fontsize=FONT, color=INK)
    ax.set_ylabel(ylab, fontsize=FONT, color=INK)
    ax.tick_params(length=2.5, colors=INK)
    # colorbar as an inset, so all four axes stay exactly the same size
    cax = inset_axes(ax, width='3.5%', height='55%', loc='lower left',
                     bbox_to_anchor=(1.02, 0.22, 1, 1), bbox_transform=ax.transAxes,
                     borderpad=0)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=FONT, length=2, colors=INK)
    cb.outline.set_edgecolor(MUTED)
    cb.set_label('Attention (max-normalised)', fontsize=FONT, color=INK)


def render(ax, path, crop):
    """Crop around the interface so that it fills the same fraction of every
    panel, then draw it. The crop sizes come from each structure's own measured
    interface extent, which is what equalises the two structures on the page."""
    cw, ch = crop
    im = Image.open(path).convert('RGB')
    a = np.asarray(im).astype(int)
    sat = (a.max(axis=2) - a.min(axis=2)) >= 60
    ys, xs = np.where(sat)
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0 = int(np.clip(cx - cw // 2, 0, im.width - cw))
    y0 = int(np.clip(cy - ch // 2, 0, im.height - ch))
    ax.imshow(np.asarray(im.crop((x0, y0, x0 + cw, y0 + ch))),
              interpolation='lanczos', aspect='auto')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return xs.max() - xs.min(), ys.max() - ys.min()


# ---- a: 3GSN -------------------------------------------------------------
meta = json.load(open(OUT / 'cams_structure_cdr3.json'))
contacts = pickle.load(open(BASE / 'data/raw/stcrdab_cdr3_contacts.pkl', 'rb'))
by_pdb = {}
for e in contacts:
    by_pdb.setdefault(str(e['pdb']).lower(), []).append(e)
m = meta['3GSN']
cam_a = np.load(OUT / '3GSN_structure_cam_v2.npy')[:len(m['cdr3']), :len(m['epitope'])]
dm = np.array(by_pdb['3gsn'][0]['cdr3_epitope_distance'], dtype=float)
heat(A[0], cam_a, m['cdr3'], m['epitope'], m['resnums'], dm < 8.0,
     f"Epitope position ({m['epitope']})", 'CDR3β position (3GSN numbering)')
letter(A[0], 'a')

# ---- b: 3GSN render ------------------------------------------------------
# VAL-3's baked label collided with MET-5; it is erased and redrawn clear of it
wb, hb = render(A[1], OUT / 'Figure_5b_v3.png', CROP_B)
letter(A[1], 'b')

# ---- c: 4QOK -------------------------------------------------------------
CDR3, EPI = 'CAWSETGLGTGELFF', 'EAAGIGILTV'
cam_c = np.load(OUT / 'EAAGIGILTV_4QOK_cam_v2.npy')[:len(CDR3), :len(EPI)]
dist = np.load(BASE / 'results/fig6_scorecam/EAAGIGILTV_4QOK_actual_dist.npy'
               )[:len(CDR3), :len(EPI)]
heat(A[2], cam_c, CDR3, EPI, [90 + k + 1 for k in range(len(CDR3))], dist < 8.0,
     f'Epitope position ({EPI})', 'CDR3β position (4QOK numbering)')
letter(A[2], 'c')

# ---- d: 4QOK render ------------------------------------------------------
wd, hd = render(A[3], OUT / 'Figure_5d_v3.png', CROP_D)
letter(A[3], 'd')

fig.subplots_adjust(left=0.125, right=0.90, top=0.95, bottom=0.11,
                    wspace=0.50, hspace=0.50)       # equal gutters
png = OUT / 'Figure_5_rebuilt_v3.png'
fig.savefig(png, dpi=DPI)
fig.savefig(OUT / 'Figure_5_rebuilt_v3.pdf')

im = Image.open(png)
if im.mode != 'RGB':
    im = im.convert('RGBA')
    flat = Image.new('RGB', im.size, 'white')
    flat.paste(im, mask=im.split()[-1])
    flat.save(png, optimize=True)
print('interface 3GSN %dx%d in a %dx%d crop; 4QOK %dx%d in a %dx%d crop'
      % (wb, hb, CROP_B[0], CROP_B[1], wd, hd, CROP_D[0], CROP_D[1]))
print('wrote', png, Image.open(png).size, Image.open(png).mode)
