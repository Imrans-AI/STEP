"""
Figure 3 rebuilt as a single 3 x 3 figure, panels a-i all the same size.

Supersedes fig3_rebuild.py (2 x 4) + fig3_compose.py, which pasted panel i
underneath and drew a second label and an explanatory note into the artwork.
Panel i is now an axes like any other, so its label comes from the same code
path as a-h and there is exactly one of it. The note it carried is already in
the Figure 3 caption and is not redrawn here.

Palette. Model colours are Figure 2's, read from CREATE_FINAL_8SUBPLOT_FIGURE.py
and confirmed against the pixels of the embedded Figure 2:

    STEP #a8e6dc | DAISY #f8b99a | TEINet #b8c5df
    ERGO-LSTM #ecb5d4 | ERGO-AE #c4e69a | ATM-TCR #f7e48a

Those are pastel fills meant to sit behind a black edge, as Figure 2 uses them,
so every mark drawn in them here carries a dark edge or outline too.

Cancer colours. Supplementary Figure S8d is the only embedded figure that plots
melanoma against lung; UPDATE_CANCER_VALIDATION.py draws it with color='red'
and color='blue' at alpha 0.5, which render as #FF7F7F and #7F7FFF. Those
rendered values are reused here, so Figure 3 and S8 agree on the page.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('fig3', 16.5)
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)

Image.MAX_IMAGE_PIXELS = None
BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
OUT = BASE / 'revision/evidence/figures'
NP = BASE / 'revision/evidence/numbers_pass'
INK, MUTED, GRID = '#1A1A1A', '#6B7280', '#9AA7B1'
EDGE = '#333333'

F2 = {'STEP': '#a8e6dc', 'DAISY': '#f8b99a', 'TEINet': '#b8c5df',
      'ERGO-LSTM': '#ecb5d4', 'ERGO-AE': '#c4e69a', 'ATM-TCR': '#f7e48a'}
# Cancer pair. Cancer type is a different variable from model identity, so it
# is encoded outside the Figure 2 pastel band rather than inside it. These two
# clear every model colour by dE >= 45.9 and each other by dE 97.5, against the
# requested floors of 30 and 50, and stay 100.1 apart under deuteranopia. They
# are also the assignment NN_ANALYSIS_CANCER.py already declares for these two
# cancers, so nothing new is invented.
MEL, LUNG = '#c0392b', '#2c6fbb'
NEUTRAL = '#c9cfd6'      # panel g is melanoma only, so no pair is needed
STEP_C = F2['STEP']
OUTLINE = [pe.Stroke(linewidth=3.4, foreground=EDGE), pe.Normal()]

plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['DejaVu Sans', 'Arial'],
                     'savefig.dpi': 900, 'figure.facecolor': 'white'})

pe_df = pd.read_csv(NP / 'per_epitope_v2_corrected_values.csv')
ens = pe_df[pe_df.run == 'ens'].reset_index(drop=True)
P = pd.read_csv(BASE / 'results/baseline_rerun_v2/per_sample_predictions_v2.csv')
y = P.label.values.astype(int)
zc = np.load(NP / 'cancer_ablation_preds.npz')
tr = pd.read_csv(BASE / 'data/splits_600_epitope_v2/train.tsv', sep='\t')
tpairs = set(zip(tr.cdr3.astype(str), tr['antigen.epitope'].astype(str)))

fig, axes = plt.subplots(3, 3, figsize=(16.5, 13.2))
A = axes.ravel()


def tidy(ax, letter, frame=True):
    if frame:
        ax.grid(color=GRID, alpha=0.28, lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(labelsize=8.5, colors=INK)
    # one on-page size across every figure; see panel_label.py
    ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left', color=INK)


# a -- per-epitope distribution
v = ens.roc.values
A[0].hist(v, bins=np.linspace(0, 1, 26), color=STEP_C, edgecolor=EDGE, lw=0.5)
A[0].axvline(v.mean(), color=INK, ls='--', lw=1.5, label=f'mean {v.mean():.3f}')
A[0].axvline(np.median(v), color=INK, ls=':', lw=1.5,
             label=f'median {np.median(v):.3f}')
A[0].axvline(0.5, color=MUTED, lw=1.1, label='chance')
A[0].set_xlabel('Per-epitope ROC-AUC', fontsize=9, color=INK)
A[0].set_ylabel(f'Epitopes (n = {len(v)})', fontsize=9, color=INK)
A[0].legend(frameon=False, fontsize=8, labelcolor=INK, loc='upper left')
tidy(A[0], 'a')

# b -- ROC vs sample count
A[1].scatter(ens.n, v, s=22, color=STEP_C, alpha=0.9, edgecolor=EDGE, lw=0.4)
A[1].axhline(v.mean(), color=INK, ls='--', lw=1.3)
A[1].axhline(0.5, color=MUTED, lw=1.1)
A[1].set_xlabel('Balanced samples per epitope', fontsize=9, color=INK)
A[1].set_ylabel('Per-epitope ROC-AUC', fontsize=9, color=INK)
tidy(A[1], 'b')

# c -- PR curves, Figure 2 colours with a dark outline so pastels read on white
for col, lab in (('STEP_ensemble', 'STEP'), ('DAISY', 'DAISY'),
                 ('ERGO-LSTM', 'ERGO-LSTM')):
    s = P[col].values.astype(float)
    pr, rc, _ = precision_recall_curve(y, s)
    A[2].plot(rc, pr, lw=2.0, color=F2[lab], path_effects=OUTLINE,
              label=f'{lab} (AP {average_precision_score(y, s):.3f})')
A[2].axhline(y.mean(), color=MUTED, ls=':', lw=1.1)
A[2].set_xlabel('Recall', fontsize=9, color=INK)
A[2].set_ylabel('Precision', fontsize=9, color=INK)
A[2].legend(frameon=False, fontsize=8, labelcolor=INK, loc='lower left')
tidy(A[2], 'c')

# d -- AUPR, all six, one Figure 2 colour per model
models = ['STEP_ensemble', 'DAISY', 'ERGO-AE', 'ATM-TCR', 'ERGO-LSTM', 'TEINet']
labels = ['STEP', 'DAISY', 'ERGO-AE', 'ATM-TCR', 'ERGO-LSTM', 'TEINet']
ap = [average_precision_score(y, P[m].values.astype(float)) for m in models]
o = np.argsort(ap)
A[3].barh(range(6), [ap[k] for k in o], height=0.62,
          color=[F2[labels[k]] for k in o], edgecolor=EDGE, lw=0.6)
A[3].set_yticks(range(6))
A[3].set_yticklabels([labels[k] for k in o], fontsize=8.5, color=INK)
for i2, k in enumerate(o):
    A[3].text(ap[k] + 0.012, i2, f'{ap[k]:.3f}', va='center', fontsize=8, color=INK)
A[3].axvline(0.5, color=MUTED, ls=':', lw=1.1)
A[3].set_xlim(0, 0.88)
A[3].set_xlabel('PR-AUC', fontsize=9, color=INK)
tidy(A[3], 'd')

# e -- ROC by epitope length
lens = ens.epitope.astype(str).str.len()
groups = sorted(lens.unique())
data = [v[lens.values == L] for L in groups]
keep = [k for k, g in enumerate(data) if len(g) >= 3]
parts = A[4].violinplot([data[k] for k in keep], positions=range(len(keep)),
                        showextrema=False, widths=0.8)
for b in parts['bodies']:
    b.set_facecolor(STEP_C); b.set_alpha(0.55); b.set_edgecolor(EDGE); b.set_lw(0.5)
rng = np.random.default_rng(0)
for i2, k in enumerate(keep):
    A[4].scatter(np.full(len(data[k]), i2) + rng.normal(0, 0.05, len(data[k])),
                 data[k], s=10, color=STEP_C, alpha=0.95, edgecolor=EDGE, lw=0.3)
    A[4].plot([i2 - 0.18, i2 + 0.18], [np.median(data[k])] * 2, color=INK, lw=2)
A[4].set_xticks(range(len(keep)))
A[4].set_xticklabels([str(groups[k]) for k in keep], fontsize=8.5)
for i2, k in enumerate(keep):
    A[4].text(i2, 1.045, f'n={len(data[k])}', ha='center', va='bottom',
              fontsize=7, color=MUTED)
A[4].set_ylim(-0.05, 1.14)
A[4].axhline(0.5, color=MUTED, lw=1.1)
A[4].set_xlabel('Epitope length (aa)', fontsize=9, color=INK)
A[4].set_ylabel('Per-epitope ROC-AUC', fontsize=9, color=INK)
tidy(A[4], 'e')

# f -- cancer, full and overlap-free, one colour per cancer
rows = []
for tag, f in (('Melanoma', 'data/cancer_specific/melanoma_test.tsv'),
               ('Lung', 'data/cancer_specific/lung_test.tsv')):
    dd = pd.read_csv(BASE / f, sep='\t')
    yy = dd.label.values.astype(int)
    free = np.array([(c, e) not in tpairs for c, e in
                     zip(dd.cdr3.astype(str), dd['antigen.epitope'].astype(str))])
    full = [roc_auc_score(yy, zc[f'{tag.lower()}_corrected_s{s}']) for s in (42, 43, 44)]
    clean = [roc_auc_score(yy[free], zc[f'{tag.lower()}_corrected_s{s}'][free])
             for s in (42, 43, 44)]
    rows.append((tag, np.mean(full), np.std(full, ddof=1),
                 np.mean(clean), np.std(clean, ddof=1), int(free.sum())))
x = np.arange(2)
cols = [MEL, LUNG]
A[5].bar(x - 0.19, [r[1] for r in rows], 0.36, yerr=[r[2] for r in rows],
         color=cols, edgecolor=EDGE, lw=0.6, capsize=4)
A[5].bar(x + 0.19, [r[3] for r in rows], 0.36, yerr=[r[4] for r in rows],
         color=cols, edgecolor=EDGE, lw=0.6, hatch='///', alpha=0.55, capsize=4)
A[5].axhline(0.5, color=MUTED, lw=1.1)
A[5].set_xticks(x)
A[5].set_xticklabels([f'{r[0]}\n(clean n={r[5]})' for r in rows], fontsize=8.5)
A[5].set_ylabel('ROC-AUC', fontsize=9, color=INK)
A[5].set_ylim(0, 1.0)
from matplotlib.patches import Patch
A[5].legend(handles=[Patch(fc='white', ec=EDGE, lw=0.6, label='full set'),
                     Patch(fc='white', ec=EDGE, lw=0.6, hatch='///',
                           label='overlap-free')],
            frameon=False, fontsize=8, labelcolor=INK, loc='upper right')
tidy(A[5], 'f')

# g -- melanoma per-epitope
mel = pd.read_csv(BASE / 'data/cancer_specific/melanoma_test.tsv', sep='\t')
ym = mel.label.values.astype(int)
me = mel['antigen.epitope'].astype(str).values
pm = np.mean([zc[f'melanoma_corrected_s{s}'] for s in (42, 43, 44)], axis=0)
g = []
for e in sorted(set(me)):
    ix = np.where(me == e)[0]
    if len(ix) >= 5 and len(np.unique(ym[ix])) == 2:
        g.append((e, roc_auc_score(ym[ix], pm[ix]), len(ix)))
g.sort(key=lambda r: -r[1])
g = g[:12]
A[6].barh(range(len(g)), [r[1] for r in g], height=0.62, color=NEUTRAL,
          edgecolor=EDGE, lw=0.6)
A[6].set_yticks(range(len(g)))
A[6].set_yticklabels([f'{r[0]} ({r[2]})' for r in g], fontsize=7.2, color=INK)
A[6].invert_yaxis()
A[6].axvline(0.5, color=MUTED, lw=1.1)
A[6].set_xlabel('Per-epitope ROC-AUC (melanoma)', fontsize=9, color=INK)
tidy(A[6], 'g')

# h -- cancer scatter, same two colours
for tag, mk, c in (('melanoma', 'o', MEL), ('lung', 's', LUNG)):
    dd = pd.read_csv(BASE / ('data/cancer_specific/%s_test.tsv' % tag), sep='\t')
    yy = dd.label.values.astype(int)
    ee = dd['antigen.epitope'].astype(str).values
    pp = np.mean([zc[f'{tag}_corrected_s{s}'] for s in (42, 43, 44)], axis=0)
    xs, ys = [], []
    for e in sorted(set(ee)):
        ix = np.where(ee == e)[0]
        if len(ix) >= 5 and len(np.unique(yy[ix])) == 2:
            xs.append(len(ix)); ys.append(roc_auc_score(yy[ix], pp[ix]))
    A[7].scatter(xs, ys, s=34, marker=mk, color=c, alpha=0.95,
                 edgecolor=EDGE, lw=0.4, label=tag)
A[7].set_xscale('log')
A[7].axhline(0.5, color=MUTED, lw=1.1)
A[7].set_xlabel('Samples per epitope', fontsize=9, color=INK)
A[7].set_ylabel('Per-epitope ROC-AUC', fontsize=9, color=INK)
A[7].legend(frameon=False, fontsize=8, labelcolor=INK, loc='lower right')
tidy(A[7], 'h')

# i -- melanoma UMAP, now recomputed on the corrected checkpoint and drawn
# from the coordinates rather than pasted in as a crop of the submitted
# raster. fig3i_umap_v2.py hooks the penultimate layer of
# checkpoints_v2/corrected_seed42 and reduces with the submitted parameters,
# n_neighbors=15, min_dist=0.3, random_state=42. A single model, not the
# ensemble: embeddings from independently initialised networks occupy
# unrelated spaces and cannot be averaged, unlike probabilities.
_u = np.load(OUT / 'umap_melanoma_v2.npz', allow_pickle=True)
_xy, _lab = _u['umap'], _u['labels']
_b = _lab == 1
A[8].scatter(_xy[~_b, 0], _xy[~_b, 1], s=7, c=LUNG, alpha=0.55,
             linewidths=0.2, edgecolors=EDGE, label='Non-binding')
A[8].scatter(_xy[_b, 0], _xy[_b, 1], s=7, c=MEL, alpha=0.55,
             linewidths=0.2, edgecolors=EDGE, label='Binding')
A[8].set_xlabel('UMAP 1'); A[8].set_ylabel('UMAP 2')
A[8].legend(frameon=False, fontsize=8, labelcolor=INK, loc='best', markerscale=1.8)
tidy(A[8], 'i')
from sklearn.metrics import silhouette_score as _sil
print('panel i: %d points, silhouette %.3f' % (len(_lab), _sil(_xy, _lab)))

fig.tight_layout(w_pad=2.4, h_pad=3.2)
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'Figure_3_rebuilt_v3.{ext}', bbox_inches='tight')

# matplotlib writes RGBA; Word has no use for the alpha channel and some
# viewers composite it unpredictably. Flatten onto white and store RGB.
png = OUT / 'Figure_3_rebuilt_v3.png'
im = Image.open(png)
if im.mode in ('RGBA', 'LA', 'P'):
    im = im.convert('RGBA')
    flat = Image.new('RGB', im.size, 'white')
    flat.paste(im, mask=im.split()[-1])
    flat.save(png, optimize=True)
    print('flattened RGBA -> RGB on white')
print('wrote', png, Image.open(png).mode)
