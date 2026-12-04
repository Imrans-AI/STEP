"""
Supplementary Figure S4, top-epitope analysis, rebuilt from source.

Derived from REGENERATE_TOP_20_EPITOPES_FIG_V2.py, which produced the submitted
raster (results/top_20_epitopes_analysis.png, md5 d975735866bd = word/media/
image5.png in STEP_Supplementary_FINAL.docx). Two of its three siblings share
the panel titles: INVESTIGATE_TOP20_TEST.py only prints, and
REGENERATE_TOP_20_EPITOPES_FIG.py is the predecessor V2 backed up as
results/backups/top_20_epitopes_analysis_V1_20260520_113818.png. V2 is the one
that wrote the submitted file.

Changes:

  1. panel letters a-d at (-0.10, 1.06), 14 pt bold;
  2. panel d is recomputed. The submitted panel read
     results/per_epitope_performance_balanced.csv, the stale per-epitope table
     that CLAUDE.md records as superseded (254 rows, 49 at n >= 10; its 225/254
     counts came from a file that does not reproduce 0.7549). Per-epitope
     ROC-AUC is computed here the canonical way, from per-sample predictions,
     and on the corrected v2 run: results/baseline_rerun_v2/
     per_sample_predictions_v2.csv, column STEP_ensemble, the same source and
     column Figure 3 uses.

     Criterion: epitopes of the v2 balanced test with at least 10 samples AND
     both classes present, ranked by ROC-AUC, ties broken by sample count.
     59 of the 576 test epitopes qualify. The both-classes clause is not
     optional -- ROC-AUC is undefined without it -- and the submitted table
     had no such column. n >= 10 is kept rather than the project's n >= 5
     because at n >= 5 there are 134 epitopes at ROC = 1.000, so every one of
     the 20 bars would be the same length and the panel would show nothing;
     at n >= 10 eight are perfect and the panel keeps its range. The criterion
     is stated in the caption.

     Panels a-c are untouched and still read the submitted split
     (data/splits_600_epitope/train.tsv), so they stay comparable to the
     submitted figure; only panel d moves to v2.
  3. 900 dpi, flattened to RGB.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('s4', 14.0)
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

OUT = Path('revision/evidence/figures')
OUT.mkdir(parents=True, exist_ok=True)
DPI = 900
MIN_N = 10

# ---------------------------------------------------------------- panels a-c: unchanged
train = pd.read_csv('data/splits_600_epitope/train.tsv', sep='\t')
train_counts = train['antigen.epitope'].value_counts()
train_pos = train[train['label'] == 1]['antigen.epitope'].value_counts()
train_neg = train[train['label'] == 0]['antigen.epitope'].value_counts()
top20_train = train_counts.head(20).index.tolist()

# ---------------------------------------------------------------- panel d: canonical, v2
P = pd.read_csv('results/baseline_rerun_v2/per_sample_predictions_v2.csv')
rows = []
for epitope, g in P.groupby('antigen.epitope'):
    if len(g) >= MIN_N and g['label'].nunique() == 2:
        rows.append(dict(Epitope=epitope, N_Samples=len(g), N_Pos=int(g['label'].sum()),
                         ROC_AUC=roc_auc_score(g['label'], g['STEP_ensemble'])))
per_epi = pd.DataFrame(rows)
top20_test_roc = per_epi.sort_values(['ROC_AUC', 'N_Samples'],
                                     ascending=[False, False]).head(20)
print(f'[panel d] {len(P)} samples, {P["antigen.epitope"].nunique()} epitopes; '
      f'{len(per_epi)} qualify at n >= {MIN_N} with both classes; '
      f'overall STEP_ensemble ROC = {roc_auc_score(P["label"], P["STEP_ensemble"]):.4f}')
print(top20_test_roc.to_string(index=False))

# ---------------------------------------------------------------- figure
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10,
    'axes.linewidth': 1.0,
    'savefig.dpi': DPI,
    'savefig.bbox': 'tight',
    'figure.facecolor': 'white',
})

fig, axes = plt.subplots(2, 2, figsize=(14, 10))


def letter(ax, ch):
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left')


# a
ax = axes[0, 0]
top20_train_rev = top20_train[::-1]
counts = [train_counts[e] for e in top20_train_rev]
ax.barh(range(len(top20_train_rev)), counts, color='#4A90D9', edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(top20_train_rev)))
ax.set_yticklabels(top20_train_rev, fontsize=9)
ax.set_xlabel('Training samples')
ax.set_ylabel('Epitope')
ax.set_title('Top 20 epitopes by training frequency', fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
letter(ax, 'a')

# b
ax = axes[0, 1]
pos_counts = [train_pos.get(e, 0) for e in top20_train_rev]
neg_counts = [train_neg.get(e, 0) for e in top20_train_rev]
y_pos = np.arange(len(top20_train_rev))
ax.barh(y_pos, pos_counts, color='#5BB85B', edgecolor='black', linewidth=0.5, label='Positive')
ax.barh(y_pos, neg_counts, left=pos_counts, color='#E55A5A', edgecolor='black',
        linewidth=0.5, label='Negative')
ax.set_yticks(y_pos)
ax.set_yticklabels(top20_train_rev, fontsize=9)
ax.set_xlabel('Sample count')
ax.set_title('Positive vs negative samples', fontsize=11, fontweight='bold')
ax.legend(loc='lower right', frameon=True)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
letter(ax, 'b')

# c
ax = axes[1, 0]
lengths = [len(e) for e in top20_train]
length_counts = pd.Series(lengths).value_counts().sort_index()
ax.bar(length_counts.index, length_counts.values, width=0.6,
       color='#F0995C', edgecolor='black', linewidth=0.8)
ax.set_xlabel('Epitope length (amino acids)')
ax.set_ylabel('Count')
ax.set_title('Length distribution of top 20 epitopes', fontsize=11, fontweight='bold')
ax.set_xticks(range(min(lengths), max(lengths) + 1))
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
letter(ax, 'c')

# d
ax = axes[1, 1]
top20_test_rev = top20_test_roc.iloc[::-1]
colors = ['#2A9D8F' if r >= 0.9 else '#E9C46A' if r >= 0.7 else '#E76F51'
          for r in top20_test_rev['ROC_AUC']]
ax.barh(range(len(top20_test_rev)), top20_test_rev['ROC_AUC'],
        color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(top20_test_rev)))
ax.set_yticklabels(top20_test_rev['Epitope'].tolist(), fontsize=9)
ax.set_xlabel('ROC-AUC')
ax.set_ylabel('Epitope')
ax.set_title(f'Top 20 test epitopes by ROC-AUC (n ≥ {MIN_N} samples)',
             fontsize=11, fontweight='bold')
ax.set_xlim(0, 1.0)
ax.axvline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
ax.axvline(0.9, color='#2A9D8F', linestyle=':', linewidth=0.8, alpha=0.6)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)
letter(ax, 'd')

plt.tight_layout()
png = OUT / 'Figure_S4_v2.png'
fig.savefig(png, dpi=DPI, bbox_inches='tight')
fig.savefig(OUT / 'Figure_S4_v2.pdf', bbox_inches='tight')
plt.close(fig)

from PIL import Image                                             # noqa: E402
Image.MAX_IMAGE_PIXELS = None
im = Image.open(png)
if im.mode != 'RGB':
    bg = Image.new('RGB', im.size, 'white')
    bg.paste(im, mask=im.split()[-1] if im.mode == 'RGBA' else None)
    bg.save(png)
    im = Image.open(png)
print(f'wrote {png} {im.size} {im.mode}')

json.dump(dict(min_n=MIN_N, n_qualifying=len(per_epi),
               n_test_epitopes=int(P['antigen.epitope'].nunique()),
               top20=top20_test_roc.to_dict('records')),
          open(OUT / 'Figure_S4_v2_values.json', 'w'), indent=1, default=float)
print('wrote values json')
