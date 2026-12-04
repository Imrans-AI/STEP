"""
Supplementary Figure S8, cancer validation, rebuilt from source.

Derived from UPDATE_CANCER_VALIDATION.py, which produced the submitted raster
(results/cancer_validation_comprehensive.png, md5 581e796abe7a = word/media/
image9.png in STEP_Supplementary_FINAL.docx). Everything that determines the
content -- checkpoint, test files, metric code, panel order, per-epitope rule
-- is carried over unchanged. Three things differ, all deliberate:

  1. panel letters a-d drawn at (-0.10, 1.06), 14 pt bold, matching the
     convention of Figures 3, 5 and S7;
  2. panel d's melanoma/lung pair is #C0392B / #2C6FBB, set here in the
     plotting code rather than remapped in the raster afterwards. The
     submitted figure drew both histograms with alpha=0.5, so the rendered
     colours were #FF7F7F / #7F7FFF over white with #7F3FBF where they met.
     Alpha cannot produce the required colours -- solving #C0392B = a*c +
     (1-a)*white at a=0.5 needs a negative green channel -- so the overlay is
     composited explicitly instead: each histogram is filled opaque and the
     intersection, min(density_mel, density_lung) on the union of both bin
     edge sets, is filled over the top in #5C425A. That reproduces exactly
     what alpha compositing draws, in the three chosen colours;
  3. 900 dpi instead of 300, flattened to RGB.

Run from the repo root. Loads the 1.5 GB physchem map cache (PhysChemOnlyDataset
calls np.load without mmap) and runs the model on GPU, so run it detached and
on its own.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('s8', 16.0)
import json
import os
import sys
import warnings
from pathlib import Path

# the source script sits at the repo root, so `models` is importable from its
# own directory; this one does not, so put the root on the path explicitly
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader

from models.step_model import STEPModel
from models.dataset_physchem_only import PhysChemOnlyDataset

warnings.filterwarnings('ignore')

OUT = Path('revision/evidence/figures')
OUT.mkdir(parents=True, exist_ok=True)
CKPT = 'models/checkpoints/step_600epi_20260402_164333/best_model.pt'
DPI = 900

# the pair carried over from Figure 3 panels f/h; cancer type is a different
# variable from model identity, so these clear all six model colours at dE >= 30
MEL, LUNG = '#C0392B', '#2C6FBB'
OVERLAP = '#5C425A'          # mean of the pair, x0.78 -- the composited meet

# ---------------------------------------------------------------- unchanged from source
cancer_antigens = {
    'TPRVTGGGAM': {'Cancer': 'Melanoma', 'Antigen': 'NY-ESO-1', 'HLA': 'A*02:01'},
    'EAAGIGILTV': {'Cancer': 'Melanoma', 'Antigen': 'MART-1', 'HLA': 'A*02:01'},
    'ELAGIGILTV': {'Cancer': 'Melanoma', 'Antigen': 'MART-1', 'HLA': 'A*02:01'},
    'AAGIGILTV':  {'Cancer': 'Melanoma', 'Antigen': 'MART-1', 'HLA': 'A*02:01'},
    'YMDGTMSQV':  {'Cancer': 'Melanoma', 'Antigen': 'Tyrosinase', 'HLA': 'A*02:01'},
    'IMDQVPFSV':  {'Cancer': 'Melanoma', 'Antigen': 'gp100', 'HLA': 'A*02:01'},
    'ITDQVPFSV':  {'Cancer': 'Melanoma', 'Antigen': 'gp100', 'HLA': 'A*02:01'},
    'KTWGQYWQV':  {'Cancer': 'Melanoma', 'Antigen': 'gp100', 'HLA': 'A*02:01'},
    'SLLMWITQV':  {'Cancer': 'Melanoma', 'Antigen': 'NY-ESO-1', 'HLA': 'A*02:01'},
    'SLLMWITQC':  {'Cancer': 'Melanoma', 'Antigen': 'NY-ESO-1', 'HLA': 'A*02:01'},
    'KLVVVGADGV': {'Cancer': 'Lung', 'Antigen': 'KRAS G12V', 'HLA': 'A*11:01'},
    'YLDLALMSV':  {'Cancer': 'Lung', 'Antigen': 'p53', 'HLA': 'A*02:01'},
    'KSFKVDQNL':  {'Cancer': 'Lung', 'Antigen': 'NY-ESO-1', 'HLA': 'A*02:01'},
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[model] device={device}')
model = STEPModel(use_structure_priors=True).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device,
                                 weights_only=False)['model_state_dict'])
model.eval()
print('[model] checkpoint loaded')


def evaluate_dataset(test_file, name):
    loader = DataLoader(PhysChemOnlyDataset(test_file), batch_size=128, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for physchem, global_feat, y in loader:
            preds.extend(model(physchem.to(device), global_feat.to(device)).cpu().numpy())
            labels.extend(y.numpy())
    preds, labels = np.array(preds), np.array(labels)
    r = dict(name=name, samples=len(labels), positive=int(labels.sum()),
             roc_auc=roc_auc_score(labels, preds),
             pr_auc=average_precision_score(labels, preds),
             predictions=preds, labels=labels)
    print(f'  {name}: n={r["samples"]} pos={r["positive"]} '
          f'ROC={r["roc_auc"]:.4f} PR={r["pr_auc"]:.4f}')
    return r


def per_epitope_analysis(test_file, results):
    df = pd.read_csv(test_file, sep='\t')
    df['prediction'] = results['predictions']
    out = []
    # iterate in order of first appearance, as the source does: pandas' sort is
    # stable, so this is what fixes the order of the ties at ROC = 1.000 that
    # panels b and c are full of. groupby() would sort alphabetically and
    # silently reorder those bars.
    for epitope in df['antigen.epitope'].unique():
        epi = df[df['antigen.epitope'] == epitope]
        n_pos = int(epi['label'].sum())
        n_neg = len(epi) - n_pos
        if n_pos >= 2 and n_neg >= 2:
            info = cancer_antigens.get(epitope, {})
            out.append(dict(Epitope=epitope, Cancer=info.get('Cancer', 'Unknown'),
                            Antigen=info.get('Antigen', 'Unknown'),
                            HLA=info.get('HLA', 'Unknown'), N_Samples=len(epi),
                            N_Pos=n_pos,
                            ROC_AUC=roc_auc_score(epi['label'], epi['prediction']),
                            PR_AUC=average_precision_score(epi['label'], epi['prediction']),
                            Mean_Pred=epi['prediction'].mean()))
    return pd.DataFrame(out).sort_values('ROC_AUC', ascending=False)


mel_results = evaluate_dataset('data/cancer_specific/melanoma_test.tsv', 'Melanoma')
lung_results = evaluate_dataset('data/cancer_specific/lung_test.tsv', 'Lung Cancer')
mel_per_epi = per_epitope_analysis('data/cancer_specific/melanoma_test.tsv', mel_results)
lung_per_epi = per_epitope_analysis('data/cancer_specific/lung_test.tsv', lung_results)

# ---------------------------------------------------------------- figure
plt.rcParams.update({'savefig.dpi': DPI, 'figure.facecolor': 'white'})
fig, axes = plt.subplots(2, 2, figsize=(16, 12))


def letter(ax, ch):
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left')


# a: overall
ax1 = axes[0, 0]
cancers = ['Melanoma', 'Lung']
roc_vals = [mel_results['roc_auc'], lung_results['roc_auc']]
pr_vals = [mel_results['pr_auc'], lung_results['pr_auc']]
x = np.arange(len(cancers))
width = 0.35
bars1 = ax1.bar(x - width / 2, roc_vals, width, label='ROC-AUC', color='#3498db', edgecolor='black')
bars2 = ax1.bar(x + width / 2, pr_vals, width, label='PR-AUC', color='#e74c3c', edgecolor='black')
for bars, vals in [(bars1, roc_vals), (bars2, pr_vals)]:
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{val:.3f}', ha='center', fontweight='bold', fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels(cancers, fontsize=12)
ax1.set_ylabel('AUC', fontsize=12, fontweight='bold')
ax1.set_title('STEP Performance on Cancer Datasets', fontsize=14, fontweight='bold')
ax1.set_ylim([0, 1.05])
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)
letter(ax1, 'a')

# b / c: per-epitope
for ax, table, title, key, ch in ((axes[0, 1], mel_per_epi, 'Melanoma: Top 10 Epitopes', 'Melanoma', 'b'),
                                  (axes[1, 0], lung_per_epi, 'Lung Cancer: Top 10 Epitopes', 'Lung', 'c')):
    top = table.head(10)
    colors = ['green' if c == key else 'gray' for c in top['Cancer']]
    ax.barh(range(len(top)), top['ROC_AUC'], color=colors, edgecolor='black')
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['Epitope'], fontsize=10)
    ax.set_xlabel('ROC-AUC', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim([0, 1.05])
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    letter(ax, ch)

# d: score distributions, composited explicitly so the two chosen colours survive
ax4 = axes[1, 1]
mh, me = np.histogram(mel_results['predictions'], bins=30, density=True)
lh, le = np.histogram(lung_results['predictions'], bins=30, density=True)
ax4.stairs(mh, me, fill=True, color=MEL, zorder=1)
ax4.stairs(lh, le, fill=True, color=LUNG, zorder=2)

grid = np.unique(np.concatenate([me, le]))
mids = (grid[:-1] + grid[1:]) / 2


def density_at(h, edges, xs):
    idx = np.clip(np.searchsorted(edges, xs, side='right') - 1, 0, len(h) - 1)
    v = h[idx].astype(float)
    v[(xs < edges[0]) | (xs >= edges[-1])] = 0.0
    return v


ax4.stairs(np.minimum(density_at(mh, me, mids), density_at(lh, le, mids)),
           grid, fill=True, color=OVERLAP, zorder=3)
ax4.set_xlabel('Prediction Score', fontsize=12, fontweight='bold')
ax4.set_ylabel('Density', fontsize=12, fontweight='bold')
ax4.set_title('Score Distribution: Cancer Datasets', fontsize=14, fontweight='bold')
ax4.legend(handles=[Patch(facecolor=MEL, label='Melanoma'),
                    Patch(facecolor=LUNG, label='Lung Cancer')], fontsize=11)
ax4.grid(alpha=0.3)
letter(ax4, 'd')

plt.suptitle('STEP Cancer Validation Analysis', fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
png = OUT / 'Figure_S8_v2.png'
fig.savefig(png, dpi=DPI, bbox_inches='tight')
fig.savefig(OUT / 'Figure_S8_v2.pdf', bbox_inches='tight')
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

json.dump(dict(melanoma={k: v for k, v in mel_results.items() if k not in ('predictions', 'labels')},
               lung={k: v for k, v in lung_results.items() if k not in ('predictions', 'labels')},
               mel_top10=mel_per_epi.head(10)[['Epitope', 'Cancer', 'N_Samples', 'ROC_AUC']].to_dict('records'),
               lung_top10=lung_per_epi.head(10)[['Epitope', 'Cancer', 'N_Samples', 'ROC_AUC']].to_dict('records')),
          open(OUT / 'Figure_S8_v2_values.json', 'w'), indent=1, default=float)
print('wrote values json')
