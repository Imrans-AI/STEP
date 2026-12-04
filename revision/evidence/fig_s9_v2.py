"""
Supplementary Figure S9, model output on the imbalanced test set, rebuilt from
source.

Derived from DOCUMENT_STEP_OUTPUT.py, which produced the submitted raster
(results/step_output_analysis.png, md5 f1debc533856 = word/media/image10.png in
STEP_Supplementary_FINAL.docx). Only the figure-producing part is carried over;
the script's long printed commentary is not. Every number the panels draw comes
from the same file and the same arithmetic.

Changes: panel letters a-f at (-0.10, 1.06), 14 pt bold; 900 dpi; flattened to
RGB. Six panels, not four -- the grid is 2x3.

Content is unchanged. The input, results/STEP_predictions_per_sample.csv
(29,948 rows, the imbalanced test set at 5.53% positive), is the submitted-era
file and is left alone: the brief moved only S4's panel d to the v2 run.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('s9', 18.0)
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, confusion_matrix

OUT = Path('revision/evidence/figures')
OUT.mkdir(parents=True, exist_ok=True)
DPI = 900

preds_df = pd.read_csv('results/STEP_predictions_per_sample.csv')
pos_preds = preds_df[preds_df['label'] == 1]['prediction']
neg_preds = preds_df[preds_df['label'] == 0]['prediction']

fpr, tpr, thresholds_roc = roc_curve(preds_df['label'], preds_df['prediction'])
optimal_threshold_j = thresholds_roc[np.argmax(tpr - fpr)]
print(f'[S9] n={len(preds_df)}  pos={int(preds_df["label"].sum())}  '
      f'Youden tau={optimal_threshold_j:.4f}')

# calibration bins, as in the source
bins = np.linspace(0, 1, 11)
bin_centers = (bins[:-1] + bins[1:]) / 2
calibration_data = []
for i in range(len(bins) - 1):
    mask = (preds_df['prediction'] >= bins[i]) & (preds_df['prediction'] < bins[i + 1])
    if mask.sum() > 0:
        calibration_data.append({'Mean_Pred': bin_centers[i],
                                 'Actual_Rate': preds_df[mask]['label'].mean(),
                                 'Count': int(mask.sum())})
calib_df = pd.DataFrame(calibration_data)

score_ranges = [
    (0.0, 0.3, 'Very Low', 'Unlikely to bind'),
    (0.3, 0.5, 'Low', 'Probably non-binding'),
    (0.5, 0.7, 'Medium', 'Uncertain, possible binding'),
    (0.7, 0.9, 'High', 'Likely binding'),
    (0.9, 1.0, 'Very High', 'Very likely binding'),
]

# ---------------------------------------------------------------- figure
plt.rcParams.update({'savefig.dpi': DPI, 'figure.facecolor': 'white'})
fig, axes = plt.subplots(2, 3, figsize=(18, 12))


def letter(ax, ch):
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left')


# a: score distribution
ax1 = axes[0, 0]
ax1.hist(pos_preds, bins=50, alpha=0.7, label='Binding', color='green', density=True)
ax1.hist(neg_preds, bins=50, alpha=0.7, label='Non-binding', color='red', density=True)
ax1.axvline(optimal_threshold_j, color='black', linestyle='--', linewidth=2,
            label=f'Optimal: {optimal_threshold_j:.3f}')
ax1.set_xlabel('Prediction Score', fontsize=12, fontweight='bold')
ax1.set_ylabel('Density', fontsize=12, fontweight='bold')
ax1.set_title('Score Distribution by True Label', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)
letter(ax1, 'a')

# b: calibration
ax2 = axes[0, 1]
ax2.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', linewidth=2)
ax2.plot(calib_df['Mean_Pred'], calib_df['Actual_Rate'], 'o-', linewidth=2,
         markersize=8, label='STEP')
ax2.set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
ax2.set_ylabel('Actual Positive Rate', fontsize=12, fontweight='bold')
ax2.set_title('Calibration Plot', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(alpha=0.3)
letter(ax2, 'b')

# c: sensitivity / specificity
ax3 = axes[0, 2]
thresh_range = np.linspace(0.1, 0.9, 50)
tpr_vals, tnr_vals = [], []
for t in thresh_range:
    tn, fp, fn, tp = confusion_matrix(
        preds_df['label'], (preds_df['prediction'] >= t).astype(int)).ravel()
    tpr_vals.append(tp / (tp + fn))
    tnr_vals.append(tn / (tn + fp))
ax3.plot(thresh_range, tpr_vals, label='Sensitivity (TPR)', linewidth=2)
ax3.plot(thresh_range, tnr_vals, label='Specificity (TNR)', linewidth=2)
ax3.axvline(optimal_threshold_j, color='red', linestyle='--', linewidth=2,
            label=f'Optimal: {optimal_threshold_j:.3f}')
ax3.set_xlabel('Threshold', fontsize=12, fontweight='bold')
ax3.set_ylabel('Rate', fontsize=12, fontweight='bold')
ax3.set_title('Sensitivity/Specificity vs Threshold', fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(alpha=0.3)
letter(ax3, 'c')

# d: confusion matrix
ax4 = axes[1, 0]
cm_optimal = confusion_matrix(preds_df['label'],
                              (preds_df['prediction'] >= optimal_threshold_j).astype(int))
sns.heatmap(cm_optimal, annot=True, fmt='d', cmap='Blues', ax=ax4, cbar=False)
ax4.set_xlabel('Predicted', fontsize=12, fontweight='bold')
ax4.set_ylabel('Actual', fontsize=12, fontweight='bold')
ax4.set_title(f'Confusion Matrix (Threshold={optimal_threshold_j:.3f})',
              fontsize=14, fontweight='bold')
letter(ax4, 'd')

# e: confidence bands
ax5 = axes[1, 1]
range_counts, range_labels = [], []
for low, high, conf, _ in score_ranges:
    mask = (preds_df['prediction'] >= low) & (preds_df['prediction'] < high)
    range_counts.append(int(mask.sum()))
    range_labels.append(f'{low:.1f}-{high:.1f}\n{conf}')
ax5.bar(range(len(range_counts)), range_counts, color='steelblue', edgecolor='black')
ax5.set_xticks(range(len(range_labels)))
ax5.set_xticklabels(range_labels, fontsize=10)
ax5.set_ylabel('Count', fontsize=12, fontweight='bold')
ax5.set_title('Distribution by Confidence Level', fontsize=14, fontweight='bold')
ax5.grid(axis='y', alpha=0.3)
letter(ax5, 'e')

# f: precision / recall / F1
ax6 = axes[1, 2]
precision_vals, recall_vals, f1_vals = [], [], []
for t in thresh_range:
    tn, fp, fn, tp = confusion_matrix(
        preds_df['label'], (preds_df['prediction'] >= t).astype(int)).ravel()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision_vals.append(prec)
    recall_vals.append(rec)
    f1_vals.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0)
ax6.plot(thresh_range, precision_vals, label='Precision', linewidth=2)
ax6.plot(thresh_range, recall_vals, label='Recall', linewidth=2)
ax6.plot(thresh_range, f1_vals, label='F1 Score', linewidth=2, linestyle='--')
ax6.axvline(optimal_threshold_j, color='red', linestyle='--', linewidth=2, alpha=0.5)
ax6.set_xlabel('Threshold', fontsize=12, fontweight='bold')
ax6.set_ylabel('Score', fontsize=12, fontweight='bold')
ax6.set_title('Precision/Recall/F1 vs Threshold', fontsize=14, fontweight='bold')
ax6.legend()
ax6.grid(alpha=0.3)
letter(ax6, 'f')

plt.tight_layout()
png = OUT / 'Figure_S9_v2.png'
fig.savefig(png, dpi=DPI, bbox_inches='tight')
fig.savefig(OUT / 'Figure_S9_v2.pdf', bbox_inches='tight')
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

json.dump(dict(n=len(preds_df), n_pos=int(preds_df['label'].sum()),
               tau=float(optimal_threshold_j),
               confusion=cm_optimal.tolist(),
               confidence_counts=dict(zip([r[2] for r in score_ranges], range_counts))),
          open(OUT / 'Figure_S9_v2_values.json', 'w'), indent=1)
print('wrote values json')
