"""
Supplementary Figure S11, calibration, rebuilt from the cached predictions.

Derived from CALIBRATION_STEP.py, which produced the submitted raster. The PNG
it wrote was deleted at some point; the identification rests on the surviving
results/calibration_reliability.pdf, whose MediaBox is 1008 x 331.2 pt =
14 x 4.6 in = 4200 x 1380 px at 300 dpi, exactly the size of word/media/
image12.png, plus the three panel titles.

The source script runs the model: it mmaps the 1.5 GB physchem cache, re-execs
data/compute_physchem.py to assert the cache matches bit-for-bit, then does
2,000 forward passes to build the seen-pair panel. None of that is repeated
here. The 10 June run left its outputs on disk and they are read back instead:

  results/STEP_predictions_seenpair.csv   2,000 rows, label + prob
  results/STEP_predictions_balanced.csv   3,314 rows, label + prediction
  results/calibration_metrics.csv         the ECE/MCE/Brier it recorded

Everything downstream -- the 12-bin reliability curves, the isotonic and Platt
refits on a stratified half of the balanced test, the ECE in each legend -- is
cheap sklearn arithmetic and is recomputed here from those predictions with the
same seed (42), then checked against calibration_metrics.csv. A mismatch on any
of the five regimes stops the script.

Changes: panel letters a-c at (-0.10, 1.06), 14 pt bold; 900 dpi; RGB.
"""
import sys as _sys
_sys.path.insert(0, 'revision/evidence')
from panel_label import fontsize as _panel_fontsize, measure as _panel_measure
PANEL_PT = _panel_fontsize('s11', 14.0)
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss

OUT = Path('revision/evidence/figures')
OUT.mkdir(parents=True, exist_ok=True)
DPI = 900
N_BINS = 12
np.random.seed(42)


def calib(y, p, n_bins=N_BINS):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    edges = np.linspace(0, 1, n_bins + 1)
    centers, accs, confs, counts = [], [], [], []
    ece = mce = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        acc, conf, w = y[m].mean(), p[m].mean(), m.mean()
        centers.append((lo + hi) / 2)
        accs.append(acc)
        confs.append(conf)
        counts.append(int(m.sum()))
        ece += w * abs(acc - conf)
        mce = max(mce, abs(acc - conf))
    return dict(ece=ece, mce=mce, brier=brier_score_loss(y, p),
                centers=centers, accs=accs, confs=confs, counts=counts)


# ---------------------------------------------------------------- cached predictions
s = pd.read_csv('results/STEP_predictions_seenpair.csv')
y_s, p_s = s['label'].values, s['prob'].values
b = pd.read_csv('results/STEP_predictions_balanced.csv')
pcol = 'prediction' if 'prediction' in b.columns else 'prob'
y_b, p_b = b['label'].values, b[pcol].values

auc_s, c_s = roc_auc_score(y_s, p_s), calib(y_s, p_s)
auc_b, c_b = roc_auc_score(y_b, p_b), calib(y_b, p_b)

idx = np.arange(len(y_b))
ca, ev = train_test_split(idx, test_size=0.5, stratify=y_b, random_state=42)
iso = IsotonicRegression(out_of_bounds='clip').fit(p_b[ca], y_b[ca])
platt = LogisticRegression().fit(p_b[ca].reshape(-1, 1), y_b[ca])
c_raw_ev = calib(y_b[ev], p_b[ev])
c_iso = calib(y_b[ev], iso.transform(p_b[ev]))
c_platt = calib(y_b[ev], platt.predict_proba(p_b[ev].reshape(-1, 1))[:, 1])

# ---------------------------------------------------------------- check against the cache
cached = pd.read_csv('results/calibration_metrics.csv').set_index('regime')
here = {'seen-pair': (len(y_s), auc_s, c_s),
        'balanced': (len(y_b), auc_b, c_b),
        'balanced-eval-raw': (len(ev), auc_b, c_raw_ev),
        'balanced-eval-isotonic': (len(ev), auc_b, c_iso),
        'balanced-eval-platt': (len(ev), auc_b, c_platt)}
print(f'{"regime":<24}{"n":>6}{"roc":>9}{"ECE":>9}{"MCE":>9}{"Brier":>9}   vs cached')
bad = []
for k, (n, auc, c) in here.items():
    row = cached.loc[k]
    d = {'n': n - int(row['n']), 'roc_auc': auc - row['roc_auc'],
         'ECE': c['ece'] - row['ECE'], 'MCE': c['mce'] - row['MCE'],
         'Brier': c['brier'] - row['Brier']}
    ok = d['n'] == 0 and all(abs(v) < 5e-4 for kk, v in d.items() if kk != 'n')
    print(f'{k:<24}{n:>6}{auc:>9.4f}{c["ece"]:>9.4f}{c["mce"]:>9.4f}{c["brier"]:>9.4f}   '
          f'{"OK" if ok else "MISMATCH " + str({kk: round(v, 5) for kk, v in d.items()})}')
    if not ok:
        bad.append(k)
assert not bad, f'recomputed metrics disagree with the cached run: {bad}'

# the two ROC values the panel titles print
assert abs(auc_s - 0.991) < 5e-4, auc_s
assert abs(auc_b - 0.7549) < 5e-4, auc_b
print(f'panel titles verified: seen-pair ROC={auc_s:.3f}, balanced ROC={auc_b:.3f}')

# ---------------------------------------------------------------- figure
plt.rcParams.update({'savefig.dpi': DPI, 'figure.facecolor': 'white'})
# Layout. The submitted 14 x 4.6 in put the panel letters on top of the "1.0"
# y-tick in all three panels, and adding top margin cannot fix it: the letter
# sits at 1.06 of the *axes*, so its clearance is 0.06 x axes height, and
# subplots_adjust(top=...) makes a square equal-aspect axes smaller, not
# bigger -- measured, the overlap goes from 10.8 px to 12.8 px. Extra figure
# height alone caps out too, because three square panels across 14 in are
# width-bound at ~390 px. What works is headroom inside the axes, so the 1.0
# tick is no longer against the top edge, plus the height to use it: the axes
# grows from 379 to 415 px and the letters clear by 22 px. The letters do not
# move -- (-0.10, 1.06) is unchanged, as in every other figure.
YTOP = 1.08
fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
panels = [('Seen-pair', c_s, auc_s, [('STEP', c_s, '#1F4E79')], 'a'),
          ('Balanced (unseen epitope)', c_b, auc_b, [('STEP', c_b, '#1F4E79')], 'b'),
          ('Balanced — recalibrated (held-out eval)', c_iso, auc_b,
           [('raw', c_raw_ev, '#9AA0A6'), ('isotonic', c_iso, '#1F8A4C'),
            ('Platt', c_platt, '#C0392B')], 'c')]
for ax, (title, cmain, auc, curves, ch) in zip(axes, panels):
    ax.plot([0, 1], [0, 1], '--', c='grey', lw=1)
    for lbl, c, col in curves:
        ax.plot(c['confs'], c['accs'], 'o-', c=col, lw=1.7,
                label=f'{lbl} (ECE {c["ece"]:.3f})')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, YTOP)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_aspect('equal')
    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Observed frequency')
    ax.set_title(f'{title}\nROC={auc:.3f}')
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    ax.text(-0.10, 1.06, ch, transform=ax.transAxes, fontsize=PANEL_PT,
            fontweight='bold', va='top', ha='left')
plt.tight_layout()

# Assert the letters are clear of every tick, axis label and title.
fig.canvas.draw()
_r = fig.canvas.get_renderer()
_worst, _margin = 0.0, 1e9
for _ax, (_t, _c, _a, _cv, _ch) in zip(axes, panels):
    _lab = [t for t in _ax.texts if t.get_text() == _ch][0]
    _B = _lab.get_window_extent(renderer=_r)
    for _o in (list(_ax.get_yticklabels()) + list(_ax.get_xticklabels())
               + [_ax.title, _ax.yaxis.label, _ax.xaxis.label]):
        if not _o.get_text():
            continue
        _b = _o.get_window_extent(renderer=_r)
        _dx = min(_B.x1, _b.x1) - max(_B.x0, _b.x0)
        _dy = min(_B.y1, _b.y1) - max(_B.y0, _b.y0)
        if _dx > 0 and _dy > 0:
            _worst = max(_worst, min(_dx, _dy))
            print(f'  OVERLAP {_ch} vs {_o.get_text()!r}: {_dx:.1f} x {_dy:.1f} px')
        else:
            _margin = min(_margin, max(-_dx, -_dy))
assert _worst == 0, 'panel letter overlaps a tick, axis label or title'
print(f'panel letters clear by at least {_margin:.1f} px; '
      f'axes {axes[0].get_window_extent(renderer=_r).height:.0f} px tall')

png = OUT / 'Figure_S11_v2.png'
fig.savefig(png, dpi=DPI)
fig.savefig(OUT / 'Figure_S11_v2.pdf')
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

json.dump({k: dict(n=n, roc=float(auc), ece=float(c['ece']), mce=float(c['mce']),
                   brier=float(c['brier'])) for k, (n, auc, c) in here.items()},
          open(OUT / 'Figure_S11_v2_values.json', 'w'), indent=1)
print('wrote values json')
