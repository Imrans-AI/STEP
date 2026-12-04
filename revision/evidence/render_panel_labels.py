"""
Render all seven figures to one on-page panel-letter size and report the result.

Each figure's letter size is derived from the target rather than fixed (see
panel_label.py). The derivation needs the saved raster's width, and the saved
width depends a little on the letter size, because bbox_inches='tight' trims to
the drawn content. So each figure is rendered, measured, and rendered again
with the measured width in hand; the loop stops when the computed point size
moves by less than 0.5% between passes, which in practice is the second pass.

Run from the repo root under the dl_env interpreter.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, 'revision/evidence')
import panel_label                                              # noqa: E402

PY = sys.executable
FIG = Path('revision/evidence/figures')
JOBS = [
    ('fig3', 'fig3_rebuild_v3.py', FIG / 'Figure_3_rebuilt_v3.png', 16.5),
    ('fig5', 'fig5_rebuild_v3.py', FIG / 'Figure_5_rebuilt_v3.png', 9.0),
    ('s4', 'fig_s4_v2.py', FIG / 'Figure_S4_v2.png', 14.0),
    ('s7', 'fig_s7_v3.py', FIG / 'Figure_S7_v3.png', 14.0),
    ('s8', 'fig_s8_v2.py', FIG / 'Figure_S8_v2.png', 16.0),
    ('s9', 'fig_s9_v2.py', FIG / 'Figure_S9_v2.png', 18.0),
    ('s11', 'fig_s11_v2.py', FIG / 'Figure_S11_v2.png', 14.0),
]
MAX_PASSES = 3
TOL = 0.005

for key, script, png, figw in JOBS:
    print(f'\n===== {key}  ({script}) =====', flush=True)
    prev_pt = None
    for p in range(1, MAX_PASSES + 1):
        pt = panel_label.fontsize(key, figw)
        r = subprocess.run([PY, f'revision/evidence/{script}'],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            print(r.stderr[-3000:])
            raise SystemExit(f'{script} failed on pass {p}')
        print(f'  pass {p}: fontsize={pt:.2f} pt -> ' + r.stdout.strip().splitlines()[-1])
        _, w_in, _ = panel_label.measure(key, png)
        new_pt = panel_label.fontsize(key, w_in)
        print(f'           saved width {w_in:.4f} in, next fontsize {new_pt:.2f} pt')
        if prev_pt is not None and abs(new_pt - pt) / pt < TOL:
            break
        prev_pt = pt
        if p == 1 and abs(new_pt - pt) / pt < TOL:
            break

print('\n' + '=' * 78)
print(f'target: {panel_label.TARGET_PT:.1f} pt on the printed page, '
      f'position (-0.10, 1.06), bold')
print(f'{"figure":<8}{"saved w (in)":>14}{"print w (in)":>14}'
      f'{"fontsize (pt)":>15}{"on page (pt)":>14}')
rows = panel_label.report()
for k, w, pw, fs, onpage in rows:
    print(f'{k:<8}{w:>14.4f}{pw:>14.4f}{fs:>15.2f}{onpage:>14.2f}')
json.dump([dict(figure=k, saved_width_in=w, print_width_in=pw,
                fontsize_pt=fs, on_page_pt=onpage) for k, w, pw, fs, onpage in rows],
          open(FIG / 'panel_label_sizes.json', 'w'), indent=1)
spread = max(r[4] for r in rows) - min(r[4] for r in rows)
print(f'spread across figures: {spread:.3f} pt')
assert spread < 0.05, 'figures did not converge to a common on-page size'
print('wrote', FIG / 'panel_label_sizes.json')
