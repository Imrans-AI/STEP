"""
Figure 6 panels c and d: the MEL5 peptide scan recomputed on the v2 checkpoints.

SCAN_MEL5.py scored a pool of IEDB 9-mers plus four named peptides against the
MART-1 TCR CDR3beta on the submitted checkpoint. Panels c and d of Figure 6 are
both built from that score table, so both move with the model.

Carried over unchanged: the pool, the CDR3beta, the four named peptides, the
batch size and the de-duplication on epitope.

Changed: the model. Scores are the mean over the three corrected v2 seeds,
42/43/44, which is the convention Figure 5's CAM rebuild used -- scores are
probabilities on a common scale, so averaging them is meaningful, unlike the
embeddings behind panel i of Figure 3.

Not carried over: `sys.path.insert(0,'data'); from compute_physchem import
compute_physchem_map`, which executes that file's body and writes under the
working directory. The five property tables are parsed with ast instead, and
the map is built by broadcasting rather than a Python triple loop, which is
what makes 9,130 peptides x 3 seeds tractable.

Read-only on data/ and models/. Writes under revision/evidence/.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'models'))
from models.step_model import STEPModel                        # noqa: E402
from models.dataset_physchem_only import compute_global_features  # noqa: E402
from prior_variants import get_prior                           # noqa: E402

OUT = BASE / 'revision/evidence/figures'
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
CDR3 = 'ASSHAGLGVEQY'
EXTRAS = ['EAAGIGILTV', 'AAGIGILTV', 'LLLGIGILVL', 'NLSALGIFST']
NAMES = ['HYDROPHOBICITY', 'CHARGE', 'FLEXIBILITY', 'REFRACTIVITY', 'AREA_LOSS']

_t = ast.parse(open(BASE / 'data/compute_physchem.py').read())
TAB = {n.targets[0].id: ast.literal_eval(n.value) for n in _t.body
       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
       and n.targets[0].id in NAMES}
PROPS = [TAB[n] for n in NAMES]

pool = pd.read_csv(BASE / 'data/mel5_scan_pool.csv')['epitope'].tolist()
for e in EXTRAS:
    if e not in pool:
        pool.append(e)
print(f'[pool] {len(pool)} peptides, {len(set(pool))} distinct', flush=True)


def maps_for(peptides):
    """(n, 5, 20, 15) physicochemical maps, |prop(a) - prop(b)| per cell."""
    out = np.zeros((len(peptides), 5, 20, 15), dtype=np.float32)
    cvals = np.array([[tbl.get(a, np.nan) for a in CDR3[:20]] for tbl in PROPS])
    for n, pep in enumerate(peptides):
        evals = np.array([[tbl.get(b, np.nan) for b in pep[:15]] for tbl in PROPS])
        for k in range(5):
            block = np.abs(cvals[k][:, None] - evals[k][None, :])
            block = np.nan_to_num(block, nan=0.0)
            out[n, k, :block.shape[0], :block.shape[1]] = block
    return out


MAPS = maps_for(pool)
GF = np.stack([compute_global_features(CDR3, p) for p in pool]).astype(np.float32)
print(f'[maps] {MAPS.shape}', flush=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
per_seed = {}
for s in SEEDS:
    _, use_mask = get_prior('corrected', s)
    m = STEPModel(use_structure_priors=True, use_length_mask=use_mask,
                  priors_file='structure_priors_v2.npz').to(device)
    sd = torch.load(BASE / f'models/checkpoints_v2/corrected_seed{s}/best_model.pt',
                    map_location=device, weights_only=False)['model_state_dict']
    m.load_state_dict(sd, strict=True)
    m.eval()
    sc = []
    with torch.no_grad():
        for i in range(0, len(pool), 256):
            pm = torch.from_numpy(MAPS[i:i + 256]).to(device)
            gf = torch.from_numpy(GF[i:i + 256]).to(device)
            sc.extend(np.atleast_1d(m(pm, gf).cpu().numpy().flatten()))
    per_seed[s] = np.array(sc, dtype=np.float64)
    print(f'  seed {s}: mean {per_seed[s].mean():.4f} '
          f'range {per_seed[s].min():.4f}-{per_seed[s].max():.4f}', flush=True)

df = pd.DataFrame({'epitope': pool})
for s in SEEDS:
    df[f'score_seed{s}'] = per_seed[s]
df['score'] = df[[f'score_seed{s}' for s in SEEDS]].mean(axis=1)
df = df.drop_duplicates('epitope').reset_index(drop=True)
df.to_csv(OUT / 'mel5_scan_scores_v2.csv', index=False)
print(f'[scan] wrote {len(df)} distinct peptides', flush=True)

old = pd.read_csv(BASE / 'results/mel5_scan_scores.csv')
rep = {'n_new': int(len(df)), 'n_old': int(len(old)), 'seeds': SEEDS, 'named': {}}
print(f'\n{"peptide":<14}{"old":>9}{"old pct":>10}{"new":>9}{"new pct":>10}')
for p in EXTRAS:
    o = old[old.epitope == p]
    n = df[df.epitope == p]
    ov = float(o.score.values[0]) if len(o) else float('nan')
    nv = float(n.score.values[0])
    opct = float((old.score >= ov).mean() * 100) if len(o) else float('nan')
    npct = float((df.score >= nv).mean() * 100)
    rep['named'][p] = dict(old=ov, old_pct=opct, new=nv, new_pct=npct)
    print(f'{p:<14}{ov:>9.4f}{opct:>9.1f}%{nv:>9.4f}{npct:>9.1f}%')
rep['nine_mers_new'] = int((df.epitope.str.len() == 9).sum())
rep['nine_mers_old'] = int((old.epitope.str.len() == 9).sum())
rep['score_range_new'] = [float(df.score.min()), float(df.score.max())]
rep['score_range_old'] = [float(old.score.min()), float(old.score.max())]
json.dump(rep, open(OUT / 'mel5_scan_v2.json', 'w'), indent=1)
print(f'\n9-mers: {rep["nine_mers_old"]} -> {rep["nine_mers_new"]}')
print(f'score range: {rep["score_range_old"]} -> {rep["score_range_new"]}')
