"""
Figure 3 panel i: melanoma UMAP recomputed on the corrected (v2) checkpoint.

The submitted panel came from UMAP_QUICK.py, which hooked the penultimate
layer of the submitted checkpoint and reduced with

    umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)

Those three parameters are carried over unchanged; only the model changes.
Methods 2.10 now states them, after R2-C9 pointed out that only n_neighbors is
a library default.

Which checkpoint. **corrected_seed42, a single model, not the ensemble.** The
ensemble is an average of probabilities, which live on a common [0,1] scale and
can be averaged; penultimate-layer embeddings cannot. Three independently
initialised networks occupy three unrelated 38,400-dimensional spaces, with no
correspondence between their axes, so averaging their activations is
meaningless and a UMAP of the average would be an artefact. Seed 42 is the
pre-specified median of the 42/43/44 set, the single model used for the DeLong
and cluster-bootstrap comparisons under R1-5, and the STEP_seed42 column of the
per-sample predictions, so the panel is consistent with the rest of the
revision.

Writes revision/evidence/figures/umap_melanoma_v2.npz. Read-only elsewhere.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, silhouette_score
from torch.utils.data import DataLoader

BASE = Path('/home/muhammad-imran/PhD_data/TCR_Module_1')
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'models'))
from models.step_model import STEPModel                       # noqa: E402
from models.dataset_physchem_only import PhysChemOnlyDataset  # noqa: E402
from prior_variants import get_prior                          # noqa: E402

OUT = BASE / 'revision/evidence/figures'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
HOOK = 'danet_head.conv_out.0'
TSV = BASE / 'data/cancer_specific/melanoma_test.tsv'

device = 'cuda' if torch.cuda.is_available() else 'cpu'
_, use_mask = get_prior('corrected', SEED)
model = STEPModel(use_structure_priors=True, use_length_mask=use_mask,
                  priors_file='structure_priors_v2.npz').to(device)
sd = torch.load(BASE / f'models/checkpoints_v2/corrected_seed{SEED}/best_model.pt',
                map_location=device, weights_only=False)['model_state_dict']
model.load_state_dict(sd, strict=True)
model.eval()
print(f'[model] corrected_seed{SEED} on {device}, length mask {use_mask}', flush=True)

emb_list = []


def hook_fn(module, inp, out):
    emb_list.append(out.detach().cpu().numpy())


hooked = False
for n, m in model.named_modules():
    if n == HOOK:
        m.register_forward_hook(hook_fn)
        hooked = True
        print(f'[hook] {n}', flush=True)
        break
assert hooked, f'{HOOK} not found'

ds = PhysChemOnlyDataset(str(TSV))
loader = DataLoader(ds, batch_size=128, shuffle=False)
labels, probs = [], []
with torch.no_grad():
    for pm, gf, lb in loader:
        out = model(pm.to(device), gf.to(device))
        probs.extend(np.atleast_1d(out.squeeze().cpu().numpy()))
        labels.extend(lb.numpy())
emb = np.concatenate(emb_list, axis=0).reshape(len(labels), -1)
labels, probs = np.array(labels), np.array(probs)
print(f'[embed] {emb.shape}, {len(labels)} samples, ROC-AUC '
      f'{roc_auc_score(labels, probs):.4f}', flush=True)

import umap.umap_ as umap                                      # noqa: E402
reducer = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=42)
xy = reducer.fit_transform(emb)
sil = float(silhouette_score(xy, labels))
print(f'[umap] {xy.shape}, silhouette {sil:.3f}', flush=True)

df = pd.read_csv(TSV, sep='\t')
np.savez(OUT / 'umap_melanoma_v2.npz', umap=xy, labels=labels, probs=probs,
         epitopes=df['antigen.epitope'].values)

old = np.load(BASE / 'results/umap/melanoma.npz', allow_pickle=True)
old_sil = float(silhouette_score(old['umap'], old['labels']))
rep = dict(checkpoint=f'models/checkpoints_v2/corrected_seed{SEED}/best_model.pt',
           umap_params=dict(n_neighbors=15, min_dist=0.3, random_state=42),
           hook=HOOK, n=int(len(labels)),
           roc_auc_new=float(roc_auc_score(labels, probs)),
           roc_auc_old=float(roc_auc_score(old['labels'], old['probs'])),
           silhouette_new=sil, silhouette_old=old_sil,
           labels_identical=bool(np.array_equal(labels, old['labels'])))
json.dump(rep, open(OUT / 'umap_melanoma_v2.json', 'w'), indent=1)
print(json.dumps(rep, indent=1))
