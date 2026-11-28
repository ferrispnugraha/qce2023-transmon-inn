"""Train the MLP inverse model (fQ -> geometry) and verify it with the forward MLP.

Trains fQ -> geometry, predicts geometries for the test fQ values, pushes those
geometries back through the forward MLP and writes the same CSV the original
scripts produced (geometry, true fQ, re-predicted fQ).

    python code/mlp/inverse.py --qubit interdig --seed 3112
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import common as C
import MLP

ap = argparse.ArgumentParser()
ap.add_argument('--qubit', default='interdig', choices=list(C.DEVICES))
ap.add_argument('--seed', type=int, default=None)
ap.add_argument('--epochs', type=int, default=1000)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--forward', default=None, help='forward model to verify with')
ap.add_argument('--out', default=None)
a = ap.parse_args()

seed = C.MLP_SEED[a.qubit] if a.seed is None else a.seed
train, test = C.mlp_split(a.qubit, seed)
params = C.DEVICES[a.qubit]

x_tr = torch.tensor(train[['fQ']].values, dtype=torch.float32)      # input: fQ
y_tr = torch.tensor(train[params].values, dtype=torch.float32)      # output: geometry
x_te = test[['fQ']].values
y_te = test[params].values
fQ_true = test[['fQ']].values

torch.manual_seed(seed)
model = MLP.MLP(1, 256, 4)
model.train(x_tr, y_tr, a.epochs, a.lr)

with torch.no_grad():
    geometry = model(torch.tensor(x_te, dtype=torch.float32)).numpy()
geom_mape = np.mean([C.mape(geometry[:, i], y_te[:, i]) for i in range(4)])
print(f'{a.qubit} seed {seed}: recovered geometry MAPE {geom_mape:.2f}%')

fwd_path = Path(a.forward) if a.forward else C.MODELS / 'mlp' / f'MLP_forward_{a.qubit}.pt'
fwd = MLP.MLP(4, 256, 1)
fwd.load(fwd_path)
if C.BN_EVAL:
    torch.nn.Module.train(fwd, False)
with torch.no_grad():
    fq_pred = fwd(torch.tensor(geometry, dtype=torch.float32)).numpy()
print(f'  after forward verification: MAPE {C.mape(fq_pred, fQ_true):.3f}%  '
      f'RMSE {C.rmse(fq_pred, fQ_true):.4f} GHz')

out = Path(a.out) if a.out else C.MODELS / 'mlp' / f'MLP_inverse_{a.qubit}.pt'
out.parent.mkdir(parents=True, exist_ok=True)
model.save(out)

csv_path = out.parent / f'MLP_inverse_forward_{a.qubit}.csv'
csv_path.parent.mkdir(parents=True, exist_ok=True)
with open(csv_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(params + ['fQ', 'fQ_pred'])
    for i in range(len(geometry)):
        w.writerow(list(geometry[i]) + [fQ_true[i, 0], fq_pred[i, 0]])
print('saved', out)
print('wrote', csv_path)
