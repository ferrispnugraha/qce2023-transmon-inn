"""Train the MLP forward model: geometry -> fQ.

    python code/mlp/train_forward.py --qubit interdig --seed 3112
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import common as C
import MLP

ap = argparse.ArgumentParser()
ap.add_argument('--qubit', default='interdig', choices=list(C.DEVICES))
ap.add_argument('--seed', type=int, default=None,
                help='default: the seed used for that qubit in the paper')
ap.add_argument('--epochs', type=int, default=1000)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--out', default=None)
a = ap.parse_args()

seed = C.MLP_SEED[a.qubit] if a.seed is None else a.seed
train, test = C.mlp_split(a.qubit, seed)
x_tr = torch.tensor(train[C.DEVICES[a.qubit]].values, dtype=torch.float32)
y_tr = torch.tensor(train[['fQ']].values, dtype=torch.float32)
x_te = torch.tensor(test[C.DEVICES[a.qubit]].values, dtype=torch.float32)
y_te = torch.tensor(test[['fQ']].values, dtype=torch.float32)

torch.manual_seed(seed)
model = MLP.MLP(4, 256, 1)
model.train(x_tr, y_tr, a.epochs, a.lr)

with torch.no_grad():
    pred = model(x_te).numpy()
print(f'{a.qubit} seed {seed}: test MAPE {C.mape(pred, y_te.numpy()):.3f}%  '
      f'RMSE {C.rmse(pred, y_te.numpy()):.4f} GHz')

out = Path(a.out) if a.out else C.MODELS / 'mlp' / f'MLP_forward_{a.qubit}.pt'
out.parent.mkdir(parents=True, exist_ok=True)
model.save(out)
print('saved', out)
