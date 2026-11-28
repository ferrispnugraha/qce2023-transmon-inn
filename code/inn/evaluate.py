"""Forward and inverse evaluation of an INN checkpoint.

    python code/inn/evaluate.py --qubit interdig
    python code/inn/evaluate.py --qubit interdig --checkpoint runs/inn_interdig.pt

Forward: geometry -> fQ, compared with the measured fQ.
Inverse: for each fQ, draw latent vectors, run the network backwards, turn the
samples into one geometry (histogram mode and posterior mean), then push that
geometry forward again and compare. Both estimators are reported because the
histogram mode is sensitive to the number of samples.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import common as C
import INN

ap = argparse.ArgumentParser()
ap.add_argument('--qubit', default='interdig', choices=list(C.DEVICES))
ap.add_argument('--seed', type=int, default=3112)
ap.add_argument('--checkpoint', default=None)
ap.add_argument('--trials', type=int, default=10000)
ap.add_argument('--outliers', action='store_true',
                help='drop outliers before the histogram (original behaviour)')
a = ap.parse_args()

x, y, _ = C.load(qubit := a.qubit)
xs, ys, (xm, xstd, ym, ystd) = C.standardise(x, y)
train_idx, test_idx = C.inn_split(len(x), a.seed)

net = INN.INN(4, 6, 1).model_list[0]
ckpt = Path(a.checkpoint) if a.checkpoint else C.MODELS / 'inn' / f'model_{qubit}.pt'
net.load_state_dict(torch.load(ckpt, map_location='cpu'))
net.eval()

# ------------------------------------------------------------------ forward
with torch.no_grad():
    out = net(torch.tensor(xs[test_idx], dtype=torch.float32))[0][:, 3:].numpy()
fq_pred = out * ystd + ym
fq_true = ys[test_idx] * ystd + ym
print(f'forward   MAPE {C.mape(fq_pred, fq_true):.3f}%   RMSE {C.rmse(fq_pred, fq_true):.4f} GHz')


def estimate(samples, mode='mean'):
    """One geometry from a cloud of posterior samples, per parameter."""
    if mode == 'mean':
        return samples.mean(axis=0)
    vals = []
    for d in range(samples.shape[1]):
        v = samples[:, d]
        keep = v
        if a.outliers:
            med = np.median(v)
            mad = np.median(np.abs(v - med))
            if mad > 0:
                keep = v[0.6745 * np.abs(v - med) / mad < 7]
            if keep.size == 0:
                keep = v
        counts, edges = np.histogram(keep, bins=100)
        k = int(np.argmax(counts))
        vals.append(0.5 * (edges[k] + edges[k + 1]))
    return np.array(vals)


results = {}
for mode in ('mode', 'mean'):
    geometry = []
    for i in test_idx:
        y_sample = torch.tensor(ys[i].reshape(1, 1), dtype=torch.float32)
        z = torch.randn(a.trials, 3)
        inp = torch.cat((z, torch.zeros(a.trials, 0), y_sample.repeat(a.trials, 1)), 1)
        with torch.no_grad():
            post = net(inp, rev=True)[0][:, :4].numpy()
        post = post * xstd + xm
        geometry.append(estimate(post, mode))
    geometry = np.array(geometry)

    with torch.no_grad():
        g_out = net(torch.tensor((geometry - xm) / xstd, dtype=torch.float32))[0][:, 3:].numpy()
    fq_re = g_out * ystd + ym
    results[mode] = C.mape(fq_re, ys[test_idx] * ystd + ym)
    per_param = [C.mape(geometry[:, d], x[test_idx][:, d]) for d in range(4)]
    print(f'inverse   {mode:4s} -> forward MAPE {results[mode]:.3f}%   '
          f'geometry MAPE {np.mean(per_param):.1f}%  '
          f'{dict(zip(C.DEVICES[qubit], np.round(per_param, 1)))}')

print()
print('the histogram mode is what the original scripts reported; the posterior mean')
print('is less sensitive to --trials. Increase --trials before trusting the mode.')
