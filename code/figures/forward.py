"""Forward modelling: predicted vs expected fQ for MLP and INN.

Reads the shipped checkpoints and data, writes one figure per transmon type and
prints MAPE / RMSE. No training involved.

    python code/figures/forward.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import argparse

import common as C

_ap = argparse.ArgumentParser()
_ap.add_argument('--bn-eval', action='store_true',
                 help='run the MLP BatchNorm in eval mode (paper used training mode)')
C.BN_EVAL = _ap.parse_args().bn_eval


rows = []
for qubit in C.DEVICES:
    pred_mlp, true_mlp = C.mlp_forward_predictions(qubit)
    pred_inn, true_inn = C.inn_forward_predictions(qubit)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (name, pred, true) in zip(
            axes, [('MLP', pred_mlp, true_mlp), ('INN', pred_inn, true_inn)]):
        m, r = C.mape(pred, true), C.rmse(pred, true)
        ax.plot(true, pred, 'x', ms=4)
        lo, hi = float(true.min()), float(true.max())
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1)
        ax.set_xlabel(r'Expected $f_Q$ (GHz)')
        ax.set_ylabel(r'Predicted $f_Q$ (GHz)')
        ax.set_title(f'{name}  ({qubit})')
        ax.legend([f'MAPE = {m:.3f}%\nRMSE = {r:.3f}'], handlelength=0)
        ax.grid(alpha=0.3)
        rows.append(dict(qubit=qubit, model=name, mape=m, rmse=r))

    fig.tight_layout()
    out = C.FIGURES / f'forward_{qubit}.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv(C.RESULTS / 'forward_metrics.csv', index=False)
print(df.to_string(index=False))
print()
print('per model, mean over the three transmon types:')
print(df.groupby('model')[['mape', 'rmse']].mean().round(4).to_string())
