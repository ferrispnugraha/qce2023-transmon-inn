"""MAPE bar charts for forward and inverse modelling, all three transmon types.

    python code/figures/bars.py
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


qubits = list(C.DEVICES)
xpos = np.arange(len(qubits))
width = 0.36

# ---------------------------------------------------------------- forward
fwd = []
for q in qubits:
    p_mlp, t_mlp = C.mlp_forward_predictions(q)
    p_inn, t_inn = C.inn_forward_predictions(q)
    fwd.append((C.mape(p_mlp, t_mlp), C.mape(p_inn, t_inn)))
fwd = np.array(fwd)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(xpos - width / 2, fwd[:, 0], width, label='MLP')
ax.bar(xpos + width / 2, fwd[:, 1], width, label='INN')
for i, (a, b) in enumerate(fwd):
    ax.text(i - width / 2, a, f'{a:.2f}', ha='center', va='bottom', fontsize=8)
    ax.text(i + width / 2, b, f'{b:.2f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(xpos); ax.set_xticklabels(qubits)
ax.set_ylabel('MAPE (%)')
ax.set_title('Forward modelling')
ax.legend()
ax.grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig(C.FIGURES / 'bars_forward.png', dpi=200); plt.close(fig)

# ---------------------------------------------------------------- inverse
inv = []
for q in qubits:
    row = []
    for model in ['MLP', 'INN']:
        df = pd.read_csv(C.RESULTS / 'verify' / f'{model}_inverse_forward_{q}_LOM_final.csv')
        row += [C.mape(df['fQ_pred'].values, df['fQ'].values),
                C.mape(df['fQ_LOM'].values, df['fQ'].values)]
    inv.append(row)
inv = np.array(inv)                     # MLP-same, MLP-ANSYS, INN-same, INN-ANSYS

fig, ax = plt.subplots(figsize=(7.5, 3.8))
w = 0.2
labels = ['MLP, own', 'MLP, ANSYS', 'INN, own', 'INN, ANSYS']
for k in range(4):
    ax.bar(xpos + (k - 1.5) * w, inv[:, k], w, label=labels[k])
ax.set_yscale('log')
ax.set_xticks(xpos); ax.set_xticklabels(qubits)
ax.set_ylabel('MAPE (%)')
ax.set_title('Inverse modelling, verified by the same forward model and by ANSYS')
ax.legend(fontsize=8, ncol=2)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout(); fig.savefig(C.FIGURES / 'bars_inverse.png', dpi=200); plt.close(fig)

print(pd.DataFrame(fwd, index=qubits, columns=['MLP', 'INN']).round(3).to_string())
print()
print(pd.DataFrame(inv, index=qubits, columns=labels).round(3).to_string())
