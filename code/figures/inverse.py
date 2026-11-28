"""Inverse modelling: recovered fQ verified with the forward model and with ANSYS.

Reads the archived verification CSVs in results/verify/. Each row is one test
point: the true fQ, the fQ predicted by the model after recovering the geometry,
and the fQ from the ANSYS LOM re-simulation of that recovered geometry.

    python code/figures/inverse.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

rows = []
for qubit in C.DEVICES:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, model in zip(axes, ['MLP', 'INN']):
        f = C.RESULTS / 'verify' / f'{model}_inverse_forward_{qubit}_LOM_final.csv'
        df = pd.read_csv(f)
        true = df['fQ'].values
        same = df['fQ_pred'].values
        ansys = df['fQ_LOM'].values

        m_same, m_ansys = C.mape(same, true), C.mape(ansys, true)
        ax.plot(true, same, 'x', ms=4, label='own forward model')
        ax.plot(true, ansys, 'o', ms=3, label='ANSYS')
        lo, hi = float(true.min()), float(true.max())
        ax.plot([lo, hi], [lo, hi], 'r--', lw=1)
        ax.set_xlabel('Expected $f_Q$ (GHz)')
        ax.set_ylabel('Predicted $f_Q$ (GHz)')
        ax.set_title(f'{model}: inverse then forward ({qubit})')
        ax.legend([f'same model: {m_same:.3f}%\nANSYS: {m_ansys:.3f}%'], handlelength=1)
        ax.grid(alpha=0.3)
        rows.append(dict(qubit=qubit, model=model,
                         mape_same_model=m_same, mape_ansys=m_ansys))

    fig.tight_layout()
    out = C.FIGURES / f'inverse_{qubit}.png'
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

df = pd.DataFrame(rows)
df.to_csv(C.RESULTS / 'inverse_metrics.csv', index=False)
print(df.to_string(index=False))
print()
print('mean over the three transmon types:')
print(df.groupby('model')[['mape_same_model', 'mape_ansys']].mean().round(4).to_string())
