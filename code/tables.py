"""Re-print the paper's two result tables from the shipped models and logs.

    python code/tables.py
    python code/tables.py --latex      # same tables, LaTeX tabular

Table 1 is forward modelling (time and MAPE), Table 2 is inverse modelling
(inverse time, and MAPE after forward verification by the same method and by
ANSYS). Times come from results/timing/, MAPEs are recomputed from the models
and the verification CSVs, so nothing here is copied by hand.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import common as C


def read_time(name):
    """Average time from a results/timing/*.txt log, in seconds."""
    line = (C.RESULTS / 'timing' / name).read_text().splitlines()[0]
    m = re.search(r'Average time:\s*([0-9.]+)\s*(us|ms|s)?', line)
    value, unit = float(m.group(1)), m.group(2) or 's'
    return value * {'us': 1e-6, 'ms': 1e-3, 's': 1.0}[unit]


def fmt_time(t):
    return f'{t * 1e3:.2f} ms' if t < 1 else f'{t:.1f} s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--latex', action='store_true')
    a = ap.parse_args()

    # ------------------------------------------------------------ table 1
    t_mlp = read_time('MLP_forward_interdig.txt')
    t_inn = read_time('INN_forward_interdig.txt')
    t_ansys = read_time('ANSYS_forward_interdig.txt')

    fwd = []
    for q in C.DEVICES:
        p_mlp, y_mlp = C.mlp_forward_predictions(q)
        p_inn, y_inn = C.inn_forward_predictions(q)
        fwd.append(dict(qubit=q, mlp=C.mape(p_mlp, y_mlp), inn=C.mape(p_inn, y_inn)))
    fwd = pd.DataFrame(fwd)

    per_qubit = ', '.join(f'{r.qubit}: {r.inn:.2f}%' for r in fwd.itertuples())

    print('Table 1 - forward modelling')
    print(f'{"method":8s} {"time":>10s} {"MAPE (interdig)":>16s}')
    print('-' * 36)
    print(f'{"MLP":8s} {fmt_time(t_mlp):>10s} {fwd.mlp.iloc[0]:>15.2f}%')
    print(f'{"INN":8s} {fmt_time(t_inn):>10s} {fwd.inn.iloc[0]:>15.2f}%')
    print(f'{"ANSYS":8s} {fmt_time(t_ansys):>10s} {"0":>16s}')
    print()
    print(f'INN forward MAPE per transmon type: {per_qubit}')
    print(f'mean over the three types: MLP {fwd.mlp.mean():.3f}%, INN {fwd.inn.mean():.3f}%')
    print()

    # ------------------------------------------------------------ table 2
    t_mlp_inv = read_time('MLP_inverse_interdig.txt')
    t_inn_inv = read_time('INN_inverse_interdig.txt')

    inv = []
    for q in C.DEVICES:
        row = dict(qubit=q)
        for model in ['MLP', 'INN']:
            df = pd.read_csv(C.RESULTS / 'verify' / f'{model}_inverse_forward_{q}_LOM_final.csv')
            row[f'{model}_same'] = C.mape(df['fQ_pred'].values, df['fQ'].values)
            row[f'{model}_ansys'] = C.mape(df['fQ_LOM'].values, df['fQ'].values)
        inv.append(row)
    inv = pd.DataFrame(inv)

    print('Table 2 - inverse modelling')
    print(f'{"method":8s} {"inv. time":>10s} {"MAPE same":>11s} {"MAPE ANSYS":>11s}')
    print('-' * 44)
    print(f'{"MLP":8s} {fmt_time(t_mlp_inv):>10s} {inv.MLP_same.iloc[0]:>10.2f}% '
          f'{inv.MLP_ansys.iloc[0]:>10.2f}%')
    print(f'{"INN":8s} {fmt_time(t_inn_inv):>10s} {inv.INN_same.iloc[0]:>10.2f}% '
          f'{inv.INN_ansys.iloc[0]:>10.2f}%')
    print()
    print('INN inverse MAPE per transmon type '
          '(same forward model / ANSYS):')
    for r in inv.itertuples():
        print(f'  {r.qubit:9s} {r.INN_same:6.2f}% / {r.INN_ansys:6.2f}%')
    print(f'mean over the three types: same {inv.INN_same.mean():.2f}%, '
          f'ANSYS {inv.INN_ansys.mean():.2f}%')

    if a.latex:
        print()
        print('--- LaTeX ---')
        print(r'\begin{tabular}{|l||c|c|}\hline')
        print(r'\multirow{2}{*}{Method} & \multicolumn{2}{c|}{Forward} \\ \cline{2-3}')
        print(r' & Time & MAPE \\ \hline')
        print(f'MLP & {fmt_time(t_mlp)} & {fwd.mlp.iloc[0]:.2f}\\% \\\\')
        print(f'INN & {fmt_time(t_inn)} & {fwd.inn.iloc[0]:.2f}\\% \\\\')
        print(f'ANSYS & {fmt_time(t_ansys)} & 0 \\\\ \\hline')
        print(r'\end{tabular}')


if __name__ == '__main__':
    main()
