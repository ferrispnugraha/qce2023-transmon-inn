"""Shared paths, data loading and model loading.

Kept deliberately small: everything here is used by the training, evaluation,
figure and table scripts, so that the numbers in the paper have one definition.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'data'
MODELS = REPO / 'models'
RESULTS = REPO / 'results'
FIGURES = REPO / 'figures'
FREIA = REPO / 'vendor' / 'FrEIA-0.2'

# the FrEIA shipped with the repo; do not rely on an installed one
sys.path.insert(0, str(FREIA))
sys.path.insert(0, str(REPO / 'code' / 'inn'))
sys.path.insert(0, str(REPO / 'code' / 'mlp'))

DEVICES = {
    'interdig': ["pad_width_um", "finger_width_um", "finger_height_um", "comb_width_um"],
    'transmon': ["pad_width_um", "pocket_height_um", "c_pad_width_um", "c_pad_gap_um"],
    'starmon':  ["radius", "center_radius", "gap_couplers", "trap_offset"],
}

# seeds used for the numbers in the paper:
#   INN  : one run per qubit, seed 3112, first model of the network
#   MLP  : different seed per qubit (the runs whose ANSYS verification is in results/)
MLP_SEED = {'interdig': 3112, 'transmon': 3113, 'starmon': 3114}

# The MLP class defines train() as its own training loop, which shadows
# nn.Module.train(). Calling model.eval() therefore raises, and the original
# scripts ended up running BatchNorm in training mode. That is how the numbers in
# the paper were produced, so it is the default here. Set BN_EVAL = True (or pass
# --bn-eval) to put BatchNorm in eval mode; the MLP then scores slightly better.
BN_EVAL = False

Y = 'fQ'


def load(qubit):
    """Geometry columns and fQ for one transmon type."""
    df = pd.read_csv(DATA / f'data_{qubit}.csv')
    x = df[DEVICES[qubit]].values.astype(np.float32)
    y = df[[Y]].values.astype(np.float32)
    return x, y, df


def inn_split(n, seed=3112):
    """The split used by the INN scripts: seeded permutation, last 10% held out."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    cut = round(0.9 * n)
    return perm[:cut], perm[cut:]


def mlp_split(qubit, seed=None):
    """The split used by the MLP scripts: pandas sample(frac=0.9, random_state=seed)."""
    seed = MLP_SEED[qubit] if seed is None else seed
    df = pd.read_csv(DATA / f'data_{qubit}.csv')
    train = df.sample(frac=0.9, random_state=seed)
    test = df.drop(train.index)
    return train, test


def standardise(x, y):
    """Zero-mean/unit-variance per column, fitted on all rows.

    This is what the original scripts do. It is not a train-only fit, so the test
    rows influence the mean and std; kept as-is so the shipped numbers can be
    reproduced exactly.
    """
    xm, xs = x.mean(0), x.std(0)
    ym, ys = y.mean(0), y.std(0)
    xs[xs == 0] = 1.0
    ys[ys == 0] = 1.0
    return (x - xm) / xs, (y - ym) / ys, (xm, xs, ym, ys)


def load_inn(qubit):
    """The invertible network used for that qubit (one model, seed 3112)."""
    import torch
    import INN
    net = INN.INN(4, 6, 1).model_list[0]
    net.load_state_dict(torch.load(MODELS / 'inn' / f'model_{qubit}.pt', map_location='cpu'))
    net.eval()
    return net


def load_mlp(qubit, which='forward'):
    """MLP trained x->fQ ('forward') or fQ->x ('inverse')."""
    import torch
    import MLP
    model = MLP.MLP(4, 256, 1)
    model.load(MODELS / 'mlp' / f'MLP_{which}_{qubit}.pt')
    if BN_EVAL:
        torch.nn.Module.train(model, False)
    return model


def mape(pred, true):
    pred = np.asarray(pred).reshape(-1)
    true = np.asarray(true).reshape(-1)
    return 100.0 * np.mean(np.abs(pred - true) / np.abs(true))


def rmse(pred, true):
    pred = np.asarray(pred).reshape(-1)
    true = np.asarray(true).reshape(-1)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def inn_forward_predictions(qubit):
    """Predicted vs expected fQ on the INN test split, in GHz."""
    import torch
    x, y, _ = load(qubit)
    xs, ys, (_, _, ym, ys_) = standardise(x, y)
    _, test = inn_split(len(x))
    net = load_inn(qubit)
    with torch.no_grad():
        out = net(torch.tensor(xs[test], dtype=torch.float32))[0][:, 3:].numpy()
    return out * ys_ + ym, ys[test] * ys_ + ym


def mlp_forward_predictions(qubit):
    """Predicted vs expected fQ on the MLP test split, in GHz."""
    import torch
    train_df, test_df = mlp_split(qubit)
    xte = test_df[DEVICES[qubit]].values.astype(np.float32)
    yte = test_df[[Y]].values.astype(np.float32)
    model = load_mlp(qubit, 'forward')
    with torch.no_grad():
        pred = model(torch.tensor(xte, dtype=torch.float32)).numpy()
    return pred, yte
