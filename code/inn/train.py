"""Train one INN on one transmon type.

Same architecture and hyper-parameters as the paper. One network is trained;
the original script built three and only ever optimised the first.

    python code/inn/train.py --qubit interdig
    python code/inn/train.py --qubit transmon --epochs 1000 --out runs/transmon.pt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

import common as C
import INN

ap = argparse.ArgumentParser()
ap.add_argument('--qubit', default='interdig', choices=list(C.DEVICES))
ap.add_argument('--seed', type=int, default=3112)
ap.add_argument('--epochs', type=int, default=1000)
ap.add_argument('--out', default=None)
a = ap.parse_args()

N_EPOCHS = a.epochs
N_ITS = 8
BATCH = 50
LR = 1e-3
L2 = 2e-5
Y_NOISE = 1e-1
ZERO_NOISE = 5e-2

x, y, _ = C.load(qubit := a.qubit)
xs, ys, _ = C.standardise(x, y)
train_idx, test_idx = C.inn_split(len(x), a.seed)

torch.manual_seed(a.seed)
net = INN.INN(4, 6, 1).model_list[0]
with torch.no_grad():
    for p in net.parameters():
        if p.requires_grad:
            p.data = 0.05 * torch.randn_like(p.data)

optim = torch.optim.Adam([p for p in net.parameters() if p.requires_grad],
                         lr=LR, betas=(0.8, 0.9), eps=1e-6, weight_decay=L2)
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(torch.tensor(xs[train_idx]), torch.tensor(ys[train_idx])),
    batch_size=BATCH, shuffle=True, drop_last=True)

fit, mmd = INN.fit, INN.MMD_multiscale
t0 = time.time()

for epoch in range(N_EPOCHS):
    net.train()
    # the reverse loss is ramped in: from the start the forward map is not yet
    # a sane bijection and a strong L_x drives the model into a degenerate state
    loss_factor = min(1.0, 2.0 * 0.002 ** (1.0 - epoch / N_EPOCHS))
    total, n = 0.0, 0

    for xb, yb in loader:
        n += 1
        if n > N_ITS:
            break
        y_clean = yb.clone()

        yb = yb + Y_NOISE * torch.randn(BATCH, 1)
        xb = torch.cat((xb, ZERO_NOISE * torch.randn(BATCH, 0)), 1)
        yb = torch.cat((torch.randn(BATCH, 3), ZERO_NOISE * torch.randn(BATCH, 0), yb), 1)

        optim.zero_grad()

        out = net(xb)[0]
        y_short = torch.cat((yb[:, :3], yb[:, -1:]), 1)

        l = fit(out[:, 3:], yb[:, 3:])
        l = l + mmd(torch.cat((out[:, :3], out[:, -1:].data), 1), y_short)
        total += l.item()
        l.backward()

        yy = y_clean + Y_NOISE * torch.randn(BATCH, 1)
        pad = ZERO_NOISE * torch.randn(BATCH, 0)
        z_pert = out.data[:, :3] + Y_NOISE * torch.randn(BATCH, 3)
        y_rev = torch.cat((z_pert, pad, yy), 1)
        y_rev_rand = torch.cat((torch.randn(BATCH, 3), pad, yy), 1)

        l_rev = loss_factor * mmd(net(y_rev_rand, rev=True)[0][:, :4], xb[:, :4])
        l_rev = l_rev + fit(net(y_rev, rev=True)[0], xb)
        total += l_rev.item()
        l_rev.backward()

        optim.step()

    if (epoch + 1) % 100 == 0 or epoch == N_EPOCHS - 1:
        print(f'epoch {epoch+1:4d}/{N_EPOCHS}  loss {total / max(n, 1):.4f}  '
              f'{(time.time() - t0) / 60:.1f} min', flush=True)

out = Path(a.out) if a.out else C.REPO / 'runs' / f'inn_{qubit}_seed{a.seed}.pt'
out.parent.mkdir(parents=True, exist_ok=True)
torch.save(net.state_dict(), out)
print('saved', out, f'({(time.time() - t0) / 60:.1f} min)')
