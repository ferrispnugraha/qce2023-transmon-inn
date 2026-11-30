# Machine learning based predictive modeling for designing transmon superconducting qubits

Code for the IEEE Quantum Week 2023 paper
[*Machine learning-based predictive modeling for designing transmon superconducting qubits*](https://doi.org/10.1109/QCE57702.2023.00154).

We train an invertible neural network (INN) that maps four geometry parameters of
a transmon to its qubit frequency fQ. Since the network is invertible, the same
model also runs backwards: fix fQ, draw latent vectors, and it returns designs
that would produce that frequency. We compare it with an MLP on three transmon
types from the Qiskit Metal library: interdigitated, transmon pocket and starmon.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{nugraha2023transmon,
  title     = {Machine Learning-Based Predictive Modeling for Designing Transmon Superconducting Qubits},
  author    = {Nugraha, Ferris Prima and Shao, Qiming},
  booktitle = {2023 IEEE International Conference on Quantum Computing and Engineering (QCE)},
  year      = {2023},
  doi       = {10.1109/QCE57702.2023.00154}
}
```

## Setup

```
conda env create -f environment.yml
conda activate qce2023
```

FrEIA is included in `vendor/FrEIA-0.2`, so nothing else needs installing.

## Figures and tables

```
python code/figures/forward.py     # forward modelling, one figure per qubit
python code/figures/inverse.py     # inverse modelling verified by ANSYS
python code/figures/bars.py        # MAPE bar charts
python code/tables.py              # both result tables
```

These read the trained models in `models/` and the verification CSVs in
`results/`, so they finish in a few seconds and no training is needed.

`python code/tables.py` prints:

```
Table 1 - forward modelling
method         time  MAPE (interdig)
MLP         1.00 ms            0.56%
INN          1.87 ms            0.18%
ANSYS        40.1 s                0

Table 2 - inverse modelling
method    inv. time   MAPE same  MAPE ANSYS
MLP         1.00 ms       1.48%       0.63%
INN          20.8 s       0.45%       0.12%
```

Times are measured on the interdigitated transmon, on a 12th Gen Intel Core
i7-12700H running Windows 11, with ANSYS Electromagnetics Suite 2022 R2 and
Python 3.9.13. The MAPE columns are the interdigitated results; the script also
prints the other two qubit types.

## Retraining

```
python code/inn/train.py --qubit interdig                 # about 3 min on CPU
python code/inn/evaluate.py --qubit interdig --trials 10000

python code/mlp/train_forward.py --qubit interdig --seed 3112
python code/mlp/inverse.py --qubit interdig --seed 3112
```

The models shipped in `models/` are the ones used for the paper. The INN was
trained with seed 3112 for all three qubit types. The MLP used seed 3112 for
interdig, 3113 for transmon and 3114 for starmon, because those are the runs whose
ANSYS verification is in `results/verify/`.

## Data

`data/data_<qubit>.csv` has one row per simulated design. The network uses the
four geometry columns and `fQ`; the capacitance matrix, alpha, EC, T1 and T2 in
the same file are not used. The designs come from a grid over the geometry
parameters (4 to 10 values per parameter, 63-95% of the grid filled), simulated
with Qiskit Metal and Ansys Q3D (ANSYS Electromagnetics Suite 2022 R2), and
reduced to fQ with LOM analysis.

## Layout

```
code/common.py           paths, data loading, model loading, MAPE/RMSE
code/inn/                INN definition, training, evaluation
code/mlp/                MLP definition, forward training, inverse training
code/verify/             Qiskit Metal + Ansys verification (needs Ansys)
code/figures/            the three figure scripts
code/tables.py           the two tables
models/                  trained INN and MLP checkpoints
results/                 verification CSVs and timing logs used by the figures
data/                    the three datasets
vendor/FrEIA-0.2/        the FrEIA snapshot this code needs
```

## Notes

**BatchNorm in the MLP.** `MLP.train()` is a training loop that shadows
`nn.Module.train()`, so `model.eval()` raises and the original scripts ran
BatchNorm in training mode during prediction. The numbers above are from that
path. With BatchNorm in eval mode the MLP scores better, 0.48 / 0.52 / 0.46%
instead of 0.56 / 0.68 / 0.62%; pass `--bn-eval` to any figure or table script to
see it.

**Inverse estimates.** `code/inn/evaluate.py` reports the histogram mode (what the
original script used, sensitive to the number of samples) and the posterior mean.
At 100 samples the mode gives about 1.4% for interdig; at 10000 it gives 0.5%; the
mean gives 0.18%. The verification CSVs in `results/` were produced with 10000
samples per test point.

**Overfitting.** Inside the sampled design space the INN does not overfit. Train
vs test MAPE: 0.150 vs 0.176% (interdig), 0.289 vs 0.322% (transmon), 0.188 vs
0.188% (starmon). The MLP overfits mildly: 0.398 vs 0.561%, 0.409 vs 0.683%,
0.423 vs 0.615%. Held-out parameter values are not covered here; the test split
only holds out random rows, so every geometry value in the test set also appears
in training.

## License

MIT. See `LICENSE`.
