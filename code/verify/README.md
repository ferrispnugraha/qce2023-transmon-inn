# ANSYS verification

These scripts take the geometries recovered by the inverse models, rebuild each
one in Qiskit Metal, run the LOM analysis with Ansys Q3D, and write the resulting
fQ next to the true value. The CSVs they produced are in `../../results/verify/`
and are what the inverse figures and Table 2 read.

Running them needs, in addition to the main environment:

```
qiskit-metal      (with a working Ansys Q3D installation)
scqubits
pyEPR
```

The results in this repository were produced with **ANSYS Electromagnetics
Suite 2022 R2** (Q3D Extractor) on Windows 11, Qiskit Metal as bundled in the
original project (2023), scqubits, and Python 3.9.13.

Neither package is part of `environment.yml`, and Ansys is commercial, so this
step cannot be reproduced without those. The scripts are included so the
procedure is documented.

```
python code/verify/verifier_interdig.py     # edit the working directory first
python code/verify/calc_mape.py             # MAPE from one *_LOM_final.csv
```

`verifier_*.py` were written to run from the original project layout and use
paths relative to it. Set the input CSV (the output of `code/mlp/inverse.py` or
the inverse half of `code/inn/evaluate.py`) and the working directory before
running.
