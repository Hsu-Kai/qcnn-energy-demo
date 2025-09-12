# QCNN Energy Prediction Demo

This repository demonstrates a **Quantum Convolutional Neural Network (QCNN)** using **PennyLane + JAX**
to predict per‑atom energies from bispectrum descriptors. It ships with small example data so you can run it
out‑of‑the‑box.

> Circuit pattern adapted from the PennyLane tutorial on learning with few data:  
> https://pennylane.ai/qml/demos/tutorial_learning_few_data

---

## Repository layout

```
qcnn-energy-demo/
├─ qcnn_energy_demo.py          # main script (expects files below by default)
├─ PbMOF.db                     # ASE database with structures + energies (example data)
├─ bispectrum_PbMOF.npy         # precomputed descriptors aligned to the DB rows (example data)
├─ README.md
├─ requirements.txt
└─ .gitignore
```

> **Note:** The script should be configured to look for `./PbMOF.db` and `./bispectrum_PbMOF.npy`.  
> If you change the filenames or locations, update the loader in the script (e.g., `load_data_from_db(...)`
> and the descriptor path in `load_qcnn_data(...)`).

---

## Quickstart

### 1) Set up an environment
```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2) Run
```bash
python qcnn_energy_demo.py
```

The script will:
- Load **structures/energies** from `PbMOF.db` (ASE database).
- Load **descriptors** from `bispectrum_PbMOF.npy`.
- Train a QCNN across multiple train‑set sizes and repetitions.
- Save artifacts (metrics, parameters, splits) to the repo folder.

---

## What gets saved
- `qcnn_results_df.pkl` — training logs (per‑step cost/acc + predictions).
- `qcnn_final_weights.npy` — final convolution weights for each run.
- `qcnn_final_weights_last.npy` — final dense‑layer parameters for each run.
- `train_indices.json`, `qcnn_test_indices.npy` — indices used to create splits.

> Paths may differ slightly if you’ve customized the script.

---

## Data expectations

- `PbMOF.db` is an ASE database with rows convertible to `Atoms` and energies available.
- `bispectrum_PbMOF.npy` is a NumPy array of descriptors **aligned** to the DB rows. The number of
  rows in the descriptor file must match the number of usable rows in the DB.

---

## Reproducibility & configuration

- The script sets JAX to **CPU** and enables **64‑bit**.
- A global `SEED` controls NumPy/JAX randomness used in splits and parameter init.
- Model shape parameters include `NUM_WIRES` (qubits) and the number of conv+pool stages
  (used consistently to size the final dense layer).
- If your descriptor vector length `F` exceeds `2**NUM_WIRES`, either apply PCA to reduce `F` or
  increase `NUM_WIRES`. A runtime check will raise a clear error if it’s too large.

---

## Troubleshooting

### “AmplitudeEmbedding: features too long”
The feature length must be ≤ `2**NUM_WIRES`. Reduce features (e.g., PCA) or raise `NUM_WIRES`.

### “The size of the last layer weights vector is incorrect!”
This happens when the final dense parameter count `(4**K - 1)` doesn’t match the number of
**surviving wires** `K` in your circuit after pooling. Ensure the helper that computes surviving wires
uses **ceil‑halving** to mirror `wires = wires[::2]`:
```python
def conv_net_geometry(num_wires: int, layers: int) -> int:
    w = num_wires
    for _ in range(layers):
        w = max(1, (w + 1) // 2)  # ceil-halving
    return w
```
and size the dense vector as `size=(4**K - 1,)` where `K = conv_net_geometry(NUM_WIRES, layers)`.

### “Cannot find energies/atoms in DB rows”
Make sure rows have energies and can be converted to `Atoms`. The script skips unusable rows.

---

## Notes

- The QCNN observable (⟨Z⟩ on qubit 0) is a dimensionless scalar. You can map predictions to physical energy units if desired.

