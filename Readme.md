# FoldVision

FoldVision is a 3D-CNN encoder for proteins.
It turns preprocessed 3D protein structures into fixed-size embeddings (`1024` dims), and supports:
- protein-only training/evaluation
- protein+SMILES (PSI: protein-small molecule interactions) training/evaluation

## 1) Environment Setup and Install

```bash
# from repo root
conda create -n foldvision python=3.11 -y
conda activate foldvision

python -m pip install --upgrade pip

# install torch for your platform (CPU/GPU)
python -m pip install "torch>=2.0"

# install FoldVision + optional training deps
python -m pip install -e ".[all]"
```

Notes:
- Some models are downloaded from Hugging Face on first use.
- If you only need core package functionality, `pip install -e .` is enough.

## 2) Preprocess Data (PDB -> sparse NPZ)

Input: a folder of `.pdb` files (filename without `.pdb` is the `Protein ID`).

```bash
python scripts/preprocess_pdb_dir.py \
  --pdb_dir data/dummy_input_data/PDBs \
  --out_dir data/test_processed \
  --continue_run
```

Output:
- `data/test_processed/bounding_boxes.npy`
- `data/test_processed/numpy_3D_point_lists/<ProteinID>.npz`

## 2.1) Example Input CSVs (Dummy Files)

Protein-only examples:
- `data/dummy_input_data/prot_dummy/train_dummy.csv`
- `data/dummy_input_data/prot_dummy/val_dummy.csv`

PSI examples:
- `data/dummy_input_data/prot_smiles_dummy/train_binary.csv`
- `data/dummy_input_data/prot_smiles_dummy/val_binary.csv`
- `data/dummy_input_data/prot_smiles_dummy/train_regression.csv`
- `data/dummy_input_data/prot_smiles_dummy/val_regression.csv`

## 3) Generate Embeddings

```bash
python scripts/embed_proteins.py \
  --work_dir data/test_processed \
  --out_dir eval_outputs/test/embeddings \
  --n_runs 2 \
  --batch_size 2 \
  --num_workers 0
```

Output:
- per-run files: `embeddings_runXX.npz`
- mean/std file: `embeddings_mean.npz`

Why multiple embeddings?
- During loading, random 3D rotations are applied as augmentation.
- Each run therefore gives a slightly different embedding for the same protein.
- This is useful for orientation robustness and uncertainty estimation.
- You can either:
  - use run-specific embeddings (`embeddings_runXX.npz`), or
  - use averaged embeddings (`embeddings_mean.npz`).

## 4) Train

### A) Protein-only (`scripts/train.py`)

CSV format:
- required columns: `Protein ID`, `label`

```bash
python scripts/train.py \
  --data_path data/test_processed \
  --train_csv data/dummy_input_data/prot_dummy/train_dummy.csv \
  --val_csv data/dummy_input_data/prot_dummy/val_dummy.csv \
  --task binary \
  --task_name dummy_base \
  --epochs 2 \
  --batch_size 2 \
  --num_workers 0 \
  --lr 1e-4 \
  --out_dir checkpoints/test
```

### B) Protein+SMILES PSI (`scripts/train_PSI.py`)

CSV format:
- required columns: `Protein ID`, `SMILES`, `label`

```bash
python scripts/train_PSI.py \
  --data_path data/test_processed \
  --train_csv data/dummy_input_data/prot_smiles_dummy/train_regression.csv \
  --val_csv data/dummy_input_data/prot_smiles_dummy/val_regression.csv \
  --task regression \
  --task_name dummy_psi_reg \
  --epochs 2 \
  --batch_size 2 \
  --num_workers 0 \
  --lr 1e-5 \
  --out_dir checkpoints/test
```

Checkpoints are written to `checkpoints/test/`.

## 5) Evaluate

### A) Protein-only evaluation

```bash
python scripts/evaluate.py \
  --data_path data/test_processed \
  --csv data/dummy_input_data/prot_dummy/val_dummy.csv \
  --task binary \
  --task_name dummy_base \
  --checkpoint checkpoints/test/best_dummy_base_binary.pt \
  --batch_size 2 \
  --n_preds 2 \
  --num_workers 0 \
  --out_dir eval_outputs/test
```

For binary tasks:
- model output is logit
- probability is `sigmoid(logit)`
- saved output contains both `pred_mean` (logit) and `pred_proba_mean` (probability)

Why multiple predictions?
- `--n_preds` runs test-time augmentation (random rotations) multiple times.
- You get per-run predictions (`preds_all`) and aggregated output (`pred_mean`).
- Use `pred_mean` for stable scoring, or use per-run values if you want uncertainty spread.

### B) PSI evaluation

```bash
python scripts/evaluate_PSI.py \
  --data_path data/test_processed \
  --csv data/dummy_input_data/prot_smiles_dummy/val_regression.csv \
  --task regression \
  --checkpoint checkpoints/test/best_dummy_psi_reg_regression.pt \
  --batch_size 2 \
  --n_preds 2 \
  --num_workers 0 \
  --augment \
  --out_npz eval_outputs/test/dummy_psi_reg_eval.npz
```

## 6) AMP Usage

AMP is available for **training scripts**:
- `scripts/train.py`
- `scripts/train_PSI.py`

Enable AMP by adding `--amp`:

```bash
python scripts/train.py ... --amp
python scripts/train_PSI.py ... --amp
```

Behavior:
- On CUDA, AMP is used.
- On CPU, `--amp` is ignored safely.

## 7) Citation

If you use FoldVision, please cite:

Kroll A, Yadav S, Lercher MJ. **FoldVision: A compute-efficient atom-level 3D protein encoder**. bioRxiv (2026). doi: [10.64898/2026.01.23.701326](https://doi.org/10.64898/2026.01.23.701326).

---

If you run commands from the repo root, no extra path setup is needed.
