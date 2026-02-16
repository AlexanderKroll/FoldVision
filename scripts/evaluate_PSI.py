import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, matthews_corrcoef, roc_auc_score

from foldvision.dataloader import get_full_bounding_boxes
from foldvision.finetune_PSI import ProtSmilesContrastiveModel
from foldvision.PSI_data import ProtSmilesDataset, make_loader


def assert_binary_labels(df: pd.DataFrame):
    vals = pd.unique(df["label"].dropna())
    bad = [v for v in vals if v not in (0, 1)]
    if bad:
        raise ValueError(f"Binary task requires labels in {{0,1}}. Found invalid values: {bad}")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--csv", required=True, help="CSV with columns Protein ID, SMILES, [optional label]")
    p.add_argument("--checkpoint", required=True, help="Path to best_*.pt checkpoint")
    p.add_argument("--task", choices=["regression", "binary"], required=True)

    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--smiles_max_length", type=int, default=256)

    p.add_argument("--n_preds", type=int, default=10, help="Number of augmented predictions per sample (protein rotations).")
    p.add_argument("--base_seed", type=int, default=123, help="Base seed; run r uses base_seed + r.")
    p.add_argument("--augment", action="store_true", help="Enable protein augmentations during eval (recommended).")

    p.add_argument("--out_npz", default=None, help="Where to save predictions (.npz). If None, saves next to ckpt.")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    df = pd.read_csv(args.csv)

    # label is optional ---
    required_cols = ["Protein ID", "SMILES"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"CSV missing column '{col}'")

    has_labels = ("label" in df.columns)
    if not has_labels:
        print("[INFO] No 'label' column found -> prediction-only mode (skipping metrics).")
        # Keep pipeline compatible with ProtSmilesDataset by adding dummy labels:
        df["label"] = 0.0

    if args.task == "binary" and has_labels:
        assert_binary_labels(df)

    boxes_path = os.path.join(args.data_path, "bounding_boxes.npy")
    bounding_boxes = np.load(boxes_path, allow_pickle=True).item()
    boxes_keys = set(bounding_boxes.keys())

    df = df[df["Protein ID"].astype(str).map(lambda x: (x + ".npz") in boxes_keys)].copy()
    if len(df) == 0:
        raise RuntimeError("No proteins in CSV exist in bounding_boxes.npy after filtering.")

    pids = df["Protein ID"].astype(str).tolist()
    split_files_with_boxes = get_full_bounding_boxes(bounding_boxes, pids)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    encoder_id = ckpt.get("encoder_id", "AlexanderKroll/foldvision-encoder")
    molformer_id = ckpt.get("molformer_id", "ibm-research/MoLFormer-XL-both-10pct")
    molformer_revision = ckpt.get("molformer_revision", None)

    model = ProtSmilesContrastiveModel(
        encoder_id=encoder_id,
        molformer_id=molformer_id,
        regression=(args.task == "regression"),
        revision=molformer_revision,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    N = len(df)

    # --- build dataset once (augment flag lives in dataset) ---
    ds = ProtSmilesDataset(args.data_path, df, split_files_with_boxes, augment=bool(args.augment))

    preds_all = None  # allocate after first run once we know exact length/order
    run_pids = None
    run_smiles = None
    run_true = None
    for r in range(args.n_preds):
        np.random.seed(args.base_seed + r)
        torch.manual_seed(args.base_seed + r)

        loader = make_loader(
            ds, model.tokenizer,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            seed=args.base_seed + r,
            smiles_max_length=args.smiles_max_length,
            return_smiles=True,
        )

        run_preds = []
        run_smiles_local = []
        run_pids_local = []
        run_true_local = []

        for X, tok, y, pids_b, smiles_b in tqdm(loader, desc=f"Run {r+1}/{args.n_preds}", leave=False):
            X = X.to(device, non_blocking=True)
            tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}

            zp, zs = model(X, tok["input_ids"], tok["attention_mask"])
            cos = F.cosine_similarity(zp, zs, dim=1)
            pred = model.predict_from_cosine(cos)

            run_preds.append(pred.detach().cpu().numpy().astype(np.float32))
            run_smiles_local.extend(smiles_b)
            run_pids_local.extend(pids_b)
            if has_labels:
                run_true_local.extend(y.detach().cpu().numpy().astype(np.float32))

        run_preds = np.concatenate(run_preds, axis=0)

        # allocate preds_all after first run (robust if loader length != N for any reason)
        if preds_all is None:
            preds_all = np.zeros((args.n_preds, run_preds.shape[0]), dtype=np.float32)
            run_pids = run_pids_local
            run_smiles = run_smiles_local
            run_true = np.array(run_true_local, dtype=np.float32) if has_labels else None

            if run_preds.shape[0] != N:
                print(f"[WARN] First run produced {run_preds.shape[0]} preds but CSV had N={N}. "
                      f"Saving predictions for produced length.")

        if run_preds.shape[0] != preds_all.shape[1]:
            raise RuntimeError(f"Run {r} produced {run_preds.shape[0]} preds but expected {preds_all.shape[1]}")

        preds_all[r] = run_preds

        # Optional debug
        run_names = [f"{pid}___{smi}" for pid, smi in zip(run_pids_local, run_smiles_local)]
        pred_dict = dict(zip(run_names, run_preds))
        print("Length of preds dict for run", r, ":", len(pred_dict))
        print("Run", r, "pred examples:", list(pred_dict.items())[:5])

    pred_mean = preds_all.mean(axis=0)
    pred_std = preds_all.std(axis=0)

    print("============================================================")
    print(f"Evaluated N_pred={pred_mean.shape[0]} samples with n_preds={args.n_preds} augmentations.")
    print("Pred mean/std examples:", list(zip(pred_mean[:5], pred_std[:5])))

    # ---------------- metrics (ONLY if labels exist) ----------------
    if has_labels:
        y_true = run_true  # aligned to saved order

        if args.task == "regression":
            sp = spearmanr(y_true, pred_mean).correlation
            pr = pearsonr(y_true, pred_mean)[0]
            mae = float(mean_absolute_error(y_true, pred_mean))
            r2 = float(r2_score(y_true, pred_mean))
            mse = float(np.mean((pred_mean - y_true) ** 2))
            rmse = float(np.sqrt(mse))

            print(f"[METRIC] Spearman r : {sp:.6f}")
            print(f"[METRIC] Pearson r  : {pr:.6f}")
            print(f"[METRIC] MAE        : {mae:.6f}")
            print(f"[METRIC] R2         : {r2:.6f}")
            print(f"[METRIC] RMSE       : {rmse:.6f}")

        else:
            probs = np.clip(pred_mean, 0.0, 1.0)
            y_hat = (probs >= 0.5).astype(int)
            y_true_int = y_true.astype(int)

            acc = float(accuracy_score(y_true_int, y_hat))
            mcc = float(matthews_corrcoef(y_true_int, y_hat))
            if len(np.unique(y_true_int)) < 2:
                roc_auc = None
                print("[WARN] ROC-AUC undefined: only one class present in y_true.")
            else:
                roc_auc = float(roc_auc_score(y_true_int, probs))

            print(f"[METRIC] Accuracy   : {acc:.6f}")
            print(f"[METRIC] MCC        : {mcc:.6f}")
            if roc_auc is not None:
                print(f"[METRIC] ROC-AUC    : {roc_auc:.6f}")

    else:
        print("[INFO] Prediction-only mode: metrics skipped (no labels).")

    print("============================================================")

    if args.out_npz is None:
        out_npz = os.path.splitext(args.checkpoint)[0] + "_eval_preds.npz"
    else:
        out_npz = args.out_npz

    # --- save: if labels absent, do not write y_true ---
    save_kwargs = dict(
        out_npz=out_npz,
        protein_ids=np.array(run_pids, dtype=object),
        smiles=np.array(run_smiles, dtype=object),
        pred_mean=pred_mean,
        pred_std=pred_std,
        preds_all=preds_all,
        has_labels=np.array([bool(has_labels)], dtype=bool),
    )
    if has_labels:
        save_kwargs["y_true"] = run_true

    np.savez_compressed(out_npz, **save_kwargs)
    print("[SAVED]", out_npz)


if __name__ == "__main__":
    main()
