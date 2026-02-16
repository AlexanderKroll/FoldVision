import os
# Silence tokenizer parallelism warning (important if you later use num_workers > 0)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from sklearn.metrics import accuracy_score, matthews_corrcoef, r2_score, mean_absolute_error, mean_squared_error

from foldvision.dataloader import get_full_bounding_boxes
from foldvision.finetune_PSI import ProtSmilesContrastiveModel
from foldvision.PSI_data import ProtSmilesDataset, make_loader


def assert_binary_labels(df: pd.DataFrame):
    vals = pd.unique(df["label"].dropna())
    bad = [v for v in vals if v not in (0, 1)]
    if bad:
        raise ValueError(f"Binary task requires labels in {{0,1}}. Found invalid values: {bad}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", required=True)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", default=None)

    p.add_argument("--task", choices=["regression", "binary"], default="regression")
    p.add_argument("--neg_weight", type=float, default=None, help="(binary only) weight for y=0 samples. Example: 0.5. If None, no weighting used.")

    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--smiles_max_length", type=int, default=256)

    p.add_argument("--encoder_id", default="AlexanderKroll/foldvision-encoder")
    p.add_argument("--molformer_id", default="ibm-research/MoLFormer-XL-both-10pct")
    p.add_argument("--molformer_revision", default=None, help="Optional HF revision (commit SHA) to pin MoLFormer code.")

    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--task_name", required=True)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", default=None, help="Path to checkpoint (.pt) to resume training from")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = bool(args.amp and device == "cuda")
    print("============================================================")
    print("Prot+SMILES contrastive training")
    print(" Device      :", device)
    print(" AMP         :", use_amp)
    print(" Task        :", args.task)
    print(" Task name   :", args.task_name)
    print(" LR          :", args.lr)
    print(" Batch size  :", args.batch_size)
    print(" Epochs      :", args.epochs)
    print(" Neg weight  :", args.neg_weight)
    print("============================================================")

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv) if args.val_csv else None

    for col in ["Protein ID", "SMILES", "label"]:
        if col not in train_df.columns:
            raise ValueError(f"train_csv missing column '{col}'")
        if val_df is not None and col not in val_df.columns:
            raise ValueError(f"val_csv missing column '{col}'")

    if args.task == "binary":
        assert_binary_labels(train_df)
        if val_df is not None:
            assert_binary_labels(val_df)

    boxes_path = os.path.join(args.data_path, "bounding_boxes.npy")
    bounding_boxes = np.load(boxes_path, allow_pickle=True).item()
    boxes_keys = set(bounding_boxes.keys())

    # keep only proteins present in bounding_boxes (keys are *.npz)
    train_df = train_df[train_df["Protein ID"].astype(str).map(lambda x: (x + ".npz") in boxes_keys)].copy()
    if val_df is not None:
        val_df = val_df[val_df["Protein ID"].astype(str).map(lambda x: (x + ".npz") in boxes_keys)].copy()

    if len(train_df) == 0:
        raise RuntimeError("No train proteins found in bounding_boxes.npy after filtering.")

    train_pids = train_df["Protein ID"].astype(str).tolist()
    val_pids = val_df["Protein ID"].astype(str).tolist() if val_df is not None else []
    split_files_with_boxes = get_full_bounding_boxes(bounding_boxes, train_pids + val_pids)

    # Regression rescaling init from label stats
    regression = (args.task == "regression")
    if regression:
        y = train_df["label"].astype(float).values
        init_bias = float(np.mean(y))
        init_scale = float(np.std(y) + 1e-6)
        print(f"[REG] init_bias={init_bias:.4f}, init_scale={init_scale:.4f}")
    else:
        init_bias, init_scale = 0.0, 1.0

    model = ProtSmilesContrastiveModel(
        encoder_id=args.encoder_id,
        molformer_id=args.molformer_id,
        regression=regression,
        init_scale=init_scale,
        init_bias=init_bias,
        revision=args.molformer_revision,
    ).to(device)

    # Loaders: train aug ON, val aug OFF
    train_ds = ProtSmilesDataset(args.data_path, train_df, split_files_with_boxes, augment=True)
    train_loader = make_loader(
        train_ds,
        model.tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
        smiles_max_length=args.smiles_max_length,
    )

    val_loader = None
    if val_df is not None and len(val_df) > 0:
        val_ds = ProtSmilesDataset(args.data_path, val_df, split_files_with_boxes, augment=False)
        val_loader = make_loader(
            val_ds,
            model.tokenizer,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            seed=args.seed,
            smiles_max_length=args.smiles_max_length,
        )

    opt = AdamW(model.parameters(), lr=args.lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    loss_fn = nn.MSELoss(reduction="none")

    best_val = float("inf")
    start_epoch = 1

    best_path = os.path.join(args.out_dir, f"best_{args.task_name}_{args.task}.pt")
    last_path = os.path.join(args.out_dir, f"last_{args.task_name}_{args.task}.pt")

    # ---- resume ----
    if args.resume is not None:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            
            for state in opt.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(device)
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_val = float(ckpt.get("best_val", best_val))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"[RESUME] start_epoch={start_epoch} | best_val={best_val:.6f}")

    for epoch in range(start_epoch, args.epochs + 1):
        # ---------------- train ----------------
        model.train()
        tloss = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]")
        for X, tok, y, _ in pbar:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}

            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast(device_type="cuda"):
                    zp, zs = model(X, tok["input_ids"], tok["attention_mask"])
                    #cos = F.cosine_similarity(zp, zs, dim=1)#
                    eps = 1e-8
                    zp = zp / (zp.norm(dim=1, keepdim=True) + eps)
                    zs = zs / (zs.norm(dim=1, keepdim=True) + eps)
                    cos = (zp * zs).sum(dim=1)

                    pred = model.predict_from_cosine(cos)
                    per = loss_fn(pred, y)

                    if args.task == "binary" and args.neg_weight is not None:
                        w = torch.where(y == 1, torch.ones_like(y), torch.full_like(y, float(args.neg_weight)))
                        per = per * w

                    loss = per.mean()

                if not torch.isfinite(loss):
                    print("[WARN] Non-finite loss detected, skipping batch.")
                    continue

                scaler.scale(loss).backward()

                # Clip gradients safely in AMP
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                scaler.step(opt)
                scaler.update()
            else:
                zp, zs = model(X, tok["input_ids"], tok["attention_mask"])
                cos = F.cosine_similarity(zp, zs, dim=1)
                pred = model.predict_from_cosine(cos)
                per = loss_fn(pred, y)

                if args.task == "binary" and args.neg_weight is not None:
                    w = torch.where(y == 1, torch.ones_like(y), torch.full_like(y, float(args.neg_weight)))
                    per = per * w

                loss = per.mean()
                loss.backward()
                opt.step()

            tloss.append(float(loss.item()))
            pbar.set_postfix(loss=float(np.mean(tloss)))

        train_loss = float(np.mean(tloss)) if tloss else float("nan")

        # ---------------- val ----------------
        val_loss = None
        if val_loader is not None:
            model.eval()
            vloss = []
            y_true, y_pred = [], []

            with torch.no_grad():
                for X, tok, y, _ in tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]", leave=False):
                    X = X.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True).float()
                    tok = {k: v.to(device, non_blocking=True) for k, v in tok.items()}

                    if use_amp:
                        with torch.amp.autocast(device_type="cuda"):
                            zp, zs = model(X, tok["input_ids"], tok["attention_mask"])
                            cos = F.cosine_similarity(zp, zs, dim=1)
                            pred = model.predict_from_cosine(cos)
                            per = loss_fn(pred, y)
                    else:
                        zp, zs = model(X, tok["input_ids"], tok["attention_mask"])
                        cos = F.cosine_similarity(zp, zs, dim=1)
                        pred = model.predict_from_cosine(cos)
                        per = loss_fn(pred, y)

                    if args.task == "binary" and args.neg_weight is not None:
                        w = torch.where(y == 1, torch.ones_like(y), torch.full_like(y, float(args.neg_weight)))
                        per = per * w

                    vloss.append(float(per.mean().item()))
                    y_true.extend(y.detach().cpu().numpy().reshape(-1))
                    y_pred.extend(pred.detach().cpu().numpy().reshape(-1))

            val_loss = float(np.mean(vloss)) if vloss else float("nan")

            if args.task == "binary":
                acc = accuracy_score(y_true, np.array(y_pred) >= 0.5)
                mcc = matthews_corrcoef(y_true, np.array(y_pred) >= 0.5)
                val_metric_loss = val_loss
                val_loss = -mcc  # We want to maximize MCC, so use negative as "loss"
                print(f" Val acc: {acc:.4f} | mcc: {mcc:.4f}")
            

        # ---------------- log ----------------
        msg = f"Epoch {epoch:03d} | train {train_loss:.6f}"
        if val_loss is not None:
            if args.task == "binary":
                msg += f" | val acc {acc:.4f} | val mcc {mcc:.4f}"
            else:
                msg += f" | val {val_loss:.6f}"
        print(msg)

        # ---------------- save last ----------------
        ckpt_last = {
            "epoch": epoch,
            "task": args.task,
            "task_name": args.task_name,
            "encoder_id": args.encoder_id,
            "molformer_id": args.molformer_id,
            "molformer_revision": args.molformer_revision,
            "neg_weight": args.neg_weight,
            "best_val": best_val,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        torch.save(ckpt_last, last_path)

        # ---------------- save best ----------------
        if val_loss is not None and val_loss < best_val:
            best_val = val_loss
            ckpt_last["best_val"] = best_val
            torch.save(ckpt_last, best_path)
            print(f"[SAVE] best improved -> {best_path} (best_val={best_val:.6f})")
            if args.task == "binary":
                print(f"         acc={acc:.4f} | mcc={mcc:.4f} | val_loss={val_metric_loss:.6f}")
            else:
                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                r2 = r2_score(y_true, y_pred)
                print(f"         mse={mse:.6f} | mae={mae:.6f} | r2={r2:.6f}")

    print("============================================================")
    if args.task == "binary":
        print(f"[DONE] best_val (for MCC): {-best_val:.6f}.")
    else:
        print("[DONE] best_val:", best_val)
    print(" best:", best_path)
    print(" last:", last_path)
    print("============================================================")


if __name__ == "__main__":
    main()
