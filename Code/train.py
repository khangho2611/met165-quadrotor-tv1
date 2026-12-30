"""Train mlp, gru, tcn, and pi_tcn 6-DoF wrench observers with early stopping.

Run from project root (MET165_QUADROTOR_DEEP_LEARNING/):
    python Code/train.py --seeds 42,43,44 --epochs 45
    python Code/train.py --smoke
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from observers import (
        LEARNED_MODEL_KEYS,
        build_observer,
        heteroscedastic_wrench_loss,
    )
except ImportError:
    from Code.observers import (
        LEARNED_MODEL_KEYS,
        build_observer,
        heteroscedastic_wrench_loss,
    )

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH: Path = PROJECT_ROOT / "Code" / "deep_learning" / "data" / "wrench_dataset.npz"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_zero_episode_overlap(data: np.lib.npyio.NpzFile) -> Dict[str, object]:
    """Assert zero episode ID overlap across train, val, test_indist, and test_ood."""
    splits = ("train", "val", "test_indist", "test_ood")
    ep_sets = {s: set(int(e) for e in np.unique(data[f"{s}_ep"])) for s in splits}
    overlaps: Dict[str, int] = {}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            inter = ep_sets[s1] & ep_sets[s2]
            overlaps[f"{s1}_vs_{s2}"] = len(inter)
            if inter:
                raise ValueError(f"Episode leakage detected between {s1} and {s2}: {sorted(inter)}")
    return {
        "counts": {s: int(data[f"{s}_X"].shape[0]) for s in splits},
        "episodes": {s: len(ep_sets[s]) for s in splits},
        "overlaps": overlaps,
    }


def compute_train_normalizer(
    train_x: np.ndarray, train_y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute feature and target mean/std strictly from the training split."""
    x_mean = train_x.reshape(-1, train_x.shape[-1]).mean(axis=0).astype(np.float32)
    x_std = np.maximum(train_x.reshape(-1, train_x.shape[-1]).std(axis=0), 1e-4).astype(np.float32)
    y_mean = train_y.mean(axis=0).astype(np.float32)
    y_std = np.maximum(train_y.std(axis=0), 1e-4).astype(np.float32)
    return x_mean, x_std, y_mean, y_std


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    channel_scales: torch.Tensor,
) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mean, log_std = model(xb)
            loss = heteroscedastic_wrench_loss(
                mean, log_std, yb, channel_scales=channel_scales
            )
            bs = xb.shape[0]
            total_loss += float(loss.item()) * bs
            total_n += bs
    return total_loss / max(total_n, 1)


def train_one(
    model_key: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    norm_stats: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    grad_clip: float,
    out_dir: Path,
    primary_seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    set_seed(seed)
    x_mean, x_std, y_mean, y_std = norm_stats
    channel_scales = torch.from_numpy(y_std).to(device=device, dtype=torch.float32)

    model = build_observer(model_key).to(device)
    model.set_normalizer(x_mean, x_std, y_mean, y_std)  # type: ignore[attr-defined]
    n_params = model.count_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-5
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history_rows: List[Dict[str, object]] = []
    stopped_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_n = 0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            mean, log_std = model(xb)
            loss = heteroscedastic_wrench_loss(
                mean, log_std, yb, channel_scales=channel_scales
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            bs = xb.shape[0]
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        scheduler.step()
        train_loss = train_loss_sum / max(train_n, 1)
        val_loss = evaluate_loss(model, val_loader, device, channel_scales)
        stopped_epoch = epoch

        history_rows.append(
            {
                "model": model_key,
                "seed": int(seed),
                "epoch": int(epoch),
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": round(cur_lr, 8),
            }
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    train_time_s = time.perf_counter() - t0
    peak_cuda_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    # Restore best validation-loss weights before saving
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_key": model_key,
        "seed": int(seed),
        "params": n_params,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": float(best_val_loss),
        "state_dict": best_state,
    }
    if seed == primary_seed:
        ckpt_path = out_dir / f"{model_key}.pt"
    else:
        ckpt_path = out_dir / f"{model_key}_s{seed}.pt"
    torch.save(payload, ckpt_path)

    print(
        f"[{model_key:6s} | s={seed}] params={n_params:7d} "
        f"best_ep={best_epoch:2d}/{stopped_epoch:2d} "
        f"best_val={best_val_loss:.5f} time={train_time_s:.1f}s "
        f"vram={peak_cuda_mb:.1f}MB -> {ckpt_path.name}"
    )

    run_summary = {
        "model": model_key,
        "seed": int(seed),
        "checkpoint": str(ckpt_path.name),
        "is_primary": bool(seed == primary_seed),
        "params": int(n_params),
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "early_stopped": bool(stopped_epoch < epochs),
        "best_val_loss": float(best_val_loss),
        "train_time_s": round(train_time_s, 3),
        "device": str(device),
        "peak_cuda_mb": round(peak_cuda_mb, 2),
    }
    return history_rows, run_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MET165 6-DoF wrench observers.")
    p.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_PATH))
    p.add_argument("--models", type=str, default=",".join(LEARNED_MODEL_KEYS))
    p.add_argument("--seeds", type=str, default="42,43,44")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--out-dir", type=str, default="Model")
    p.add_argument("--history-path", type=str, default="Output/history.csv")
    p.add_argument("--summary-path", type=str, default="Output/logs/train_summary.json")
    p.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--smoke", action="store_true", help="Fast temp-dir smoke run (never overwrites evidence).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_keys:
        if m not in LEARNED_MODEL_KEYS:
            raise ValueError(f"Unsupported trainable model key {m!r}; expected in {LEARNED_MODEL_KEYS}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    primary_seed = 42 if 42 in seeds else seeds[0]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=False) as data:
        dataset_stats = verify_zero_episode_overlap(data)
        train_x = data["train_X"].astype(np.float32, copy=False)
        train_y = data["train_Y"].astype(np.float32, copy=False)
        val_x = data["val_X"].astype(np.float32, copy=False)
        val_y = data["val_Y"].astype(np.float32, copy=False)

    tmp_ctx = None
    if args.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="met165_smoke_")
        tmp_root = Path(tmp_ctx.name)
        out_dir = tmp_root / "Model"
        history_path = tmp_root / "history.csv"
        summary_path = tmp_root / "train_summary.json"
        epochs = min(args.epochs, 2)
        seeds = [seeds[0]]
        primary_seed = seeds[0]
        train_x, train_y = train_x[:512], train_y[:512]
        val_x, val_y = val_x[:256], val_y[:256]
        print(f"[SMOKE] Writing temp outputs to {tmp_root} (epochs={epochs}, n_train=512)")
    else:
        out_dir = Path(args.out_dir)
        history_path = Path(args.history_path)
        summary_path = Path(args.summary_path)
        epochs = int(args.epochs)

    norm_stats = compute_train_normalizer(train_x, train_y)
    pin = device.type == "cuda"

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_ds = TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y))
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin, drop_last=False
    )

    print(
        f"Training {model_keys} | seeds={seeds} (primary={primary_seed}) | "
        f"device={device} | epochs={epochs} | patience={args.patience}"
    )
    print(f"Dataset counts={dataset_stats['counts']} episodes={dataset_stats['episodes']}")

    all_history: List[Dict[str, object]] = []
    runs: List[Dict[str, object]] = []
    t_total = time.perf_counter()

    for model_key in model_keys:
        for seed in seeds:
            hist, summ = train_one(
                model_key=model_key,
                seed=seed,
                train_loader=train_loader,
                val_loader=val_loader,
                norm_stats=norm_stats,
                device=device,
                epochs=epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                grad_clip=args.grad_clip,
                out_dir=out_dir,
                primary_seed=primary_seed,
            )
            all_history.extend(hist)
            runs.append(summ)

    total_time_s = round(time.perf_counter() - t_total, 3)

    history_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "seed", "epoch", "train_loss", "val_loss", "lr"]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_history)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "device": str(device),
        "primary_seed": int(primary_seed),
        "seeds": seeds,
        "epochs_max": int(epochs),
        "patience": int(args.patience),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "total_time_s": total_time_s,
        "dataset": dataset_stats,
        "runs": runs,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Saved history -> {history_path} ({len(all_history)} rows)")
    print(f"Saved summary -> {summary_path} (total={total_time_s:.1f}s)")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
