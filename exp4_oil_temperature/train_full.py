"""Retrain selected models on all labelled samples for final test inference."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_v2 import (
    BiGRUNet,
    DATA_DIR,
    OUT_DIR,
    TCNNet,
    build_features,
    predict_array,
    set_seed,
    standardize_fit,
)


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.mul_(decay).add_(param, alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--arch", choices=["bidir", "tcn"], required=True)
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    run_dir = OUT_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.run_name}] device={device}", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_x = np.load(DATA_DIR / "train_x.npy")
    train_y = np.load(DATA_DIR / "train_y.npy")
    test_x = np.load(DATA_DIR / "test_x.npy")
    feat_train = build_features(train_x, "thermal")
    feat_test = build_features(test_x, "thermal")
    x_mean, x_std = standardize_fit(feat_train)
    feat_train = (feat_train - x_mean) / x_std
    feat_test = (feat_test - x_mean) / x_std
    y_mean = float(train_y.mean())
    y_std = float(train_y.std())
    y_norm = ((train_y - y_mean) / y_std).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(feat_train), torch.from_numpy(y_norm)),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    if args.arch == "bidir":
        model = BiGRUNet(feat_train.shape[-1], args.hidden, args.dropout).to(device)
    else:
        model = TCNNet(feat_train.shape[-1], args.hidden, args.dropout).to(device)
    ema_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    milestones = sorted({int(args.epochs * p) for p in (0.42, 0.67, 0.85)})
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.L1Loss()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, args.ema_decay)
            losses.append(float(loss.item()))
        scheduler.step()
        train_l1 = float(np.mean(losses) * y_std)
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_l1": train_l1, "lr": lr_now})
        print(
            f"[{args.run_name}] epoch {epoch:02d}/{args.epochs} "
            f"train_L1={train_l1:.4f} lr={lr_now:.2e}",
            flush=True,
        )

    test_pred = predict_array(
        ema_model, feat_test, device, args.batch_size, y_mean, y_std
    )
    if not np.isfinite(test_pred).all():
        raise RuntimeError("non-finite full-data prediction")
    np.save(run_dir / "test_pred.npy", test_pred)
    torch.save(
        {
            "model": ema_model.state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "arch": args.arch,
            "feature_set": "thermal",
            "hidden": args.hidden,
            "dropout": args.dropout,
            "seed": args.seed,
            "ema_decay": args.ema_decay,
        },
        run_dir / "ema_model.pt",
    )
    metrics = {
        **vars(args),
        "milestones": milestones,
        "history": history,
        "prediction_min": float(test_pred.min()),
        "prediction_max": float(test_pred.max()),
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{args.run_name}] saved full-data test prediction", flush=True)


if __name__ == "__main__":
    main()
