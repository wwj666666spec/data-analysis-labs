"""实验四：根据调度计划预测变压器未来 96 小时油温。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "学生包"
OUT_DIR = ROOT / "outputs"
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_mode(mode_cmd: np.ndarray) -> np.ndarray:
    mode = np.empty_like(mode_cmd)
    mode[:, 0] = mode_cmd[:, 0]
    for t in range(1, mode_cmd.shape[1]):
        mode[:, t] = np.where(mode_cmd[:, t] == 0, mode[:, t - 1], mode_cmd[:, t])
    return mode


def causal_rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    csum = np.cumsum(arr, axis=1)
    out = np.empty_like(arr)
    idx = np.arange(1, window)
    out[:, : window - 1] = csum[:, : window - 1] / idx
    out[:, window - 1 :] = (csum[:, window - 1 :] - np.concatenate(
        [np.zeros((arr.shape[0], 1), dtype=arr.dtype), csum[:, :-window]], axis=1
    )) / window
    return out


def build_features(x: np.ndarray) -> np.ndarray:
    load, cool, dist, temp, mode_cmd, aux = [x[:, :, i] for i in range(6)]
    mode = decode_mode(mode_cmd)
    feats = [
        load,
        cool,
        dist,
        temp,
        mode_cmd,
        aux,
        mode,
        causal_rolling_mean(load, 8),
        causal_rolling_mean(load, 24),
        causal_rolling_mean(aux, 12),
        causal_rolling_mean(aux, 24),
        causal_rolling_mean(temp, 8),
        causal_rolling_mean(cool, 12),
        load * mode,
        aux * mode,
    ]
    return np.stack(feats, axis=-1).astype(np.float32)


class OilTempNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            hidden,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h, _ = self.gru(h)
        y = self.head(h[:, 72:, :]).squeeze(-1)
        return y


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=(0, 1), keepdims=True)
    std = x.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def ridge_baseline(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> float:
    def flatten_future(feat: np.ndarray) -> np.ndarray:
        # 用未来 96 步特征 + 过去 72 步均值，做线性基线
        future = feat[:, 72:, :].reshape(feat.shape[0], -1)
        past = feat[:, :72, :].mean(axis=1)
        return np.concatenate([future, past], axis=1)

    model = Ridge(alpha=10.0)
    model.fit(flatten_future(x_train), y_train)
    pred = model.predict(flatten_future(x_val))
    return float(mean_absolute_error(y_val.ravel(), pred.ravel()))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, y_mean: float, y_std: float) -> float:
    model.eval()
    preds, trues = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        pred = model(xb).cpu().numpy() * y_std + y_mean
        preds.append(pred)
        trues.append(yb.numpy() * y_std + y_mean)
    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    return float(mean_absolute_error(true.ravel(), pred.ravel()))


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, device: torch.device, batch_size: int, y_mean: float, y_std: float) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    outs = []
    for (xb,) in loader:
        xb = xb.to(device, non_blocking=True)
        outs.append(model(xb).cpu().numpy())
    pred = np.concatenate(outs, axis=0) * y_std + y_mean
    return pred.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    if device.type == "cuda":
        print(f"gpu = {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    train_x = np.load(DATA_DIR / "train_x.npy")
    train_y = np.load(DATA_DIR / "train_y.npy")
    test_x = np.load(DATA_DIR / "test_x.npy")
    print("train_x", train_x.shape, "train_y", train_y.shape, "test_x", test_x.shape)

    feat_train = build_features(train_x)
    feat_test = build_features(test_x)
    n = feat_train.shape[0]
    idx = np.random.permutation(n)
    n_val = int(n * args.val_ratio)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    x_mean, x_std = standardize_fit(feat_train[tr_idx])
    feat_train = (feat_train - x_mean) / x_std
    feat_test = (feat_test - x_mean) / x_std

    y_mean = float(train_y[tr_idx].mean())
    y_std = float(train_y[tr_idx].std())
    y_std = y_std if y_std > 1e-6 else 1.0
    y_norm = (train_y - y_mean) / y_std

    ridge_mae = ridge_baseline(
        feat_train[tr_idx], train_y[tr_idx], feat_train[val_idx], train_y[val_idx]
    )
    print(f"ridge val MAE = {ridge_mae:.4f}")

    train_ds = TensorDataset(
        torch.from_numpy(feat_train[tr_idx]),
        torch.from_numpy(y_norm[tr_idx].astype(np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(feat_train[val_idx]),
        torch.from_numpy(y_norm[val_idx].astype(np.float32)),
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda"
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, pin_memory=device.type == "cuda"
    )

    model = OilTempNet(in_dim=feat_train.shape[-1], hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.L1Loss()

    best_mae = float("inf")
    best_path = OUT_DIR / "best_model.pt"
    wait = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(xb)
                loss = criterion(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))
            pbar.set_postfix(loss=f"{np.mean(losses):.4f}")
        scheduler.step()

        val_mae = evaluate(model, val_loader, device, y_mean, y_std)
        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_l1": train_loss, "val_mae": val_mae})
        print(f"epoch {epoch:02d}  train_l1={train_loss:.4f}  val_MAE={val_mae:.4f}")

        if val_mae < best_mae - 1e-4:
            best_mae = val_mae
            wait = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "in_dim": feat_train.shape[-1],
                    "hidden": args.hidden,
                    "val_mae": best_mae,
                },
                best_path,
            )
        else:
            wait += 1
            if wait >= args.patience:
                print(f"early stop at epoch {epoch}, best val MAE = {best_mae:.4f}")
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_pred = predict(model, feat_test, device, args.batch_size, y_mean, y_std)
    if not np.isfinite(test_pred).all():
        raise RuntimeError("预测结果含有非有限数值")

    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    value_cols = [c for c in sub.columns if c != "sample_id"]
    sub[value_cols] = test_pred
    sub_path = ROOT / "submission.csv"
    sub.to_csv(sub_path, index=False, encoding="utf-8")

    metrics = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "ridge_val_mae": ridge_mae,
        "best_val_mae": best_mae,
        "y_mean": y_mean,
        "y_std": y_std,
        "history": history,
        "submission": str(sub_path),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best val MAE = {best_mae:.4f}")
    print(f"saved {sub_path}")


if __name__ == "__main__":
    main()
