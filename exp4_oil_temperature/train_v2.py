"""实验四改进版：单向 Encoder-Decoder GRU + 热状态基线分支。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "学生包"
OUT_DIR = ROOT / "outputs"
SEED = 42
PAST = 72
FUTURE = 96
SEQ = PAST + FUTURE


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
    out[:, window - 1 :] = (
        csum[:, window - 1 :]
        - np.concatenate([np.zeros((arr.shape[0], 1), dtype=arr.dtype), csum[:, :-window]], axis=1)
    ) / window
    return out


def causal_ema(arr: np.ndarray, tau: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-1.0 / tau)
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    for t in range(1, arr.shape[1]):
        out[:, t] = alpha * arr[:, t] + (1.0 - alpha) * out[:, t - 1]
    return out


def time_features(n: int) -> np.ndarray:
    is_future = np.zeros((n, SEQ, 1), dtype=np.float32)
    is_future[:, PAST:] = 1.0
    relative_time = np.linspace(-71 / 95, 96 / 95, SEQ, dtype=np.float32)
    relative_time = np.broadcast_to(relative_time[None, :, None], (n, SEQ, 1)).copy()
    horizon = np.zeros((n, SEQ, 1), dtype=np.float32)
    horizon[:, PAST:, 0] = np.arange(1, FUTURE + 1, dtype=np.float32) / FUTURE
    return np.concatenate([is_future, relative_time, horizon], axis=-1)


def build_features(x: np.ndarray, feature_set: str) -> np.ndarray:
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
    if feature_set in {"ema", "full", "thermal"}:
        eff1 = load + dist
        eff2 = load * (1.0 + dist)
        heat1 = eff1 ** 2
        heat2 = eff2 ** 2
        load_sq = load ** 2
        load_dist = load * dist
        load_cool = load * cool
        aux_mode = aux * mode
        cool_mode = cool * mode
        feats.extend(
            [
                eff1,
                eff2,
                heat1,
                heat2,
                load_sq,
                load_cool,
                cool_mode,
            ]
        )
        for tau in (2, 4, 8, 16, 32, 64):
            feats.extend(
                [
                    causal_ema(load, tau),
                    causal_ema(cool, tau),
                    causal_ema(temp, tau),
                    causal_ema(aux, tau),
                    causal_ema(mode, tau),
                ]
            )
        if feature_set == "thermal":
            # 温升取决于历史热量的累积，对非线性热量项做多尺度指数衰减。
            for tau in (4, 8, 16, 32, 64):
                feats.extend(
                    [
                        causal_ema(heat1, tau),
                        causal_ema(heat2, tau),
                        causal_ema(load_sq, tau),
                        causal_ema(load_dist, tau),
                        causal_ema(load_cool, tau),
                        causal_ema(aux_mode, tau),
                        causal_ema(cool_mode, tau),
                    ]
                )
    stacked = np.stack(feats, axis=-1).astype(np.float32)
    if feature_set in {"full", "thermal"}:
        stacked = np.concatenate([stacked, time_features(x.shape[0])], axis=-1)
    return stacked


class BiGRUNet(nn.Module):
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
        return self.head(h[:, PAST:, :]).squeeze(-1)


class BiGRULevelShapeNet(nn.Module):
    """Predict the curve level and its centered 96-step shape separately."""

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
        self.shape_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.level_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h, _ = self.gru(h)
        future_h = h[:, PAST:, :]
        raw_shape = self.shape_head(future_h).squeeze(-1)
        shape = raw_shape - raw_shape.mean(dim=1, keepdim=True)
        level_features = torch.cat([h[:, PAST - 1, :], future_h.mean(dim=1)], dim=-1)
        level = self.level_head(level_features)
        return shape + level


class TCNResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TCNNet(nn.Module):
    """TCN with a receptive field covering the complete 168-step plan."""

    def __init__(self, in_dim: int, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[TCNResidualBlock(hidden, dilation, dropout) for dilation in (1, 2, 4, 8, 16, 32, 64)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x).transpose(1, 2)
        h = self.blocks(h).transpose(1, 2)
        return self.head(h[:, PAST:, :]).squeeze(-1)


class TransformerNet(nn.Module):
    """A compact full-attention model used mainly for ensemble diversity."""

    def __init__(self, in_dim: int, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        if hidden % 4 != 0:
            raise ValueError("Transformer hidden size must be divisible by 4")
        self.input_proj = nn.Linear(in_dim, hidden)
        self.position = nn.Parameter(torch.zeros(1, SEQ, hidden))
        nn.init.normal_(self.position, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3, norm=nn.LayerNorm(hidden))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.position
        h = self.encoder(h)
        return self.head(h[:, PAST:, :]).squeeze(-1)


class EncoderDecoderGRU(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_baseline: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.num_layers = num_layers
        self.use_baseline = use_baseline
        self.base_from_future = True
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.encoder = nn.GRU(
            hidden,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.GRU(
            hidden,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dyn_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        base_in = hidden * 2 if self.base_from_future else hidden
        self.base_head = nn.Sequential(
            nn.Linear(base_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        _, hidden = self.encoder(h[:, :PAST])
        dec_out, _ = self.decoder(h[:, PAST:], hidden)
        context = hidden[-1]
        context_seq = context.unsqueeze(1).expand(-1, FUTURE, -1)
        dyn = self.dyn_head(torch.cat([dec_out, context_seq], dim=-1)).squeeze(-1)
        if self.use_baseline:
            if self.base_from_future:
                future_summary = h[:, PAST:].mean(dim=1)
                base = self.base_head(torch.cat([context, future_summary], dim=-1))
            else:
                base = self.base_head(context)
            return dyn + base
        return dyn


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=(0, 1), keepdims=True)
    std = x.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def make_split(
    n: int, val_ratio: float, seed: int, fold: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    # 与 v1 保持同一划分，便于直接对比验证 MAE；不改动全局训练随机种子
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_ratio)
    start = fold * n_val
    stop = start + n_val
    if fold < 0 or stop > n:
        raise ValueError(f"invalid validation fold {fold}; fold size={n_val}, n={n}")
    val_idx = idx[start:stop]
    tr_idx = np.concatenate([idx[:start], idx[stop:]])
    return tr_idx, val_idx


@torch.no_grad()
def predict_array(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
    batch_size: int,
    y_mean: float,
    y_std: float,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=False)
    outs = []
    for (xb,) in loader:
        xb = xb.to(device, non_blocking=True)
        outs.append(model(xb).float().cpu().numpy())
    pred = np.concatenate(outs, axis=0) * y_std + y_mean
    return pred.astype(np.float32)


def combined_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta_weight: float,
    mean_weight: float = 0.0,
) -> torch.Tensor:
    level = torch.mean(torch.abs(pred - target))
    loss = level
    if delta_weight > 0:
        delta = torch.mean(torch.abs((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])))
        loss = loss + delta_weight * delta
    if mean_weight > 0:
        mean_loss = torch.mean(torch.abs(pred.mean(dim=1) - target.mean(dim=1)))
        loss = loss + mean_weight * mean_loss
    return loss


def train_one(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    run_dir = OUT_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.run_name}] device={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_x = np.load(DATA_DIR / "train_x.npy")
    train_y = np.load(DATA_DIR / "train_y.npy")
    test_x = np.load(DATA_DIR / "test_x.npy")

    feat_train = build_features(train_x, args.feature_set)
    feat_test = build_features(test_x, args.feature_set)
    tr_idx, val_idx = make_split(feat_train.shape[0], args.val_ratio, SEED, args.val_fold)
    set_seed(args.seed)

    x_mean, x_std = standardize_fit(feat_train[tr_idx])
    feat_train = (feat_train - x_mean) / x_std
    feat_test = (feat_test - x_mean) / x_std

    y_mean = float(train_y[tr_idx].mean())
    y_std = float(train_y[tr_idx].std()) or 1.0
    y_norm = ((train_y - y_mean) / y_std).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(feat_train[tr_idx]), torch.from_numpy(y_norm[tr_idx])),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    val_x = feat_train[val_idx]
    val_y = train_y[val_idx]

    if args.arch == "bidir":
        model = BiGRUNet(
            in_dim=feat_train.shape[-1],
            hidden=args.hidden,
            dropout=args.dropout,
        ).to(device)
    elif args.arch == "bidir_ls":
        model = BiGRULevelShapeNet(
            in_dim=feat_train.shape[-1],
            hidden=args.hidden,
            dropout=args.dropout,
        ).to(device)
    elif args.arch == "tcn":
        model = TCNNet(
            in_dim=feat_train.shape[-1],
            hidden=args.hidden,
            dropout=args.dropout,
        ).to(device)
    elif args.arch == "transformer":
        model = TransformerNet(
            in_dim=feat_train.shape[-1],
            hidden=args.hidden,
            dropout=args.dropout,
        ).to(device)
    else:
        model = EncoderDecoderGRU(
            in_dim=feat_train.shape[-1],
            hidden=args.hidden,
            num_layers=args.num_layers,
            dropout=args.dropout,
            use_baseline=args.use_baseline,
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_mae = float("inf")
    best_path = run_dir / "best_model.pt"
    wait = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(xb)
                loss = combined_loss(pred, yb, args.delta_weight, args.mean_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.item()))

        val_pred = predict_array(model, val_x, device, args.batch_size, y_mean, y_std)
        val_mae = float(mean_absolute_error(val_y.ravel(), val_pred.ravel()))
        train_loss = float(np.mean(losses))
        lr_now = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_mae": val_mae, "lr": lr_now})
        print(f"[{args.run_name}] epoch {epoch:02d}  train={train_loss:.4f}  val_MAE={val_mae:.4f}  lr={lr_now:.2e}")
        scheduler.step(val_mae)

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
                    "in_dim": int(feat_train.shape[-1]),
                    "hidden": args.hidden,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                    "use_baseline": args.use_baseline,
                    "feature_set": args.feature_set,
                    "arch": args.arch,
                    "val_mae": best_mae,
                    "seed": args.seed,
                    "val_fold": args.val_fold,
                },
                best_path,
            )
            np.save(run_dir / "val_pred.npy", val_pred)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"[{args.run_name}] early stop at epoch {epoch}, best val MAE={best_mae:.4f}")
                break

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    val_pred = predict_array(model, val_x, device, args.batch_size, y_mean, y_std)
    train_pred = predict_array(model, feat_train[tr_idx], device, args.batch_size, y_mean, y_std)
    train_mae = float(mean_absolute_error(train_y[tr_idx].ravel(), train_pred.ravel()))
    test_pred = predict_array(model, feat_test, device, args.batch_size, y_mean, y_std)
    np.save(run_dir / "val_pred.npy", val_pred)
    np.save(run_dir / "test_pred.npy", test_pred)
    np.save(run_dir / "val_idx.npy", val_idx)

    metrics = {
        "run_name": args.run_name,
        "arch": args.arch,
        "feature_set": args.feature_set,
        "use_baseline": args.use_baseline,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "delta_weight": args.delta_weight,
        "mean_weight": args.mean_weight,
        "seed": args.seed,
        "val_fold": args.val_fold,
        "train_mae": train_mae,
        "best_val_mae": best_mae,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.run_name}] train MAE={train_mae:.4f}  best val MAE={best_mae:.4f}")
    return metrics


def write_submission(pred: np.ndarray, path: Path) -> None:
    if not np.isfinite(pred).all():
        raise RuntimeError("预测结果含有非有限数值")
    sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    value_cols = [c for c in sub.columns if c != "sample_id"]
    sub[value_cols] = pred
    sub.to_csv(path, index=False, encoding="utf-8")
    print(f"saved {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", type=str, default="encdec_base")
    parser.add_argument(
        "--arch",
        choices=["encdec", "bidir", "bidir_ls", "tcn", "transformer"],
        default="encdec",
    )
    parser.add_argument(
        "--feature-set", choices=["base", "ema", "full", "thermal"], default="base"
    )
    parser.add_argument("--use-baseline", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--delta-weight", type=float, default=0.0)
    parser.add_argument("--mean-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fold", type=int, default=0)
    parser.add_argument("--write-submission", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_one(args)
    if args.write_submission:
        pred = np.load(OUT_DIR / args.run_name / "test_pred.npy")
        write_submission(pred, ROOT / "submission.csv")
        write_submission(pred, ROOT / f"submission_{args.run_name}.csv")
    print(json.dumps({k: metrics[k] for k in metrics if k != "history"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
