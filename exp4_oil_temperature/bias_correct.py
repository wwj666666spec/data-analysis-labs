"""用训练集残差学习每条曲线的整体偏移，并评估校正效果。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from train_v2 import (
    DATA_DIR,
    OUT_DIR,
    EncoderDecoderGRU,
    build_features,
    causal_ema,
    decode_mode,
    make_split,
    predict_array,
)


def load_run_predictions(run_name: str, split: str) -> np.ndarray:
    path = OUT_DIR / run_name / f"{split}_pred.npy"
    if path.exists():
        return np.load(path)
    raise FileNotFoundError(path)


def predict_train(run_name: str) -> np.ndarray:
    ckpt = torch.load(OUT_DIR / run_name / "best_model.pt", map_location="cpu", weights_only=False)
    train_x = np.load(DATA_DIR / "train_x.npy")
    feat = build_features(train_x, ckpt["feature_set"])
    feat = (feat - ckpt["x_mean"]) / ckpt["x_std"]
    tr, _ = make_split(len(train_x), 0.1, 42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EncoderDecoderGRU(
        ckpt["in_dim"],
        hidden=ckpt["hidden"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt["dropout"],
        use_baseline=ckpt["use_baseline"],
    )
    # 兼容旧 checkpoint：旧基线头只接收 encoder context
    weight = ckpt["model"]["base_head.0.weight"]
    model.base_from_future = weight.shape[1] == ckpt["hidden"] * 2
    base_in = ckpt["hidden"] * 2 if model.base_from_future else ckpt["hidden"]
    model.base_head[0] = torch.nn.Linear(base_in, ckpt["hidden"])
    model.load_state_dict(ckpt["model"])
    model.to(device)
    pred = predict_array(model, feat[tr], device, 256, ckpt["y_mean"], ckpt["y_std"])
    np.save(OUT_DIR / run_name / "train_pred.npy", pred)
    return pred


def curve_features(x: np.ndarray) -> np.ndarray:
    load, cool, dist, temp, mode_cmd, aux = [x[:, :, i] for i in range(6)]
    mode = decode_mode(mode_cmd)
    parts = []
    for arr in (load, cool, dist, temp, aux, mode):
        parts.extend(
            [
                arr[:, :72].mean(1),
                arr[:, 72:].mean(1),
                arr[:, 60:72].mean(1),
                arr[:, -1],
                causal_ema(arr, 8)[:, 71],
                causal_ema(arr, 24)[:, 71],
                causal_ema(arr, 48)[:, 71],
            ]
        )
    parts.append((mode[:, :72] == 1).mean(1))
    parts.append((mode[:, 72:] == 1).mean(1))
    return np.stack(parts, axis=1).astype(np.float32)


def main() -> None:
    run_name = "encdec_ema"
    train_x = np.load(DATA_DIR / "train_x.npy")
    train_y = np.load(DATA_DIR / "train_y.npy")
    tr, val = make_split(len(train_y), 0.1, 42)

    train_pred = predict_train(run_name)
    val_pred = load_run_predictions(run_name, "val")
    test_pred = load_run_predictions(run_name, "test")

    train_bias = (train_pred - train_y[tr]).mean(axis=1)
    val_bias = (val_pred - train_y[val]).mean(axis=1)
    print(f"train bias std={train_bias.std():.4f}  val bias std={val_bias.std():.4f}")
    print(f"val MAE raw={mean_absolute_error(train_y[val].ravel(), val_pred.ravel()):.4f}")
    print(
        "val MAE oracle bias="
        f"{mean_absolute_error(train_y[val].ravel(), (val_pred - val_bias[:, None]).ravel()):.4f}"
    )

    x_tr = curve_features(train_x[tr])
    x_val = curve_features(train_x[val])
    test_x = np.load(DATA_DIR / "test_x.npy")
    x_te = curve_features(test_x)

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_val_s = scaler.transform(x_val)
    x_te_s = scaler.transform(x_te)

    results = {}
    for name, model in {
        "ridge": Ridge(alpha=3.0),
        "mlp": MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=400, random_state=42),
    }.items():
        model.fit(x_tr_s, train_bias)
        hat_val = model.predict(x_val_s)
        hat_te = model.predict(x_te_s)
        corr_val = val_pred - hat_val[:, None]
        mae = mean_absolute_error(train_y[val].ravel(), corr_val.ravel())
        corr = float(np.corrcoef(hat_val, val_bias)[0, 1])
        print(f"{name}: val MAE after bias corr={mae:.4f}  bias_corr={corr:.4f}")
        results[name] = {"val_mae": mae, "bias_corr": corr}
        np.save(OUT_DIR / run_name / f"test_pred_bias_{name}.npy", test_pred - hat_te[:, None])
        np.save(OUT_DIR / run_name / f"val_pred_bias_{name}.npy", corr_val)

    (OUT_DIR / run_name / "bias_correct.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
