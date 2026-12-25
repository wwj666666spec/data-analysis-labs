"""Generate figures and verified numbers for the experiment-4 report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from train_v2 import DATA_DIR, decode_mode, make_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = ROOT / "report_figures"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def mae(y, p):
    return float(mean_absolute_error(y.ravel(), p.ravel()))


def main() -> None:
    train_x = np.load(DATA_DIR / "train_x.npy")
    train_y = np.load(DATA_DIR / "train_y.npy")
    test_x = np.load(DATA_DIR / "test_x.npy")
    tr, val = make_split(len(train_y), 0.1, 42, 0)
    yv = train_y[val]

    mode = decode_mode(train_x[:, :, 4])
    stats = {
        "train_n": int(train_x.shape[0]),
        "test_n": int(test_x.shape[0]),
        "y_min": float(train_y.min()),
        "y_max": float(train_y.max()),
        "y_mean": float(train_y.mean()),
        "y_std": float(train_y.std()),
        "y_step_mae": float(np.mean(np.abs(np.diff(train_y, axis=1)))),
        "y_lag1": float(np.corrcoef(train_y[:, :-1].ravel(), train_y[:, 1:].ravel())[0, 1]),
        "mode_high_frac": float((mode == 1).mean()),
        "val_n": int(len(val)),
        "train_split_n": int(len(tr)),
    }

    names = ["负荷", "冷却", "扰动", "环温", "模式指令", "辅热"]
    aligned = train_x[:, 72:, :]
    stats["aligned_corr"] = {
        names[i]: float(np.corrcoef(aligned[:, :, i].ravel(), train_y.ravel())[0, 1])
        for i in range(6)
    }
    stats["aligned_corr"]["还原后模式"] = float(
        np.corrcoef(mode[:, 72:].ravel(), train_y.ravel())[0, 1]
    )

    lag_corr = {}
    for lag in range(0, 25):
        xs = train_x[:, 72 - lag : 168 - lag, 0]
        lag_corr[str(lag)] = float(np.corrcoef(xs.ravel(), train_y.ravel())[0, 1])
    stats["load_lag_corr"] = lag_corr

    # rolling / ema correlations on aligned horizon
    def causal_ema(arr, tau):
        alpha = 1.0 - np.exp(-1.0 / tau)
        out = np.empty_like(arr)
        out[:, 0] = arr[:, 0]
        for t in range(1, arr.shape[1]):
            out[:, t] = alpha * arr[:, t] + (1.0 - alpha) * out[:, t - 1]
        return out

    load = train_x[:, :, 0]
    stats["load_ema_corr"] = {
        str(tau): float(np.corrcoef(causal_ema(load, tau)[:, 72:].ravel(), train_y.ravel())[0, 1])
        for tau in (2, 4, 8, 16, 24, 32, 64)
    }

    val_map = {
        "v1": np.load(OUT / "v1_val_pred.npy"),
        "encdec": np.load(OUT / "encdec" / "val_pred.npy"),
        "encdec_base": np.load(OUT / "encdec_base" / "val_pred.npy"),
        "encdec_ema": np.load(OUT / "encdec_ema" / "val_pred.npy"),
        "full256": np.load(OUT / "full256" / "val_pred.npy"),
        "bidir_ema": np.load(OUT / "bidir_ema" / "val_pred.npy"),
        "bidir_ema_s7": np.load(OUT / "bidir_ema_s7" / "val_pred.npy"),
        "encdec_ema_s7": np.load(OUT / "encdec_ema_s7" / "val_pred.npy"),
        "encdec_ema_s13": np.load(OUT / "encdec_ema_s13" / "val_pred.npy"),
        "bidir_thermal_s21": np.load(OUT / "bidir_thermal_s21" / "val_pred.npy"),
        "tcn_thermal_s31": np.load(OUT / "tcn_thermal_s31" / "val_pred.npy"),
        "bidir_levelshape_s19": np.load(OUT / "bidir_levelshape_s19" / "val_pred.npy"),
        "transformer_thermal_s23": np.load(OUT / "transformer_thermal_s23" / "val_pred.npy"),
    }
    stats["fold0_mae"] = {k: mae(yv, v) for k, v in val_map.items()}

    # residual diagnostics on best single fold0 model
    best_single = val_map["bidir_ema_s7"]
    err = best_single - yv
    bias = err.mean(axis=1, keepdims=True)
    stats["bidir_ema_s7_nobias_mae"] = mae(yv, best_single - bias)
    stats["bidir_ema_s7_bias_std"] = float(bias.std())
    stats["bidir_ema_s7_resid_lag1"] = float(
        np.corrcoef(err[:, :-1].ravel(), err[:, 1:].ravel())[0, 1]
    )
    stats["horizon_mae_bidir_ema_s7"] = [
        float(np.mean(np.abs(err[:, j]))) for j in range(96)
    ]

    ensembles = {
        "v1": val_map["v1"],
        "ema_ens_06335": np.mean(
            [
                val_map["v1"],
                val_map["bidir_ema"],
                val_map["bidir_ema_s7"],
                val_map["encdec_ema_s7"],
                val_map["full256"],
            ],
            axis=0,
        ),
        "thermal_ens": np.mean(
            [
                val_map["encdec_base"],
                val_map["encdec_ema_s7"],
                val_map["bidir_ema"],
                val_map["bidir_ema_s7"],
                val_map["full256"],
                val_map["bidir_thermal_s21"],
            ],
            axis=0,
        ),
        "tcn_ens": np.mean(
            [
                val_map["encdec_base"],
                val_map["encdec_ema_s7"],
                val_map["bidir_ema_s7"],
                val_map["bidir_thermal_s21"],
                val_map["tcn_thermal_s31"],
            ],
            axis=0,
        ),
    }
    stats["ensemble_mae"] = {k: mae(yv, v) for k, v in ensembles.items()}
    stats["horizon_mae_tcn_ens"] = [
        float(np.mean(np.abs(ensembles["tcn_ens"][:, j] - yv[:, j]))) for j in range(96)
    ]

    # submission checks
    sub = pd.read_csv(ROOT / "submission.csv")
    blend = pd.read_csv(ROOT / "submission_fulltrain_blend.csv")
    stats["submission_shape"] = list(sub.shape)
    stats["submission_equals_blend"] = bool(
        np.allclose(
            sub.drop(columns=["sample_id"]).to_numpy(),
            blend.drop(columns=["sample_id"]).to_numpy(),
        )
    )
    vals = sub.drop(columns=["sample_id"]).to_numpy()
    stats["submission_min"] = float(vals.min())
    stats["submission_max"] = float(vals.max())
    stats["submission_mean"] = float(vals.mean())
    stats["submission_finite"] = bool(np.isfinite(vals).all())

    # figures
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = list(stats["aligned_corr"].keys())
    values = [stats["aligned_corr"][k] for k in labels]
    colors = ["#4C78A8"] * 6 + ["#E45756"]
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("与未来油温的相关系数")
    ax.set_title("未来时段输入变量与油温的线性相关")
    ax.axhline(0, color="black", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_feature_corr.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lags = list(range(0, 25))
    ax.plot(lags, [lag_corr[str(i)] for i in lags], marker="o", label="瞬时负荷")
    ax.set_xlabel("负荷相对油温的滞后小时数")
    ax.set_ylabel("相关系数")
    ax.set_title("负荷对油温的滞后相关")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_load_lag.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    version_names = [
        "Ridge",
        "双向GRU\n基线",
        "EncDec",
        "EncDec\n+基线",
        "EncDec\n+EMA",
        "双向GRU\n+EMA",
        "双向GRU\n+热特征",
        "TCN\n+热特征",
        "五模型\n集成",
        "热特征\n集成",
        "TCN\n集成",
    ]
    version_mae = [
        1.7703,
        stats["fold0_mae"]["v1"],
        stats["fold0_mae"]["encdec"],
        stats["fold0_mae"]["encdec_base"],
        stats["fold0_mae"]["encdec_ema"],
        stats["fold0_mae"]["bidir_ema_s7"],
        stats["fold0_mae"]["bidir_thermal_s21"],
        stats["fold0_mae"]["tcn_thermal_s31"],
        stats["ensemble_mae"]["ema_ens_06335"],
        stats["ensemble_mae"]["thermal_ens"],
        stats["ensemble_mae"]["tcn_ens"],
    ]
    ax.bar(version_names, version_mae, color="#4C78A8")
    ax.set_ylabel("验证集 MAE")
    ax.set_title("固定验证折上的版本对比")
    ax.set_ylim(0.60, 1.85)
    for i, v in enumerate(version_mae):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_version_mae.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    hours = np.arange(1, 97)
    ax.plot(hours, stats["horizon_mae_bidir_ema_s7"], label="双向GRU+EMA，seed=7")
    ax.plot(hours, stats["horizon_mae_tcn_ens"], label="TCN集成")
    ax.set_xlabel("未来小时")
    ax.set_ylabel("验证集 MAE")
    ax.set_title("不同预测步长上的误差")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_horizon_mae.png", dpi=160)
    plt.close()

    # pick a validation curve with typical error
    sample_mae = np.mean(np.abs(ensembles["tcn_ens"] - yv), axis=1)
    sid = int(np.argsort(sample_mae)[len(sample_mae) // 2])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(hours, yv[sid], label="真实油温", linewidth=2)
    ax.plot(hours, ensembles["tcn_ens"][sid], label="集成预测", linewidth=2)
    ax.set_xlabel("未来小时")
    ax.set_ylabel("仿真油温")
    ax.set_title("验证集中一条中位误差样本")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_sample_curve.png", dpi=160)
    plt.close()

    # training curve of v1
    v1 = json.loads((OUT / "metrics_v1.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ep = [h["epoch"] for h in v1["history"]]
    ax.plot(ep, [h["val_mae"] for h in v1["history"]], label="验证 MAE")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE")
    ax.set_title("基线双向 GRU 的验证误差曲线")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_v1_curve.png", dpi=160)
    plt.close()

    (FIG / "report_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: stats[k] for k in stats if k not in {"horizon_mae_bidir_ema_s7", "horizon_mae_tcn_ens", "load_lag_corr"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
