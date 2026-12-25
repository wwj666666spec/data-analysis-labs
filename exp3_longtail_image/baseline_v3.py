"""第三版：类别权重改成张数倒数的平方根。

w_c 与 1/sqrt(n_c) 成正比，并归一化到按样本加权的平均为 1：
w_c = N / (sqrt(n_c) * Σ_j sqrt(n_j))。
网络、增强、划分、种子都和第二版相同。
"""

import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import baseline_v1 as v1

OUT = v1.ROOT / "results" / "baseline_v3.json"


def class_weights(train_labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(train_labels, minlength=10).astype(np.float64)
    sqrt_counts = np.sqrt(counts)
    weights = len(train_labels) / (sqrt_counts * sqrt_counts.sum())
    return torch.tensor(weights, dtype=torch.float32)


def train_one_fold(images, labels, val_idx, fold_id: int):
    v1.set_seed(v1.SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    mean, std = v1.channel_mean_std(images[train_idx])
    weights = class_weights(labels[train_idx])

    train_set = v1.ImageSet(images[train_idx], labels[train_idx], mean, std, train=True)
    train_eval = v1.ImageSet(images[train_idx], labels[train_idx], mean, std, train=False)
    val_set = v1.ImageSet(images[val_idx], labels[val_idx], mean, std, train=False)
    train_loader = DataLoader(train_set, batch_size=v1.BATCH, shuffle=True)
    train_eval_loader = DataLoader(train_eval, batch_size=v1.BATCH, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=v1.BATCH, shuffle=False)

    model = v1.SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=v1.LR, weight_decay=v1.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best = None
    curve = []
    for epoch in range(1, v1.EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        y_true, y_pred = v1.predict(model, val_loader)
        f1s = v1.per_class_f1(y_true, y_pred)
        macro = float(np.mean(f1s))
        curve.append(macro)
        if best is None or macro > best["val_macro_f1"]:
            tr_true, tr_pred = v1.predict(model, train_eval_loader)
            best = {
                "epoch": epoch,
                "val_macro_f1": macro,
                "train_macro_f1": float(np.mean(v1.per_class_f1(tr_true, tr_pred))),
                "per_class_f1": f1s,
                "support": [int(np.sum(y_true == c)) for c in range(10)],
                "class_weight": [round(float(w), 4) for w in weights],
            }
    best["curve"] = curve
    best["n_train"] = int(len(train_idx))
    best["n_val"] = int(len(val_idx))
    return best


def main():
    torch.set_num_threads(4)
    images, labels = v1.load_train()
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    v1_summary = json.loads((v1.ROOT / "results" / "baseline_v1.json").read_text())
    v2_summary = json.loads((v1.ROOT / "results" / "baseline_v2.json").read_text())
    fold_results = []
    for fold_id, val_idx in enumerate(folds):
        result = train_one_fold(images, labels, val_idx, fold_id)
        fold_results.append(result)
        print(
            f"fold {fold_id}: best epoch {result['epoch']:2d}  "
            f"val Macro-F1 {result['val_macro_f1']:.3f}  "
            f"train Macro-F1 {result['train_macro_f1']:.3f}  "
            f"weights {result['class_weight']}",
            flush=True,
        )

    macros = np.array([r["val_macro_f1"] for r in fold_results])
    per_class = np.array([r["per_class_f1"] for r in fold_results])
    mean_per_class = per_class.mean(axis=0)
    weight_mean = np.array([r["class_weight"] for r in fold_results]).mean(axis=0)
    summary = {
        "name": "baseline_v3",
        "idea": "权重与 1/sqrt(n_c) 成正比，按样本加权后的平均为 1",
        "change_from_v2": "class weight from 1/n_c to 1/sqrt(n_c)",
        "protocol": v1_summary["protocol"],
        "fold_macro_f1": [round(float(v), 4) for v in macros],
        "mean_macro_f1": round(float(macros.mean()), 4),
        "std_macro_f1": round(float(macros.std(ddof=1)), 4),
        "mean_train_macro_f1": round(
            float(np.mean([r["train_macro_f1"] for r in fold_results])), 4
        ),
        "per_class_f1_mean": [round(float(v), 4) for v in mean_per_class],
        "per_class_f1_std": [round(float(v), 4) for v in per_class.std(axis=0, ddof=1)],
        "class_weight_mean": [round(float(v), 4) for v in weight_mean],
        "v1_mean_macro_f1": v1_summary["mean_macro_f1"],
        "v1_per_class_f1": v1_summary["per_class_f1_mean"],
        "v2_mean_macro_f1": v2_summary["mean_macro_f1"],
        "v2_per_class_f1": v2_summary["per_class_f1_mean"],
        "class_names": v1.CLASS_NAMES,
        "folds": [
            {
                "fold": i,
                "best_epoch": r["epoch"],
                "val_macro_f1": round(r["val_macro_f1"], 4),
                "train_macro_f1": round(r["train_macro_f1"], 4),
                "per_class_f1": [round(v, 4) for v in r["per_class_f1"]],
                "support": r["support"],
                "class_weight": r["class_weight"],
                "curve": [round(v, 4) for v in r["curve"]],
            }
            for i, r in enumerate(fold_results)
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"v3 mean val Macro-F1 {summary['mean_macro_f1']:.3f} "
        f"± {summary['std_macro_f1']:.3f}   "
        f"v2 {v2_summary['mean_macro_f1']:.3f}   v1 {v1_summary['mean_macro_f1']:.3f}",
        flush=True,
    )
    for name, score, mid, old in zip(
        v1.CLASS_NAMES,
        mean_per_class,
        v2_summary["per_class_f1_mean"],
        v1_summary["per_class_f1_mean"],
    ):
        print(
            f"  {name:4}  v3 {score:.3f}   v2 {mid:.3f}   v1 {old:.3f}   "
            f"vs v2 {score - mid:+.3f}",
            flush=True,
        )
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
