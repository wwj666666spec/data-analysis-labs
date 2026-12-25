"""第四版：保持平方根倒数权重，只加强训练增强。

在翻转和随机裁剪之外增加：
- 亮度、对比度、饱和度各乘以 U(0.8, 1.2)
- 以 0.25 的概率擦掉约占画面 2%–12% 的一块

网络、权重、划分、种子和第三版相同。验证时不做增强。
"""

import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import baseline_v1 as v1
from baseline_v3 import class_weights

OUT = v1.ROOT / "results" / "baseline_v4.json"


def color_jitter(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32)
    x *= random.uniform(0.8, 1.2)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * random.uniform(0.8, 1.2) + mean
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * random.uniform(0.8, 1.2)
    return np.clip(x, 0, 255).astype(np.uint8)


def random_erase(img: np.ndarray) -> np.ndarray:
    if random.random() > 0.25:
        return img
    height, width, _ = img.shape
    target = random.uniform(0.02, 0.12) * height * width
    aspect = random.uniform(0.3, 1 / 0.3)
    box_h = max(1, min(height, int(round((target * aspect) ** 0.5))))
    box_w = max(1, min(width, int(round((target / aspect) ** 0.5))))
    top = random.randint(0, height - box_h)
    left = random.randint(0, width - box_w)
    erased = img.copy()
    erased[top : top + box_h, left : left + box_w] = random.randint(0, 255)
    return erased


class StrongerImageSet(Dataset):
    def __init__(self, images, labels, mean, std, train: bool):
        self.images = images
        self.labels = labels
        self.mean = mean
        self.std = std
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        img = self.images[index]
        if self.train:
            img = img.copy()
            if random.random() < 0.5:
                img = img[:, ::-1, :]
            padded = np.pad(img, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            top = random.randint(0, 8)
            left = random.randint(0, 8)
            img = padded[top : top + 32, left : left + 32]
            img = color_jitter(img)
            img = random_erase(img)
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - self.mean[:, None, None]) / self.std[:, None, None]
        return tensor, int(self.labels[index])


def train_one_fold(images, labels, val_idx, fold_id: int):
    v1.set_seed(v1.SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    mean, std = v1.channel_mean_std(images[train_idx])
    weights = class_weights(labels[train_idx])

    train_set = StrongerImageSet(images[train_idx], labels[train_idx], mean, std, train=True)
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
            }
    best["curve"] = curve
    best["n_train"] = int(len(train_idx))
    best["n_val"] = int(len(val_idx))
    return best


def main():
    torch.set_num_threads(4)
    images, labels = v1.load_train()
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    v3_summary = json.loads((v1.ROOT / "results" / "baseline_v3.json").read_text())
    fold_results = []
    for fold_id, val_idx in enumerate(folds):
        result = train_one_fold(images, labels, val_idx, fold_id)
        fold_results.append(result)
        print(
            f"fold {fold_id}: best epoch {result['epoch']:2d}  "
            f"val Macro-F1 {result['val_macro_f1']:.3f}  "
            f"train Macro-F1 {result['train_macro_f1']:.3f}",
            flush=True,
        )

    macros = np.array([r["val_macro_f1"] for r in fold_results])
    per_class = np.array([r["per_class_f1"] for r in fold_results])
    mean_per_class = per_class.mean(axis=0)
    summary = {
        "name": "baseline_v4",
        "idea": "平方根倒数权重不变，训练时增加颜色抖动和随机擦除",
        "change_from_v3": "color jitter U(0.8,1.2) on brightness/contrast/saturation, random erase p=0.25",
        "protocol": v3_summary["protocol"],
        "fold_macro_f1": [round(float(v), 4) for v in macros],
        "mean_macro_f1": round(float(macros.mean()), 4),
        "std_macro_f1": round(float(macros.std(ddof=1)), 4),
        "mean_train_macro_f1": round(
            float(np.mean([r["train_macro_f1"] for r in fold_results])), 4
        ),
        "per_class_f1_mean": [round(float(v), 4) for v in mean_per_class],
        "per_class_f1_std": [round(float(v), 4) for v in per_class.std(axis=0, ddof=1)],
        "v3_mean_macro_f1": v3_summary["mean_macro_f1"],
        "v3_per_class_f1": v3_summary["per_class_f1_mean"],
        "v3_mean_train_macro_f1": v3_summary["mean_train_macro_f1"],
        "class_names": v1.CLASS_NAMES,
        "folds": [
            {
                "fold": i,
                "best_epoch": r["epoch"],
                "val_macro_f1": round(r["val_macro_f1"], 4),
                "train_macro_f1": round(r["train_macro_f1"], 4),
                "per_class_f1": [round(v, 4) for v in r["per_class_f1"]],
                "support": r["support"],
                "curve": [round(v, 4) for v in r["curve"]],
            }
            for i, r in enumerate(fold_results)
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"v4 mean val Macro-F1 {summary['mean_macro_f1']:.3f} "
        f"± {summary['std_macro_f1']:.3f}   "
        f"v3 {v3_summary['mean_macro_f1']:.3f}   "
        f"train {summary['mean_train_macro_f1']:.3f} (v3 {v3_summary['mean_train_macro_f1']:.3f})",
        flush=True,
    )
    for name, score, old in zip(v1.CLASS_NAMES, mean_per_class, v3_summary["per_class_f1_mean"]):
        print(f"  {name:4}  v4 {score:.3f}   v3 {old:.3f}   delta {score - old:+.3f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
