"""第五版：第三版的增强和平方根权重不变，骨干换成 ImageNet 预训练的 ResNet-18。

32×32 先做和第三版一样的翻转、随机裁剪，再双线性放大到 224。
归一化用 ImageNet 的均值和方差。新的分类层学习率 1e-3，预训练层 1e-4，
避免把 ImageNet 权重一下冲掉。划分、种子、损失权重与第三版相同。
"""

import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

import baseline_v1 as v1
from baseline_v3 import class_weights

OUT = v1.ROOT / "results" / "baseline_v5.json"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PretrainedImageSet(Dataset):
    def __init__(self, images, labels, train: bool):
        self.images = images
        self.labels = labels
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
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().unsqueeze(0)
        tensor = F.interpolate(tensor, size=224, mode="bilinear", align_corners=False)
        tensor = tensor.squeeze(0) / 255.0
        tensor = (tensor - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
        return tensor, int(self.labels[index])


def build_model():
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    truths, preds = [], []
    for xb, yb in loader:
        xb = xb.to(dev)
        pred = model(xb).argmax(dim=1).cpu().numpy()
        truths.append(yb.numpy())
        preds.append(pred)
    return np.concatenate(truths), np.concatenate(preds)


def train_one_fold(images, labels, val_idx, fold_id: int, dev):
    v1.set_seed(v1.SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    weights = class_weights(labels[train_idx]).to(dev)

    train_set = PretrainedImageSet(images[train_idx], labels[train_idx], train=True)
    train_eval = PretrainedImageSet(images[train_idx], labels[train_idx], train=False)
    val_set = PretrainedImageSet(images[val_idx], labels[val_idx], train=False)
    train_loader = DataLoader(train_set, batch_size=v1.BATCH, shuffle=True)
    train_eval_loader = DataLoader(train_eval, batch_size=v1.BATCH, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=v1.BATCH, shuffle=False)

    model = build_model().to(dev)
    opt = torch.optim.Adam(
        [
            {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": BACKBONE_LR},
            {"params": model.fc.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=v1.WEIGHT_DECAY,
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best = None
    curve = []
    for epoch in range(1, v1.EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        y_true, y_pred = predict(model, val_loader, dev)
        f1s = v1.per_class_f1(y_true, y_pred)
        macro = float(np.mean(f1s))
        curve.append(macro)
        if best is None or macro > best["val_macro_f1"]:
            tr_true, tr_pred = predict(model, train_eval_loader, dev)
            best = {
                "epoch": epoch,
                "val_macro_f1": macro,
                "train_macro_f1": float(np.mean(v1.per_class_f1(tr_true, tr_pred))),
                "per_class_f1": f1s,
                "support": [int(np.sum(y_true == c)) for c in range(10)],
            }
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  fold {fold_id} epoch {epoch:02d} val Macro-F1 {macro:.3f}",
                flush=True,
            )
    best["curve"] = curve
    best["n_train"] = int(len(train_idx))
    best["n_val"] = int(len(val_idx))
    return best


def main():
    torch.set_num_threads(4)
    dev = device()
    print(f"device {dev}", flush=True)
    images, labels = v1.load_train()
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    v3_summary = json.loads((v1.ROOT / "results" / "baseline_v3.json").read_text())
    fold_results = []
    for fold_id, val_idx in enumerate(folds):
        result = train_one_fold(images, labels, val_idx, fold_id, dev)
        fold_results.append(result)
        print(
            f"fold {fold_id}: best epoch {result['epoch']:2d}  "
            f"val Macro-F1 {result['val_macro_f1']:.3f}  "
            f"train Macro-F1 {result['train_macro_f1']:.3f}",
            flush=True,
        )
        if dev.type == "mps":
            torch.mps.empty_cache()

    macros = np.array([r["val_macro_f1"] for r in fold_results])
    per_class = np.array([r["per_class_f1"] for r in fold_results])
    mean_per_class = per_class.mean(axis=0)
    summary = {
        "name": "baseline_v5",
        "idea": "第三版的平方根权重和轻量增强不变，骨干换成 ImageNet 预训练 ResNet-18",
        "change_from_v3": "SmallCNN from scratch -> ResNet18 ImageNet, images resized to 224",
        "head_lr": HEAD_LR,
        "backbone_lr": BACKBONE_LR,
        "device": str(dev),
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
        f"v5 mean val Macro-F1 {summary['mean_macro_f1']:.3f} "
        f"± {summary['std_macro_f1']:.3f}   "
        f"v3 {v3_summary['mean_macro_f1']:.3f}   "
        f"train {summary['mean_train_macro_f1']:.3f}",
        flush=True,
    )
    for name, score, old in zip(v1.CLASS_NAMES, mean_per_class, v3_summary["per_class_f1_mean"]):
        print(f"  {name:4}  v5 {score:.3f}   v3 {old:.3f}   delta {score - old:+.3f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
