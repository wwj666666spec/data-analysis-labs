"""第八版：微调 ConvNeXt-Tiny、ResNet-50、ResNet-18，再融合并按配额分配。

第七版只训练了线性头，OOF 配额 Macro-F1 为 0.591，和第五版的 0.589 基本持平。
这一版把预训练层也以较小学习率更新。每折保留验证 Macro-F1 最高的 epoch。
测试概率用五折模型的平均，不再单独用全部数据重训。
"""

import csv
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import baseline_v1 as v1
import baseline_v5 as v5
from baseline_v3 import class_weights
from boost_v7 import fuse, macro_f1, quota_predict

OUT = v1.ROOT / "results" / "boost_v8.json"
SUBMISSION = v1.ROOT / "submission_boost.csv"
EPOCHS = 30
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
TAUS = [0.5, 0.7, 1.0, 1.4, 2.0]


def build_model(name):
    if name == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 10)
        head = list(model.classifier.parameters())
    elif name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 10)
        head = list(model.fc.parameters())
    elif name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 10)
        head = list(model.fc.parameters())
    else:
        raise ValueError(name)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return model, backbone, head


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def collect_logits(model, loader, dev):
    model.eval()
    chunks = []
    for xb, _ in loader:
        xb = xb.to(dev)
        normal = model(xb)
        flipped = model(xb.flip(-1))
        chunks.append((0.5 * (normal + flipped)).cpu().numpy())
    return np.concatenate(chunks)


def train_one_fold(name, images, labels, val_idx, fold_id):
    v1.set_seed(v1.SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    weights = class_weights(labels[train_idx])

    train_set = v5.PretrainedImageSet(images[train_idx], labels[train_idx], train=True)
    val_set = v5.PretrainedImageSet(images[val_idx], labels[val_idx], train=False)
    train_loader = DataLoader(train_set, batch_size=v1.BATCH, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=v1.BATCH, shuffle=False)

    dev = device()
    model, backbone, head = build_model(name)
    model = model.to(dev)
    weights = weights.to(dev)
    opt = torch.optim.Adam(
        [
            {"params": backbone, "lr": BACKBONE_LR},
            {"params": head, "lr": HEAD_LR},
        ],
        weight_decay=v1.WEIGHT_DECAY,
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_macro = -1.0
    best_epoch = 0
    best_logits = None
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        logits = collect_logits(model, val_loader, dev)
        score = macro_f1(labels[val_idx], logits.argmax(axis=1))
        if score > best_macro:
            best_macro = score
            best_epoch = epoch
            best_logits = logits
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  {name} fold {fold_id} epoch {epoch:02d} val {score:.3f}", flush=True)

    model.load_state_dict(best_state)
    return best_epoch, best_logits, model


@torch.no_grad()
def test_logits(model, images):
    dummy = np.zeros(len(images), dtype=np.int64)
    loader = DataLoader(v5.PretrainedImageSet(images, dummy, train=False), batch_size=v1.BATCH, shuffle=False)
    model.eval()
    return collect_logits(model, loader, device())


def train_model(name, train_images, train_labels, test_images, folds):
    oof = np.zeros((len(train_labels), 10), dtype=np.float64)
    test = np.zeros((len(test_images), 10), dtype=np.float64)
    epochs = []
    for fold_id, val_idx in enumerate(folds):
        best_epoch, logits, model = train_one_fold(name, train_images, train_labels, val_idx, fold_id)
        oof[val_idx] = logits
        test += test_logits(model, test_images)
        epochs.append(best_epoch)
        print(
            f"{name} fold {fold_id} best epoch {best_epoch} "
            f"val {macro_f1(train_labels[val_idx], logits.argmax(1)):.3f}",
            flush=True,
        )
        del model
    test /= len(folds)
    score = macro_f1(train_labels, oof.argmax(1))
    print(f"{name} OOF argmax {score:.3f} best epochs {epochs}", flush=True)
    return oof, test, epochs, score


def load_images():
    labels_by_id = {}
    with (v1.DATA / "train.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels_by_id[row["image_id"]] = int(row["label"])
    train_ids = list(labels_by_id)
    labels = np.array([labels_by_id[i] for i in train_ids], dtype=np.int64)
    with (v1.DATA / "sample_submission.csv").open(encoding="utf-8") as f:
        test_ids = [row["image_id"] for row in csv.DictReader(f)]
    print("读取图片", flush=True)
    train_images = np.stack([v1.read_png(v1.DATA / "train" / f"{i}.png") for i in train_ids])
    test_images = np.stack([v1.read_png(v1.DATA / "test" / f"{i}.png") for i in test_ids])
    return labels, test_ids, train_images, test_images


def softmax_rows(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def main():
    torch.set_num_threads(8)
    labels, test_ids, train_images, test_images = load_images()
    counts = np.bincount(labels, minlength=10)
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    dev = device()
    print(f"device {dev}  train {len(labels)} test {len(test_ids)} epochs {EPOCHS}", flush=True)

    reports = []
    oof_probs = []
    test_probs = []
    for name in ("convnext_tiny", "resnet50", "resnet18"):
        oof_logits, test_logits_mean, epochs, score = train_model(
            name, train_images, labels, test_images, folds
        )
        reports.append(
            {
                "name": name,
                "oof_argmax_macro_f1": round(score, 4),
                "best_epochs": epochs,
                "per_class_f1": [round(v, 4) for v in v1.per_class_f1(labels, oof_logits.argmax(1))],
            }
        )
        oof_probs.append(softmax_rows(oof_logits))
        test_probs.append(softmax_rows(test_logits_mean))
        cache = v1.ROOT / "results" / "features" / f"{name}_ft.npz"
        np.savez_compressed(cache, oof_logits=oof_logits, test_logits=test_logits_mean)

    sweep = []
    best = None
    for temperature in TAUS:
        oof_proba = fuse(oof_probs, temperature)
        test_proba = fuse(test_probs, temperature)
        argmax_pred = oof_proba.argmax(axis=1)
        quota_pred = quota_predict(oof_proba, counts)
        row = {
            "temperature": temperature,
            "oof_argmax_macro_f1": round(macro_f1(labels, argmax_pred), 4),
            "oof_quota_macro_f1": round(macro_f1(labels, quota_pred), 4),
            "oof_quota_per_class_f1": [round(v, 4) for v in v1.per_class_f1(labels, quota_pred)],
        }
        sweep.append(row)
        print(
            f"tau {temperature:.1f}  argmax {row['oof_argmax_macro_f1']:.3f}  "
            f"quota {row['oof_quota_macro_f1']:.3f}",
            flush=True,
        )
        if best is None or row["oof_quota_macro_f1"] > best["oof_quota_macro_f1"]:
            best = {**row, "test_proba": test_proba}

    test_pred = quota_predict(best["test_proba"], counts)
    with SUBMISSION.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        for image_id, label in zip(test_ids, test_pred):
            writer.writerow([image_id, int(label)])

    summary = {
        "name": "boost_v8",
        "idea": "微调 ConvNeXt-Tiny、ResNet-50、ResNet-18，五折模型概率平均后按训练配额分配",
        "epochs": EPOCHS,
        "head_lr": HEAD_LR,
        "backbone_lr": BACKBONE_LR,
        "models": reports,
        "class_names": v1.CLASS_NAMES,
        "train_counts": counts.tolist(),
        "test_pred_counts": np.bincount(test_pred, minlength=10).tolist(),
        "sweep": sweep,
        "selected_temperature": best["temperature"],
        "oof_quota_macro_f1": best["oof_quota_macro_f1"],
        "oof_argmax_macro_f1": best["oof_argmax_macro_f1"],
        "oof_quota_per_class_f1": best["oof_quota_per_class_f1"],
        "submission": str(SUBMISSION),
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"选定温度 {best['temperature']}  OOF 配额 Macro-F1 {best['oof_quota_macro_f1']:.3f}  "
        f"argmax {best['oof_argmax_macro_f1']:.3f}",
        flush=True,
    )
    print("各类", dict(zip(v1.CLASS_NAMES, best["oof_quota_per_class_f1"])), flush=True)
    print("测试预测张数", summary["test_pred_counts"], flush=True)
    print(f"wrote {SUBMISSION}", flush=True)


if __name__ == "__main__":
    main()
