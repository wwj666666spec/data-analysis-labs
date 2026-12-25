"""第九版：补 ViT-B/16、Swin-T、EfficientNet-B0，以及另一个种子的 ConvNeXt。

第八版 ConvNeXt 单独的 OOF Macro-F1 是 0.711。ResNet 等权融合和配额都更低。
这一版沿用分层五折、种子 42 的划分，每折仍按验证 Macro-F1 选 epoch。
融合时固定 ConvNeXt 权重为 1，只在其它模型能提高 OOF 时才加入。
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
from boost_v7 import macro_f1, quota_predict
from boost_v8 import collect_logits, device, load_images, softmax_rows

OUT = v1.ROOT / "results" / "boost_v9.json"
SUBMISSION = v1.ROOT / "submission_boost.csv"
EPOCHS = 24
HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
VIT_BACKBONE_LR = 3e-5
PREVIOUS_BEST = 0.7109

# 名字、结构、batch、是否用余弦退火、骨干学习率、训练种子偏移
JOBS = [
    ("efficientnet_b0", "efficientnet_b0", 32, True, BACKBONE_LR, 0),
    ("swin_t", "swin_t", 16, True, VIT_BACKBONE_LR, 0),
    ("vit_b_16", "vit_b_16", 12, True, VIT_BACKBONE_LR, 0),
    ("convnext_tiny_s2", "convnext_tiny", 32, False, BACKBONE_LR, 100),
]


def build_model(arch):
    if arch == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 10)
        head = list(model.classifier.parameters())
    elif arch == "vit_b_16":
        from torchvision.models import ViT_B_16_Weights, vit_b_16

        model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, 10)
        head = list(model.heads.parameters())
    elif arch == "swin_t":
        from torchvision.models import Swin_T_Weights, swin_t

        model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        model.head = nn.Linear(model.head.in_features, 10)
        head = list(model.head.parameters())
    elif arch == "efficientnet_b0":
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 10)
        head = list(model.classifier.parameters())
    else:
        raise ValueError(arch)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return model, backbone, head


def train_one_fold(name, arch, images, labels, val_idx, fold_id, batch_size, cosine, backbone_lr, seed_offset):
    v1.set_seed(v1.SEED + seed_offset + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    weights = class_weights(labels[train_idx])

    train_set = v5.PretrainedImageSet(images[train_idx], labels[train_idx], train=True)
    val_set = v5.PretrainedImageSet(images[val_idx], labels[val_idx], train=False)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    dev = device()
    model, backbone, head = build_model(arch)
    model = model.to(dev)
    weights = weights.to(dev)
    opt = torch.optim.Adam(
        [
            {"params": backbone, "lr": backbone_lr},
            {"params": head, "lr": HEAD_LR},
        ],
        weight_decay=v1.WEIGHT_DECAY,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS) if cosine else None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    use_amp = dev.type == "cuda" and arch in {"vit_b_16", "swin_t"}
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_macro = -1.0
    best_epoch = 0
    best_logits = None
    best_state = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if sched is not None:
            sched.step()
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


def train_model(name, arch, train_images, train_labels, test_images, folds, batch_size, cosine, backbone_lr, seed_offset):
    oof = np.zeros((len(train_labels), 10), dtype=np.float64)
    test = np.zeros((len(test_images), 10), dtype=np.float64)
    epochs = []
    for fold_id, val_idx in enumerate(folds):
        best_epoch, logits, model = train_one_fold(
            name,
            arch,
            train_images,
            train_labels,
            val_idx,
            fold_id,
            batch_size,
            cosine,
            backbone_lr,
            seed_offset,
        )
        oof[val_idx] = logits
        dummy = np.zeros(len(test_images), dtype=np.int64)
        test_loader = DataLoader(
            v5.PretrainedImageSet(test_images, dummy, train=False),
            batch_size=batch_size,
            shuffle=False,
        )
        test += collect_logits(model, test_loader, device())
        epochs.append(best_epoch)
        print(
            f"{name} fold {fold_id} best epoch {best_epoch} "
            f"val {macro_f1(train_labels[val_idx], logits.argmax(1)):.3f}",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    test /= len(folds)
    score = macro_f1(train_labels, oof.argmax(1))
    print(f"{name} OOF argmax {score:.3f} best epochs {epochs}", flush=True)
    return oof, test, epochs, score


def blend(arrays, weights):
    total = np.zeros_like(arrays[0])
    weight_sum = 0.0
    for array, weight in zip(arrays, weights):
        if weight:
            total += weight * array
            weight_sum += weight
    return total / weight_sum


def search_weights(names, oof_probs, test_probs, oof_logits, test_logits, labels, counts):
    level_count = len(names) - 1
    levels = [0.0, 0.5, 1.0, 2.0]
    best = None
    for code in range(len(levels) ** level_count):
        weights = [1.0]
        rest = code
        for _ in range(level_count):
            weights.append(levels[rest % len(levels)])
            rest //= len(levels)
        prob = blend(oof_probs, weights)
        argmax_score = macro_f1(labels, prob.argmax(1))
        logit_score = macro_f1(labels, blend(oof_logits, weights).argmax(1))
        if best is None or max(argmax_score, logit_score) > best["score"]:
            best = {
                "weights": weights,
                "score": max(argmax_score, logit_score),
                "prob_score": argmax_score,
                "logit_score": logit_score,
                "prob": prob,
                "test_prob": blend(test_probs, weights),
                "test_logit": blend(test_logits, weights),
            }
    quota_score = macro_f1(labels, quota_predict(best["prob"], counts))
    best["quota_score"] = quota_score
    print(
        "权重",
        dict(zip(names, best["weights"])),
        f"概率 {best['prob_score']:.3f}  logit {best['logit_score']:.3f}  配额 {quota_score:.3f}",
        flush=True,
    )
    return best


def write_submission(test_ids, pred):
    with SUBMISSION.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        for image_id, label in zip(test_ids, pred):
            writer.writerow([image_id, int(label)])


def main():
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    labels, test_ids, train_images, test_images = load_images()
    counts = np.bincount(labels, minlength=10)
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    print(f"device {device()}  train {len(labels)} test {len(test_ids)} epochs {EPOCHS}", flush=True)

    cache = np.load(v1.ROOT / "results" / "features" / "convnext_tiny_ft.npz")
    names = ["convnext_tiny"]
    oof_logits = [cache["oof_logits"]]
    test_logits_all = [cache["test_logits"]]
    reports = [
        {
            "name": "convnext_tiny",
            "oof_argmax_macro_f1": round(macro_f1(labels, cache["oof_logits"].argmax(1)), 4),
            "source": "boost_v8",
        }
    ]

    for name, arch, batch_size, cosine, backbone_lr, seed_offset in JOBS:
        oof, test, epochs, score = train_model(
            name,
            arch,
            train_images,
            labels,
            test_images,
            folds,
            batch_size,
            cosine,
            backbone_lr,
            seed_offset,
        )
        path = v1.ROOT / "results" / "features" / f"{name}_ft.npz"
        np.savez_compressed(path, oof_logits=oof, test_logits=test)
        names.append(name)
        oof_logits.append(oof)
        test_logits_all.append(test)
        reports.append(
            {
                "name": name,
                "oof_argmax_macro_f1": round(score, 4),
                "best_epochs": epochs,
                "per_class_f1": [round(v, 4) for v in v1.per_class_f1(labels, oof.argmax(1))],
            }
        )
        partial = search_weights(
            names,
            [softmax_rows(z) for z in oof_logits],
            [softmax_rows(z) for z in test_logits_all],
            oof_logits,
            test_logits_all,
            labels,
            counts,
        )
        summary = {
            "name": "boost_v9",
            "models": reports,
            "weights": dict(zip(names, partial["weights"])),
            "prob_score": round(partial["prob_score"], 4),
            "logit_score": round(partial["logit_score"], 4),
            "quota_score": round(partial["quota_score"], 4),
        }
        OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    best = search_weights(
        names,
        [softmax_rows(z) for z in oof_logits],
        [softmax_rows(z) for z in test_logits_all],
        oof_logits,
        test_logits_all,
        labels,
        counts,
    )
    use_logit = best["logit_score"] >= best["prob_score"]
    if use_logit and best["logit_score"] >= best["quota_score"]:
        pred = best["test_logit"].argmax(1)
        chosen = "logit"
        chosen_score = best["logit_score"]
    elif best["quota_score"] > best["prob_score"] and best["quota_score"] >= best["logit_score"]:
        pred = quota_predict(best["test_prob"], counts)
        chosen = "quota"
        chosen_score = best["quota_score"]
    else:
        pred = best["test_prob"].argmax(1)
        chosen = "prob"
        chosen_score = best["prob_score"]

    if chosen_score > PREVIOUS_BEST + 1e-4:
        write_submission(test_ids, pred)
        print(f"更新提交 {chosen} OOF {chosen_score:.3f} -> {SUBMISSION}", flush=True)
    else:
        print(f"没有超过 {PREVIOUS_BEST:.3f}，保留原来的 ConvNeXt 提交", flush=True)

    if chosen == "logit":
        oof_for_class = blend(oof_logits, best["weights"]).argmax(1)
    elif chosen == "quota":
        oof_for_class = quota_predict(best["prob"], counts)
    else:
        oof_for_class = best["prob"].argmax(1)
    summary = {
        "name": "boost_v9",
        "idea": "ViT、Swin、EfficientNet 和第二个种子的 ConvNeXt，只保留能提高 OOF 的加权融合",
        "models": reports,
        "weights": dict(zip(names, best["weights"])),
        "chosen": chosen,
        "oof_macro_f1": round(float(chosen_score), 4),
        "prob_score": round(best["prob_score"], 4),
        "logit_score": round(best["logit_score"], 4),
        "quota_score": round(best["quota_score"], 4),
        "per_class_f1": [round(float(v), 4) for v in v1.per_class_f1(labels, oof_for_class)],
        "class_names": v1.CLASS_NAMES,
        "test_pred_counts": np.bincount(pred, minlength=10).tolist() if chosen_score > PREVIOUS_BEST + 1e-4 else None,
        "submission_updated": bool(chosen_score > PREVIOUS_BEST + 1e-4),
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("各类", dict(zip(v1.CLASS_NAMES, summary["per_class_f1"])), flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
