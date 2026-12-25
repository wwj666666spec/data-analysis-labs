"""第七版：多个 ImageNet 预训练模型的线性探测，融合后按类别配额分配。

相对第五版的改动：
- 骨干冻结，只在特征上训练线性分类器，避免 300 张图把大网络记满
- 八个不同骨干的概率取平均，并做温度锐化
- 预测张数按训练集各类张数做配额，用最优分配而不是逐张 argmax

划分仍是种子 42 的分层 5 折。OOF 指把每折的验证概率拼回全部 378 张训练图。
配额使用训练集的真实张数。测试集与训练集张数相同，且类别比例一致，因此测试配额与训练张数相同。
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

import baseline_v1 as v1

OUT = v1.ROOT / "results" / "boost_v7.json"
FEAT_DIR = v1.ROOT / "results" / "features"
SUBMISSION = v1.ROOT / "submission_boost.csv"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
TAUS = [0.4, 0.6, 0.8, 1.0, 1.3]


def model_specs():
    from torchvision.models import (
        ConvNeXt_Tiny_Weights,
        DenseNet121_Weights,
        EfficientNet_B0_Weights,
        MobileNet_V3_Large_Weights,
        ResNet18_Weights,
        ResNet50_Weights,
        Swin_T_Weights,
        ViT_B_16_Weights,
        convnext_tiny,
        densenet121,
        efficientnet_b0,
        mobilenet_v3_large,
        resnet18,
        resnet50,
        swin_t,
        vit_b_16,
    )

    return [
        ("resnet18", lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)),
        ("resnet50", lambda: resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)),
        ("densenet121", lambda: densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)),
        ("efficientnet_b0", lambda: efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)),
        ("mobilenet_v3_large", lambda: mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1)),
        ("convnext_tiny", lambda: convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)),
        ("vit_b_16", lambda: vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)),
        ("swin_t", lambda: swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)),
    ]


def strip_classifier(model):
    if isinstance(getattr(model, "fc", None), nn.Linear):
        model.fc = nn.Identity()
        return model
    if isinstance(getattr(model, "head", None), nn.Linear):
        model.head = nn.Identity()
        return model
    if getattr(model, "heads", None) is not None:
        model.heads = nn.Identity()
        return model
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Linear):
        model.classifier = nn.Identity()
        return model
    if isinstance(classifier, nn.Sequential):
        for index in range(len(classifier) - 1, -1, -1):
            if isinstance(classifier[index], nn.Linear):
                classifier[index] = nn.Identity()
                return model
    raise TypeError(f"无法去掉分类头: {type(model)}")


def l2norm(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def softmax_rows(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def sharpen(proba, temperature):
    if abs(temperature - 1.0) < 1e-8:
        return proba
    return softmax_rows(np.log(np.clip(proba, 1e-12, 1.0)) / temperature)


def fit_linear(x_train, y_train, x_eval, weighted):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    train = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    eval_x = torch.tensor((x_eval - mean) / std, dtype=torch.float32)
    counts = np.bincount(y_train, minlength=10).astype(np.float64)
    prior = counts / counts.sum()
    if weighted:
        weight = len(y_train) / (np.sqrt(counts) * np.sqrt(counts).sum())
    else:
        weight = np.ones(10, dtype=np.float64)
    layer = nn.Linear(train.shape[1], 10)
    nn.init.zeros_(layer.weight)
    with torch.no_grad():
        layer.bias.copy_(torch.log(torch.tensor(prior, dtype=torch.float32)))
    opt = torch.optim.AdamW(
        [
            {"params": [layer.weight], "weight_decay": 1e-3},
            {"params": [layer.bias], "weight_decay": 0.0},
        ],
        lr=5e-2,
    )
    y = torch.tensor(y_train, dtype=torch.long)
    class_weight = torch.tensor(weight, dtype=torch.float32)
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(layer(train), y, weight=class_weight)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return softmax_rows(layer(eval_x).numpy())


def prototype_proba(x_train, y_train, x_eval):
    train = l2norm(x_train)
    eval_x = l2norm(x_eval)
    centers = np.stack([train[y_train == c].mean(axis=0) for c in range(10)])
    sim = eval_x @ l2norm(centers).T
    return np.mean([softmax_rows(sim / t) for t in (0.05, 0.1)], axis=0)


def knn_proba(x_train, y_train, x_eval):
    train = l2norm(x_train)
    eval_x = l2norm(x_eval)
    sim = eval_x @ train.T
    votes = []
    for k in (5, 11):
        k_use = min(k, train.shape[0] - 1)
        index = np.argpartition(-sim, kth=k_use - 1, axis=1)[:, :k_use]
        part = np.take_along_axis(sim, index, axis=1)
        weight = softmax_rows(part / 0.05)
        proba = np.zeros((len(x_eval), 10), dtype=np.float64)
        rows = np.arange(len(x_eval))
        for neighbor in range(k_use):
            proba[rows, y_train[index[:, neighbor]]] += weight[:, neighbor]
        votes.append(proba)
    return np.mean(votes, axis=0)


def method_probas(x_train, y_train, x_eval):
    return {
        "linear": fit_linear(x_train, y_train, x_eval, weighted=False),
        "linear_sqrt": fit_linear(x_train, y_train, x_eval, weighted=True),
        "prototype": prototype_proba(x_train, y_train, x_eval),
        "knn": knn_proba(x_train, y_train, x_eval),
    }


def quota_predict(proba, counts):
    proba = np.clip(proba, 1e-12, None)
    proba = proba / proba.sum(axis=1, keepdims=True)
    counts = [int(c) for c in counts]
    if sum(counts) != len(proba):
        raise ValueError(f"配额 {sum(counts)} 与样本数 {len(proba)} 不一致")
    score = np.log(proba)
    cost = []
    owner = []
    for class_id, count in enumerate(counts):
        column = -score[:, class_id]
        for _ in range(count):
            cost.append(column)
            owner.append(class_id)
    assignment_cost = np.column_stack(cost)
    rows, cols = linear_sum_assignment(assignment_cost)
    pred = np.empty(len(proba), dtype=np.int64)
    pred[rows] = np.asarray(owner, dtype=np.int64)[cols]
    return pred


def macro_f1(y_true, y_pred):
    return float(np.mean(v1.per_class_f1(y_true, y_pred)))


@torch.no_grad()
def extract_features(model, images):
    model.eval()
    chunks = []
    batch_size = 8
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        views = []
        for view in (batch, np.ascontiguousarray(batch[:, :, ::-1, :])):
            tensor = torch.from_numpy(view).permute(0, 3, 1, 2).float()
            tensor = F.interpolate(tensor, size=224, mode="bilinear", align_corners=False)
            tensor = tensor / 255.0
            tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
            feat = model(tensor)
            views.append(feat.flatten(1).cpu().numpy())
        chunks.append(0.5 * (views[0] + views[1]))
        done = min(start + batch_size, len(images))
        print(f"    {done}/{len(images)}", flush=True)
    return np.concatenate(chunks).astype(np.float32)


def features_for(name, builder, train_images, test_images):
    path = FEAT_DIR / f"{name}.npz"
    if path.exists():
        saved = np.load(path)
        print(f"{name}: 读取已有特征 {saved['train'].shape}", flush=True)
        return saved["train"], saved["test"]
    print(f"{name}: 下载并提取特征", flush=True)
    model = strip_classifier(builder())
    train_feat = extract_features(model, train_images)
    test_feat = extract_features(model, test_images)
    if train_feat.ndim != 2 or test_feat.shape[1] != train_feat.shape[1]:
        raise RuntimeError(f"{name} 特征形状异常 {train_feat.shape} {test_feat.shape}")
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, train=train_feat, test=test_feat)
    del model
    print(f"{name}: 特征维度 {train_feat.shape[1]}", flush=True)
    return train_feat, test_feat


def oof_and_test(train_feat, test_feat, labels, folds):
    oof = {name: np.zeros((len(labels), 10), dtype=np.float64) for name in ("linear", "linear_sqrt", "prototype", "knn")}
    for fold_id, val_idx in enumerate(folds):
        mask = np.ones(len(labels), dtype=bool)
        mask[val_idx] = False
        train_idx = np.where(mask)[0]
        probs = method_probas(train_feat[train_idx], labels[train_idx], train_feat[val_idx])
        for name, proba in probs.items():
            oof[name][val_idx] = proba
        print(f"    fold {fold_id} 完成", flush=True)
    full = method_probas(train_feat, labels, test_feat)
    return oof, full


def fuse(prob_list, temperature):
    sharpened = [sharpen(p, temperature) for p in prob_list]
    return np.mean(sharpened, axis=0)


def load_ids_and_images():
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
    return train_ids, labels, test_ids, train_images, test_images


def main():
    torch.set_num_threads(8)
    train_ids, labels, test_ids, train_images, test_images = load_ids_and_images()
    counts = np.bincount(labels, minlength=10)
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    print(f"train {len(labels)} test {len(test_ids)} counts {counts.tolist()}", flush=True)

    model_reports = []
    oof_parts = []
    test_parts = []
    for name, builder in model_specs():
        try:
            train_feat, test_feat = features_for(name, builder, train_images, test_images)
            print(f"{name}: 训练分类头", flush=True)
            oof_methods, test_methods = oof_and_test(train_feat, test_feat, labels, folds)
        except Exception as exc:
            print(f"{name}: 失败，跳过 ({exc})", flush=True)
            continue
        method_scores = {}
        for method, proba in oof_methods.items():
            score = macro_f1(labels, proba.argmax(axis=1))
            method_scores[method] = round(score, 4)
            print(f"  {name} {method} OOF argmax {score:.3f}", flush=True)
        blended = np.mean(list(oof_methods.values()), axis=0)
        blend_score = macro_f1(labels, blended.argmax(axis=1))
        print(f"  {name} 四路平均 argmax {blend_score:.3f}", flush=True)
        model_reports.append(
            {
                "name": name,
                "method_argmax_macro_f1": method_scores,
                "blend_argmax_macro_f1": round(blend_score, 4),
            }
        )
        oof_parts.append(blended)
        test_parts.append(np.mean(list(test_methods.values()), axis=0))

    if not oof_parts:
        raise RuntimeError("没有可用的模型特征")

    sweep = []
    best = None
    for temperature in TAUS:
        oof_proba = fuse(oof_parts, temperature)
        test_proba = fuse(test_parts, temperature)
        argmax_pred = oof_proba.argmax(axis=1)
        quota_pred = quota_predict(oof_proba, counts)
        row = {
            "temperature": temperature,
            "oof_argmax_macro_f1": round(macro_f1(labels, argmax_pred), 4),
            "oof_quota_macro_f1": round(macro_f1(labels, quota_pred), 4),
            "oof_quota_per_class_f1": [round(v, 4) for v in v1.per_class_f1(labels, quota_pred)],
            "oof_argmax_per_class_f1": [round(v, 4) for v in v1.per_class_f1(labels, argmax_pred)],
        }
        sweep.append(row)
        print(
            f"tau {temperature:.1f}  argmax {row['oof_argmax_macro_f1']:.3f}  "
            f"quota {row['oof_quota_macro_f1']:.3f}",
            flush=True,
        )
        if best is None or row["oof_quota_macro_f1"] > best["oof_quota_macro_f1"]:
            best = {**row, "oof_pred": quota_pred, "test_proba": test_proba}

    test_pred = quota_predict(best["test_proba"], counts)
    with SUBMISSION.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        for image_id, label in zip(test_ids, test_pred):
            writer.writerow([image_id, int(label)])

    summary = {
        "name": "boost_v7",
        "idea": "八个冻结 ImageNet 骨干的线性探测、原型和近邻概率平均，温度锐化后按训练配额分配",
        "models": model_reports,
        "class_names": v1.CLASS_NAMES,
        "train_counts": counts.tolist(),
        "test_pred_counts": np.bincount(test_pred, minlength=10).tolist(),
        "sweep": [{k: v for k, v in row.items()} for row in sweep],
        "selected_temperature": best["temperature"],
        "oof_quota_macro_f1": best["oof_quota_macro_f1"],
        "oof_argmax_macro_f1": best["oof_argmax_macro_f1"],
        "oof_quota_per_class_f1": best["oof_quota_per_class_f1"],
        "submission": str(SUBMISSION),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"选定温度 {best['temperature']}  OOF 配额 Macro-F1 {best['oof_quota_macro_f1']:.3f}  "
        f"argmax {best['oof_argmax_macro_f1']:.3f}",
        flush=True,
    )
    print("各类", dict(zip(v1.CLASS_NAMES, best["oof_quota_per_class_f1"])), flush=True)
    print("测试预测张数", summary["test_pred_counts"], flush=True)
    print(f"wrote {SUBMISSION}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
