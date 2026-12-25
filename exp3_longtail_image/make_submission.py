"""用全部训练集重训第五版，并写出测试集提交文件。

配置与第五版相同：ImageNet 预训练 ResNet-18、平方根类别权重、
翻转和随机裁剪，预测时不做 logit 调整。
全量训练没有验证集可挑 epoch，轮数取五折里最佳 epoch 的平均值，训 30 轮。
"""

import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

import baseline_v1 as v1
import baseline_v5 as v5
from baseline_v3 import class_weights

EPOCHS = 30
SUBMISSION = v1.ROOT / "submission.csv"


def load_split(folder, image_ids):
    images = np.stack([v1.read_png(v1.DATA / folder / f"{i}.png") for i in image_ids])
    return images


def main():
    torch.set_num_threads(4)
    v1.set_seed(v1.SEED)
    dev = v5.device()
    print(f"device {dev}", flush=True)

    train_images, train_labels = v1.load_train()
    with (v1.DATA / "sample_submission.csv").open() as f:
        test_ids = [row["image_id"] for row in csv.DictReader(f)]
    test_images = load_split("test", test_ids)
    print(f"train {len(train_labels)}  test {len(test_ids)}", flush=True)

    weights = class_weights(train_labels).to(dev)
    train_set = v5.PretrainedImageSet(train_images, train_labels, train=True)
    train_loader = DataLoader(train_set, batch_size=v1.BATCH, shuffle=True)
    test_set = v5.PretrainedImageSet(test_images, np.zeros(len(test_ids), dtype=np.int64), train=False)
    test_loader = DataLoader(test_set, batch_size=v1.BATCH, shuffle=False)

    model = v5.build_model().to(dev)
    opt = torch.optim.Adam(
        [
            {
                "params": [p for n, p in model.named_parameters() if not n.startswith("fc.")],
                "lr": v5.BACKBONE_LR,
            },
            {"params": model.fc.parameters(), "lr": v5.HEAD_LR},
        ],
        weight_decay=v1.WEIGHT_DECAY,
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(yb)
            seen += len(yb)
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f"epoch {epoch:02d}  loss {total / seen:.4f}", flush=True)

    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in test_loader:
            pred = model(xb.to(dev)).argmax(dim=1).cpu().numpy()
            preds.extend(int(v) for v in pred)
    if len(preds) != len(test_ids):
        raise RuntimeError(f"预测 {len(preds)} 条，测试图 {len(test_ids)} 张")
    if any(p < 0 or p > 9 for p in preds):
        raise RuntimeError("存在超出 0–9 的标签")

    with SUBMISSION.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "label"])
        for image_id, label in zip(test_ids, preds):
            writer.writerow([image_id, label])

    counts = np.bincount(preds, minlength=10)
    print("pred counts", counts.tolist(), flush=True)
    print(f"wrote {SUBMISSION}", flush=True)


if __name__ == "__main__":
    main()
