"""初版模型：浅层 CNN，普通交叉熵，分层 5 折。

验证协议（后面的迭代沿用，不改）：
- 按类别分层 5 折，随机种子 42
- 每折取验证集 Macro-F1 最高的那个 epoch
- 汇报 5 折平均 Macro-F1，以及每一类 F1 的平均

这一版故意不用类别权重和过采样，用来给后面的长尾改动做对照。
"""

import csv
import json
import random
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "student_package"
OUT = ROOT / "results" / "baseline_v1.json"

SEED = 42
N_FOLDS = 5
EPOCHS = 50
BATCH = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4

CLASS_NAMES = [
    "飞机",
    "汽车",
    "鸟",
    "猫",
    "鹿",
    "狗",
    "青蛙",
    "马",
    "船",
    "卡车",
]

# 训练集 8×8 像素留一法最近邻的各类 F1，作为这一步要对照的底线。
PIXEL_1NN_F1 = [0.42, 0.38, 0.33, 0.00, 0.31, 0.18, 0.06, 0.11, 0.40, 0.00]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_png(path: Path) -> np.ndarray:
    data = path.read_bytes()
    pos = 8
    idat = b""
    width = height = None
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", chunk[:8])
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(idat)
    stride = width * 3
    i = 0
    prev = bytearray(stride)
    image = np.empty((height, width, 3), np.uint8)
    for y in range(height):
        filt = raw[i]
        i += 1
        row = bytearray(raw[i : i + stride])
        i += stride
        if filt == 1:
            for x in range(stride):
                left = row[x - 3] if x >= 3 else 0
                row[x] = (row[x] + left) & 255
        elif filt == 2:
            for x in range(stride):
                row[x] = (row[x] + prev[x]) & 255
        elif filt == 3:
            for x in range(stride):
                left = row[x - 3] if x >= 3 else 0
                row[x] = (row[x] + ((left + prev[x]) // 2)) & 255
        elif filt == 4:
            for x in range(stride):
                a = row[x - 3] if x >= 3 else 0
                b = prev[x]
                c = prev[x - 3] if x >= 3 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[x] = (row[x] + pr) & 255
        elif filt != 0:
            raise ValueError(f"未知 PNG 滤波器 {filt}: {path}")
        prev = row
        image[y] = np.frombuffer(bytes(row), dtype=np.uint8).reshape(width, 3)
    return image


def load_train():
    labels_by_id = {}
    with (DATA / "train.csv").open() as f:
        for row in csv.DictReader(f):
            labels_by_id[row["image_id"]] = int(row["label"])
    ids = list(labels_by_id)
    images = np.stack([read_png(DATA / "train" / f"{i}.png") for i in ids])
    labels = np.array([labels_by_id[i] for i in ids], dtype=np.int64)
    return images, labels


def stratified_folds(labels: np.ndarray, n_folds: int, seed: int):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(n_folds)]
    for c in range(10):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        for i, sample in enumerate(idx):
            folds[i % n_folds].append(int(sample))
    return [np.array(fold, dtype=np.int64) for fold in folds]


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray):
    scores = []
    for c in range(10):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return scores


class ImageSet(Dataset):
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
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - self.mean[:, None, None]) / self.std[:, None, None]
        return tensor, int(self.labels[index])


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.fc(self.dropout(x))


def channel_mean_std(images: np.ndarray):
    x = images.astype(np.float32) / 255.0
    mean = torch.tensor(x.mean(axis=(0, 1, 2)), dtype=torch.float32)
    std = torch.tensor(x.std(axis=(0, 1, 2)), dtype=torch.float32).clamp_min(1e-6)
    return mean, std


@torch.no_grad()
def predict(model, loader):
    model.eval()
    truths, preds = [], []
    for xb, yb in loader:
        truths.append(yb.numpy())
        preds.append(model(xb).argmax(dim=1).numpy())
    return np.concatenate(truths), np.concatenate(preds)


def train_one_fold(images, labels, val_idx, fold_id: int):
    set_seed(SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    mean, std = channel_mean_std(images[train_idx])

    train_set = ImageSet(images[train_idx], labels[train_idx], mean, std, train=True)
    train_eval = ImageSet(images[train_idx], labels[train_idx], mean, std, train=False)
    val_set = ImageSet(images[val_idx], labels[val_idx], mean, std, train=False)
    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
    train_eval_loader = DataLoader(train_eval, batch_size=BATCH, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=BATCH, shuffle=False)

    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()

    best = None
    curve = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        y_true, y_pred = predict(model, val_loader)
        f1s = per_class_f1(y_true, y_pred)
        macro = float(np.mean(f1s))
        curve.append(macro)
        if best is None or macro > best["val_macro_f1"]:
            tr_true, tr_pred = predict(model, train_eval_loader)
            best = {
                "epoch": epoch,
                "val_macro_f1": macro,
                "train_macro_f1": float(np.mean(per_class_f1(tr_true, tr_pred))),
                "per_class_f1": f1s,
                "support": [int(np.sum(y_true == c)) for c in range(10)],
            }
    best["curve"] = curve
    best["n_train"] = int(len(train_idx))
    best["n_val"] = int(len(val_idx))
    return best


def main():
    torch.set_num_threads(4)
    images, labels = load_train()
    folds = stratified_folds(labels, N_FOLDS, SEED)
    fold_results = []
    for fold_id, val_idx in enumerate(folds):
        result = train_one_fold(images, labels, val_idx, fold_id)
        fold_results.append(result)
        print(
            f"fold {fold_id}: best epoch {result['epoch']:2d}  "
            f"val Macro-F1 {result['val_macro_f1']:.3f}  "
            f"train Macro-F1 {result['train_macro_f1']:.3f}  "
            f"n_train {result['n_train']} n_val {result['n_val']}",
            flush=True,
        )

    macros = np.array([r["val_macro_f1"] for r in fold_results])
    per_class = np.array([r["per_class_f1"] for r in fold_results])
    mean_per_class = per_class.mean(axis=0)
    summary = {
        "name": "baseline_v1",
        "idea": "浅层 CNN，随机翻转和随机裁剪，普通交叉熵，无类别权重",
        "protocol": {
            "split": "stratified_5_fold",
            "seed": SEED,
            "epochs": EPOCHS,
            "selection": "每折取验证 Macro-F1 最高的 epoch",
            "batch_size": BATCH,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
        },
        "fold_macro_f1": [round(float(v), 4) for v in macros],
        "mean_macro_f1": round(float(macros.mean()), 4),
        "std_macro_f1": round(float(macros.std(ddof=1)), 4),
        "mean_train_macro_f1": round(
            float(np.mean([r["train_macro_f1"] for r in fold_results])), 4
        ),
        "per_class_f1_mean": [round(float(v), 4) for v in mean_per_class],
        "per_class_f1_std": [round(float(v), 4) for v in per_class.std(axis=0, ddof=1)],
        "class_names": CLASS_NAMES,
        "pixel_1nn_f1": PIXEL_1NN_F1,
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
        f"mean val Macro-F1 {summary['mean_macro_f1']:.3f} "
        f"± {summary['std_macro_f1']:.3f}",
        flush=True,
    )
    for name, score, base in zip(CLASS_NAMES, mean_per_class, PIXEL_1NN_F1):
        print(f"  {name:4}  CNN {score:.3f}   像素近邻 {base:.2f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
