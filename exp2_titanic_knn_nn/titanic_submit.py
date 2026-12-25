"""实验二：泰坦尼克存活预测。KNN 与神经网络均用 NumPy 实现。

运行：
    .\\.venv\\Scripts\\python.exe titanic_submit.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output"

SEED = 42
K_LIST = (3, 5, 7, 11)
LEARNING_RATES = (0.1, 0.01, 0.001, 0.0001)
HIDDEN_LAYERS = (16, 8)
EPOCHS = 400
BATCH_SIZE = 32

AGE_RANGE = (0.0, 100.0)
FARE_RANGE = (0.0, 600.0)  # 真实高票价约 512，9999 视为污染
SIBSP_RANGE = (0.0, 8.0)
PARCH_RANGE = (0.0, 6.0)

SEX_MAP = {
    "male": "male",
    "m": "male",
    "man": "male",
    "female": "female",
    "f": "female",
    "woman": "female",
}
PCLASS_MAP = {"1": 1, "2": 2, "3": 3, "first": 1, "second": 2, "third": 3}
EMBARKED_MAP = {
    "s": "S",
    "southampton": "S",
    "c": "C",
    "cherbourg": "C",
    "q": "Q",
    "queenstown": "Q",
}

ZSCORE_COLS = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize"]
BINARY_COLS = ["HasCabin", "Sex_female", "Sex_male", "Embarked_C", "Embarked_Q", "Embarked_S"]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train = pd.read_csv(ROOT / "titanic_student_train_polluted.csv")
    test = pd.read_csv(ROOT / "titanic_student_test_polluted.csv")
    truth = pd.read_csv(ROOT / "titanic_teacher_test_ground_truth.csv")
    if len(test) != len(truth):
        raise RuntimeError("测试集行数与真实标签不一致，无法按行对齐。")
    return train, test, truth["Survived"].to_numpy(dtype=np.int64)


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """统一类别写法，并把不可能的数值改成缺失。填补放在后面，且只用训练集统计量。"""
    out = df.copy()

    cabin = out["Cabin"].astype("string").str.strip()
    out["HasCabin"] = (out["Cabin"].notna() & cabin.ne("") & cabin.str.lower().ne("nan")).astype(np.float64)

    sex = out["Sex"].astype("string").str.strip().str.lower()
    out["Sex"] = sex.map(SEX_MAP).astype("object")

    pclass = out["Pclass"].astype("string").str.strip().str.lower()
    out["Pclass"] = pclass.map(PCLASS_MAP).astype("Float64")

    embarked = out["Embarked"].astype("string").str.strip().str.lower()
    embarked = embarked.mask(embarked.isin(["", "nan", "<na>", "none"]))
    out["Embarked"] = embarked.map(EMBARKED_MAP).astype("object")

    age = pd.to_numeric(out["Age"], errors="coerce")
    out["Age"] = age.mask(age.notna() & ((age < AGE_RANGE[0]) | (age > AGE_RANGE[1])))

    fare = pd.to_numeric(out["Fare"], errors="coerce")
    out["Fare"] = fare.mask(fare.notna() & ((fare < FARE_RANGE[0]) | (fare > FARE_RANGE[1])))

    sibsp = pd.to_numeric(out["SibSp"], errors="coerce")
    out["SibSp"] = sibsp.mask(sibsp.notna() & ((sibsp < SIBSP_RANGE[0]) | (sibsp > SIBSP_RANGE[1])))

    parch = pd.to_numeric(out["Parch"], errors="coerce")
    out["Parch"] = parch.mask(parch.notna() & ((parch < PARCH_RANGE[0]) | (parch > PARCH_RANGE[1])))
    return out


def fit_imputer(train: pd.DataFrame) -> dict:
    pclass_mode = int(train["Pclass"].mode(dropna=True).iloc[0])
    sex_mode = str(train["Sex"].mode(dropna=True).iloc[0])
    embarked_mode = str(train["Embarked"].mode(dropna=True).iloc[0])

    filled = train.copy()
    filled["Pclass"] = filled["Pclass"].fillna(pclass_mode).astype(int)
    filled["Sex"] = filled["Sex"].fillna(sex_mode)
    filled["Embarked"] = filled["Embarked"].fillna(embarked_mode)

    age_median = filled.groupby(["Pclass", "Sex"])["Age"].median()
    fare_median = filled.groupby("Pclass")["Fare"].median()
    return {
        "pclass_mode": pclass_mode,
        "sex_mode": sex_mode,
        "embarked_mode": embarked_mode,
        "age_median": {
            (int(pclass), str(sex)): float(val)
            for (pclass, sex), val in age_median.items()
            if pd.notna(val)
        },
        "age_default": float(filled["Age"].median()),
        "fare_median": {int(key): float(val) for key, val in fare_median.items() if pd.notna(val)},
        "fare_default": float(filled["Fare"].median()),
        "sibsp_median": float(filled["SibSp"].median()),
        "parch_median": float(filled["Parch"].median()),
    }


def impute(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = df.copy()
    out["Pclass"] = out["Pclass"].fillna(stats["pclass_mode"]).astype(int)
    out["Sex"] = out["Sex"].fillna(stats["sex_mode"])
    out["Embarked"] = out["Embarked"].fillna(stats["embarked_mode"])

    ages = out["Age"].to_numpy(dtype=np.float64, copy=True)
    fares = out["Fare"].to_numpy(dtype=np.float64, copy=True)
    pclass = out["Pclass"].to_numpy()
    sex = out["Sex"].to_numpy()
    for i in range(len(out)):
        if np.isnan(ages[i]):
            ages[i] = stats["age_median"].get((int(pclass[i]), str(sex[i])), stats["age_default"])
        if np.isnan(fares[i]):
            fares[i] = stats["fare_median"].get(int(pclass[i]), stats["fare_default"])
    out["Age"] = ages
    out["Fare"] = fares
    out["SibSp"] = out["SibSp"].fillna(stats["sibsp_median"]).astype(np.float64)
    out["Parch"] = out["Parch"].fillna(stats["parch_median"]).astype(np.float64)
    out["FamilySize"] = out["SibSp"] + out["Parch"]
    out["Sex_female"] = (out["Sex"] == "female").astype(np.float64)
    out["Sex_male"] = (out["Sex"] == "male").astype(np.float64)
    for port in ("C", "Q", "S"):
        out[f"Embarked_{port}"] = (out["Embarked"] == port).astype(np.float64)
    return out


def standardize(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """数值列按训练集均值和标准差标准化，0/1 列保持原值。"""
    names = ZSCORE_COLS + BINARY_COLS
    train_x = pd.DataFrame(index=train.index)
    test_x = pd.DataFrame(index=test.index)
    for col in ZSCORE_COLS:
        mean = float(train[col].mean())
        std = float(train[col].std(ddof=0)) or 1.0
        train_x[col] = (train[col] - mean) / std
        test_x[col] = (test[col] - mean) / std
    for col in BINARY_COLS:
        train_x[col] = train[col].astype(np.float64)
        test_x[col] = test[col].astype(np.float64)
    x_train = np.ascontiguousarray(train_x[names], dtype=np.float64)
    x_test = np.ascontiguousarray(test_x[names], dtype=np.float64)
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise RuntimeError("特征矩阵仍有缺失或无穷值。")
    return x_train, x_test, names


def knn_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int) -> np.ndarray:
    """欧氏距离 + 多数投票。这里的 k 都是奇数，二分类不会平票。"""
    dist2 = (
        np.sum(x_test * x_test, axis=1, keepdims=True)
        + np.sum(x_train * x_train, axis=1, keepdims=True).T
        - 2.0 * x_test @ x_train.T
    )
    np.maximum(dist2, 0.0, out=dist2)
    neighbor_y = y_train[np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]]
    return (np.sum(neighbor_y == 1, axis=1) > (k / 2)).astype(np.int64)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


class BinaryMLP:
    """两层 ReLU 隐层，输出 Sigmoid，损失为平均二分类交叉熵。"""

    def __init__(self, layer_sizes: list[int], seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        last_hidden = len(layer_sizes) - 2
        for index, (fan_in, fan_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            scale = np.sqrt(2.0 / fan_in) if index < last_hidden else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    def clone_parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(w.copy(), b.copy()) for w, b in zip(self.weights, self.biases)]

    def load_parameters(self, saved: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for (weight, bias), (saved_w, saved_b) in zip(zip(self.weights, self.biases), saved):
            weight[:] = saved_w
            bias[:] = saved_b

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        caches = []
        activation = x
        last = len(self.weights) - 1
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = activation @ weight + bias
            output = np.maximum(z, 0.0) if index < last else 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
            caches.append((activation, z))
            activation = output
        return activation, caches

    @staticmethod
    def loss(pred: np.ndarray, y: np.ndarray) -> float:
        prob = np.clip(pred, 1e-7, 1.0 - 1e-7)
        target = y.reshape(-1, 1)
        return float(-np.mean(target * np.log(prob) + (1.0 - target) * np.log(1.0 - prob)))

    def backward(self, caches: list[tuple[np.ndarray, np.ndarray]], pred: np.ndarray, y: np.ndarray):
        target = y.reshape(-1, 1)
        delta = (pred - target) / target.shape[0]
        grads = []
        for index in range(len(self.weights) - 1, -1, -1):
            prev_act, _ = caches[index]
            grads.append((prev_act.T @ delta, np.sum(delta, axis=0, keepdims=True)))
            if index == 0:
                break
            delta = (delta @ self.weights[index].T) * (caches[index - 1][1] > 0.0)
        grads.reverse()
        return grads

    def update(self, grads, lr: float) -> None:
        for index, (grad_w, grad_b) in enumerate(grads):
            self.weights[index] -= lr * grad_w
            self.biases[index] -= lr * grad_b

    def fit(self, x: np.ndarray, y: np.ndarray, lr: float, epochs: int, batch_size: int, seed: int) -> list[float]:
        rng = np.random.default_rng(seed)
        losses = [self.loss(self.forward(x)[0], y)]
        n_samples = x.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                pred, caches = self.forward(x[batch])
                self.update(self.backward(caches, pred, y[batch]), lr)
            losses.append(self.loss(self.forward(x)[0], y))
        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        pred, _ = self.forward(x)
        return (pred.ravel() >= 0.5).astype(np.int64)


def save_loss_plot(histories: dict[float, list[float]]) -> Path:
    OUT_DIR.mkdir(exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8, 5))
    for lr, losses in histories.items():
        ax.plot(np.arange(len(losses)), losses, label=f"学习率 {lr:g}")
    ax.set_xlabel("训练轮数（0 为更新前）")
    ax.set_ylabel("训练集交叉熵")
    ax.set_title("四种学习率的训练损失")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = OUT_DIR / "神经网络训练损失.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    train_raw, test_raw, y_test = load_data()
    y_train = train_raw["Survived"].to_numpy(dtype=np.int64)

    train_marked = apply_rules(train_raw)
    test_marked = apply_rules(test_raw)
    imputer = fit_imputer(train_marked)
    train_ready = impute(train_marked, imputer)
    test_ready = impute(test_marked, imputer)
    x_train, x_test, feature_names = standardize(train_ready, test_ready)

    print(f"随机种子 {SEED}")
    print(f"训练集 {len(train_raw)} 行，测试集 {len(test_raw)} 行")
    print("特征：" + "、".join(feature_names))
    print(f"年龄缺失 {int(train_raw['Age'].isna().sum())} -> {int(train_ready['Age'].isna().sum())}（训练），"
          f"{int(test_raw['Age'].isna().sum())} -> {int(test_ready['Age'].isna().sum())}（测试）")
    print(f"Cabin 缺失 训练 {int(train_raw['Cabin'].isna().sum())}，测试 {int(test_raw['Cabin'].isna().sum())}，改为 HasCabin")

    print("\nKNN")
    knn_predict(x_train, y_train, x_test, K_LIST[0])
    for k in K_LIST:
        start = time.perf_counter()
        pred = knn_predict(x_train, y_train, x_test, k)
        elapsed = time.perf_counter() - start
        print(f"k={k:<2}  预测耗时 {elapsed:.6f} 秒  测试准确率 {accuracy(y_test, pred):.4f}")

    print("\n神经网络")
    model = BinaryMLP([x_train.shape[1], *HIDDEN_LAYERS, 1], seed=SEED)
    initial = model.clone_parameters()
    histories: dict[float, list[float]] = {}
    for lr in LEARNING_RATES:
        model.load_parameters(initial)
        losses = model.fit(x_train, y_train, lr=lr, epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED)
        histories[lr] = losses
        pred = model.predict(x_test)
        print(f"学习率 {lr:<6g}  最终训练损失 {losses[-1]:.6f}  测试准确率 {accuracy(y_test, pred):.4f}")

    path = save_loss_plot(histories)
    print(f"\n损失曲线：{path}")


if __name__ == "__main__":
    main()
