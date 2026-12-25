# -*- coding: utf-8 -*-
"""Titanic 存活预测：数据清洗 + 逻辑回归（BGD / SGD / Mini-batch GD）。"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
TRAIN_PATH = BASE / "titanic_student_train_polluted.csv"
TEST_PATH = BASE / "titanic_student_test_polluted.csv"
CLEAN_PATH = BASE / "titanic_train_cleaned.csv"
SUBMIT_PATH = BASE / "submit.txt"
CURVE_PATH = BASE / "loss_curves.png"
HISTORY_PATH = BASE / "loss_history.csv"
RESULT_PATH = BASE / "实验结果.txt"

ORIG_COLS = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]
SEX_MAP = {
    "male": "male",
    "m": "male",
    "man": "male",
    "female": "female",
    "f": "female",
    "woman": "female",
}
EMBARKED_MAP = {
    "s": "S",
    "southampton": "S",
    "c": "C",
    "cherbourg": "C",
    "q": "Q",
    "queenstown": "Q",
}
PCLASS_MAP = {
    "1": 1,
    "2": 2,
    "3": 3,
    "first": 1,
    "second": 2,
    "third": 3,
}
SCALE_COLS = ["age", "age_sq", "log_fare", "log_fare_pp", "sibsp", "parch", "family"]
BASE_FEATS = [
    "female",
    "pclass_1",
    "pclass_2",
    "age",
    "log_fare",
    "sibsp",
    "parch",
    "is_alone",
    "has_cabin",
    "emb_c",
    "emb_q",
]
EXTRA_FEATS = BASE_FEATS + [
    "age_missing",
    "is_child",
    "male_child",
    "female_p1",
    "female_p2",
    "log_fare_pp",
]
RICH_FEATS = EXTRA_FEATS + [
    "family",
    "age_sq",
    "male_p1",
    "female_p3",
    "deck_a",
    "deck_b",
    "deck_c",
    "deck_d",
    "deck_e",
    "deck_f",
    "deck_g",
]
FEATURE_SETS = {"base": BASE_FEATS, "extra": EXTRA_FEATS, "rich": RICH_FEATS}


def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", keep_default_na=False)
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
    return df.reset_index(drop=True)


def _blank(value: str) -> bool:
    return value is None or str(value).strip() == ""


def rule_clean(df: pd.DataFrame, has_label: bool) -> tuple[pd.DataFrame, Counter]:
    """只做不依赖全体样本的规则清洗，异常值先置为缺失。"""
    log: Counter = Counter()
    out = pd.DataFrame(index=df.index)
    if has_label:
        out["Survived"] = df["Survived"].str.strip().astype(int)

    pclass = []
    for value in df["Pclass"]:
        key = str(value).strip().lower()
        if key in PCLASS_MAP:
            parsed = PCLASS_MAP[key]
            pclass.append(parsed)
            if str(value).strip() != str(parsed):
                log["pclass_text_or_case"] += 1
        else:
            pclass.append(np.nan)
            log["pclass_invalid"] += 1
    out["Pclass"] = pclass

    sex = []
    for value in df["Sex"]:
        key = str(value).strip().lower()
        if key in SEX_MAP:
            sex.append(SEX_MAP[key])
            if str(value) != SEX_MAP[key]:
                log["sex_normalized"] += 1
        else:
            sex.append(np.nan)
            log["sex_invalid"] += 1
    out["Sex"] = sex

    age = []
    age_missing = []
    for value in df["Age"]:
        if _blank(value):
            age.append(np.nan)
            age_missing.append(1.0)
            log["age_missing"] += 1
            continue
        number = float(value)
        if number < 0 or number > 80:
            age.append(np.nan)
            age_missing.append(1.0)
            log["age_outlier"] += 1
        else:
            age.append(number)
            age_missing.append(0.0)
    out["Age"] = age
    out["age_missing"] = age_missing

    def parse_count(series: pd.Series, name: str, upper: float) -> list[float]:
        parsed = []
        for value in series:
            number = float(value)
            if number < 0 or number > upper:
                parsed.append(np.nan)
                log[f"{name}_outlier"] += 1
            else:
                parsed.append(number)
        return parsed

    out["SibSp"] = parse_count(df["SibSp"], "sibsp", 8)
    out["Parch"] = parse_count(df["Parch"], "parch", 6)

    fare = []
    for value in df["Fare"]:
        number = float(value)
        if number < 0 or number > 600:
            fare.append(np.nan)
            log["fare_outlier"] += 1
        else:
            fare.append(number)
    out["Fare"] = fare

    cabin = []
    for value in df["Cabin"]:
        text = " ".join(str(value).strip().split())
        cabin.append(text)
        if text == "":
            log["cabin_missing"] += 1
    out["Cabin"] = cabin

    embarked = []
    for value in df["Embarked"]:
        key = str(value).strip().lower()
        if key in EMBARKED_MAP:
            embarked.append(EMBARKED_MAP[key])
            if str(value).strip() != EMBARKED_MAP[key]:
                log["embarked_normalized"] += 1
        else:
            embarked.append(np.nan)
            log["embarked_invalid"] += 1
    out["Embarked"] = embarked
    return out, log


def _median(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan
    return float(np.median(values))


def _mode(values: np.ndarray):
    values = values[~pd.isna(values)]
    if len(values) == 0:
        return None
    return Counter(values.tolist()).most_common(1)[0][0]


def fit_stats(df: pd.DataFrame) -> dict:
    stats: dict = {"fare_med": {}, "age_sex_pclass": {}, "age_pclass": {}}
    for pclass in (1, 2, 3):
        mask = df["Pclass"].to_numpy() == pclass
        stats["fare_med"][pclass] = _median(df.loc[mask, "Fare"].to_numpy(dtype=float))
        stats["age_pclass"][pclass] = _median(df.loc[mask, "Age"].to_numpy(dtype=float))
        for sex in ("male", "female"):
            both = mask & (df["Sex"].to_numpy() == sex)
            stats["age_sex_pclass"][(sex, pclass)] = _median(df.loc[both, "Age"].to_numpy(dtype=float))
    stats["fare_global"] = _median(df["Fare"].to_numpy(dtype=float))
    stats["age_global"] = _median(df["Age"].to_numpy(dtype=float))
    stats["sex_mode"] = _mode(df["Sex"].to_numpy()) or "male"
    stats["embarked_mode"] = _mode(df["Embarked"].to_numpy()) or "S"
    sibsp_mode = _mode(df["SibSp"].to_numpy())
    parch_mode = _mode(df["Parch"].to_numpy())
    stats["sibsp_mode"] = 0.0 if sibsp_mode is None else float(sibsp_mode)
    stats["parch_mode"] = 0.0 if parch_mode is None else float(parch_mode)
    return stats


def _nearest_pclass(fare: float, stats: dict) -> int:
    if np.isnan(fare):
        return 3
    best_pclass, best_gap = 3, 1e18
    for pclass, median in stats["fare_med"].items():
        if np.isnan(median):
            continue
        gap = abs(fare - median)
        if gap < best_gap:
            best_pclass, best_gap = pclass, gap
    return int(best_pclass)


def impute(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = df.copy()
    pclass = out["Pclass"].to_numpy(dtype=float).copy()
    fare = out["Fare"].to_numpy(dtype=float).copy()
    for i in range(len(out)):
        if np.isnan(pclass[i]):
            pclass[i] = _nearest_pclass(fare[i], stats)
    out["Pclass"] = pclass

    for i in range(len(out)):
        if np.isnan(fare[i]):
            filled = stats["fare_med"].get(int(pclass[i]), np.nan)
            fare[i] = stats["fare_global"] if np.isnan(filled) else filled
    out["Fare"] = fare

    age = out["Age"].to_numpy(dtype=float).copy()
    sex = out["Sex"].tolist()
    for i in range(len(out)):
        if sex[i] not in ("male", "female"):
            sex[i] = stats["sex_mode"]
        if np.isnan(age[i]):
            key = (sex[i], int(pclass[i]))
            filled = stats["age_sex_pclass"].get(key, np.nan)
            if np.isnan(filled):
                filled = stats["age_pclass"].get(int(pclass[i]), np.nan)
            if np.isnan(filled):
                filled = stats["age_global"]
            age[i] = filled
    out["Sex"] = sex
    out["Age"] = age

    sibsp = out["SibSp"].to_numpy(dtype=float)
    parch = out["Parch"].to_numpy(dtype=float)
    out["SibSp"] = np.where(np.isnan(sibsp), stats["sibsp_mode"], sibsp)
    out["Parch"] = np.where(np.isnan(parch), stats["parch_mode"], parch)

    embarked = out["Embarked"].tolist()
    out["Embarked"] = [value if value in ("S", "C", "Q") else stats["embarked_mode"] for value in embarked]
    return out


def model_columns(df: pd.DataFrame) -> dict[str, np.ndarray]:
    age = df["Age"].to_numpy(dtype=float)
    fare = np.clip(df["Fare"].to_numpy(dtype=float), 0, None)
    sibsp = df["SibSp"].to_numpy(dtype=float)
    parch = df["Parch"].to_numpy(dtype=float)
    family = sibsp + parch + 1.0
    female = (df["Sex"].to_numpy() == "female").astype(float)
    pclass = df["Pclass"].to_numpy(dtype=int)
    return {
        "age": age,
        "log_fare": np.log1p(fare),
        "log_fare_pp": np.log1p(fare / family),
        "sibsp": sibsp,
        "parch": parch,
        "female": female,
        "pclass_1": (pclass == 1).astype(float),
        "pclass_2": (pclass == 2).astype(float),
        "is_alone": (family == 1).astype(float),
        "has_cabin": (df["Cabin"].fillna("").str.strip() != "").to_numpy(dtype=float),
        "emb_c": (df["Embarked"].to_numpy() == "C").astype(float),
        "emb_q": (df["Embarked"].to_numpy() == "Q").astype(float),
        "age_missing": df["age_missing"].to_numpy(dtype=float),
        "is_child": (age < 16).astype(float),
        "male_child": ((female == 0) & (age < 16)).astype(float),
        "female_p1": ((female == 1) & (pclass == 1)).astype(float),
        "female_p2": ((female == 1) & (pclass == 2)).astype(float),
        "family": family,
        "age_sq": age * age,
        "male_p1": ((female == 0) & (pclass == 1)).astype(float),
        "female_p3": ((female == 1) & (pclass == 3)).astype(float),
        "deck_a": np.array([1.0 if str(c).strip()[:1].upper() == "A" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_b": np.array([1.0 if str(c).strip()[:1].upper() == "B" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_c": np.array([1.0 if str(c).strip()[:1].upper() == "C" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_d": np.array([1.0 if str(c).strip()[:1].upper() == "D" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_e": np.array([1.0 if str(c).strip()[:1].upper() == "E" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_f": np.array([1.0 if str(c).strip()[:1].upper() == "F" else 0.0 for c in df["Cabin"].fillna("")]),
        "deck_g": np.array([1.0 if str(c).strip()[:1].upper() == "G" else 0.0 for c in df["Cabin"].fillna("")]),
    }


def fit_scaler(cols: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    scaler = {}
    for name in SCALE_COLS:
        values = cols[name]
        std = float(values.std())
        scaler[name] = (float(values.mean()), std if std > 1e-8 else 1.0)
    return scaler


def design_matrix(cols: dict[str, np.ndarray], scaler: dict, feature_set: str) -> np.ndarray:
    names = FEATURE_SETS[feature_set]
    columns = [np.ones(len(cols["age"]))]
    for name in names:
        values = cols[name]
        if name in scaler:
            mean, std = scaler[name]
            values = (values - mean) / std
        columns.append(values)
    return np.column_stack(columns)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def loss_of(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    prob = np.clip(sigmoid(X @ w), 1e-12, 1 - 1e-12)
    nll = -np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob))
    reg = 0.5 * lam * np.sum(w[1:] ** 2)
    return float(nll + reg)


def gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    prob = sigmoid(X @ w)
    grad = X.T @ (prob - y) / len(y)
    grad[1:] += lam * w[1:]
    return grad


def fit_gd(
    X: np.ndarray,
    y: np.ndarray,
    method: str,
    lr: float,
    epochs: int,
    batch_size: int,
    lam: float,
    decay: float,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[float]]:
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    weights: list[np.ndarray] = []
    losses: list[float] = []
    n = len(y)
    for epoch in range(epochs):
        step = lr / (1.0 + decay * epoch)
        if method == "bgd":
            w = w - step * gradient(X, y, w, lam)
        elif method == "sgd":
            for i in rng.permutation(n):
                w = w - step * gradient(X[i : i + 1], y[i : i + 1], w, lam)
        elif method == "mini":
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = order[start : start + batch_size]
                w = w - step * gradient(X[batch], y[batch], w, lam)
        else:
            raise ValueError(method)
        weights.append(w.copy())
        losses.append(loss_of(X, y, w, lam))
    return weights, losses


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return sigmoid(X @ w)


def stratified_folds(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(k)]
    for label in (0, 1):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        for pos, row in enumerate(idx):
            buckets[pos % k].append(int(row))
    folds = [np.array(sorted(bucket)) for bucket in buckets]
    splits = []
    for hold in range(k):
        val = folds[hold]
        train = np.concatenate([folds[i] for i in range(k) if i != hold])
        splits.append((train, val))
    return splits


def prepare_fold(rule_df: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray, feature_set: str):
    stats = fit_stats(rule_df.iloc[train_idx])
    train_df = impute(rule_df.iloc[train_idx], stats)
    val_df = impute(rule_df.iloc[val_idx], stats)
    train_cols = model_columns(train_df)
    scaler = fit_scaler(train_cols)
    X_train = design_matrix(train_cols, scaler, feature_set)
    X_val = design_matrix(model_columns(val_df), scaler, feature_set)
    return X_train, X_val


def best_threshold(prob: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best_t, best_acc = 0.5, -1.0
    for threshold in np.linspace(0.30, 0.70, 41):
        acc = float(np.mean((prob >= threshold).astype(int) == y))
        if acc > best_acc:
            best_t, best_acc = float(threshold), acc
    return best_t, best_acc


def cross_validate(rule_df: pd.DataFrame, y: np.ndarray, config: dict) -> dict:
    folds = stratified_folds(y)
    epoch_hits = np.zeros(config["epochs"])
    epoch_count = 0
    fold_probs = []
    for train_idx, val_idx in folds:
        X_train, X_val = prepare_fold(rule_df, train_idx, val_idx, config["feature_set"])
        y_train, y_val = y[train_idx], y[val_idx]
        weights, _ = fit_gd(
            X_train,
            y_train,
            config["method"],
            config["lr"],
            config["epochs"],
            config["batch_size"],
            config["lam"],
            config["decay"],
            seed=42,
        )
        correct = []
        probs = []
        for w in weights:
            prob = predict_proba(X_val, w)
            probs.append(prob)
            correct.append(np.mean((prob >= 0.5).astype(int) == y_val))
        epoch_hits += np.asarray(correct)
        epoch_count += 1
        fold_probs.append((val_idx, np.vstack(probs)))
    mean_acc = epoch_hits / epoch_count
    best_epoch = int(np.argmax(mean_acc))
    oof = np.zeros(len(y))
    for val_idx, probs in fold_probs:
        oof[val_idx] = probs[best_epoch]
    threshold, oof_acc = best_threshold(oof, y)
    return {
        "epoch": best_epoch + 1,
        "cv_acc_05": float(mean_acc[best_epoch]),
        "threshold": threshold,
        "oof_acc": oof_acc,
        "oof": oof,
    }


def search_configs(rule_df: pd.DataFrame, y: np.ndarray) -> list[dict]:
    configs = []
    for lam in (0.0, 0.01, 0.1):
        for feature_set in ("base", "extra"):
            for lr in (0.5, 1.0, 2.0):
                configs.append(
                    dict(method="bgd", lr=lr, epochs=250, batch_size=len(y), lam=lam, decay=0.0, feature_set=feature_set)
                )
            for lr in (0.02, 0.05, 0.1):
                configs.append(
                    dict(method="sgd", lr=lr, epochs=30, batch_size=1, lam=lam, decay=0.05, feature_set=feature_set)
                )
            for lr in (0.15, 0.4, 0.8):
                configs.append(
                    dict(method="mini", lr=lr, epochs=80, batch_size=32, lam=lam, decay=0.02, feature_set=feature_set)
                )
    results = []
    for i, config in enumerate(configs, start=1):
        print(
            f"[{i:02d}/{len(configs)}] {config['method']} lr={config['lr']} lam={config['lam']} feats={config['feature_set']}",
            flush=True,
        )
        scored = cross_validate(rule_df, y, config)
        results.append({**config, **{k: v for k, v in scored.items() if k != "oof"}, "oof": scored["oof"]})
        print(
            f"    epoch={scored['epoch']} cv@0.5={scored['cv_acc_05']:.4f} "
            f"oof={scored['oof_acc']:.4f} t={scored['threshold']:.2f}",
            flush=True,
        )
    return results


def fmt_num(value: float, decimals: int) -> str:
    value = round(float(value), decimals)
    if abs(value - round(value)) < 10 ** (-decimals):
        return str(int(round(value)))
    text = f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return text


def save_cleaned(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(ORIG_COLS)
        for row in df.itertuples(index=False):
            writer.writerow(
                [
                    int(row.Survived),
                    int(row.Pclass),
                    row.Sex,
                    fmt_num(row.Age, 2),
                    int(row.SibSp),
                    int(row.Parch),
                    fmt_num(row.Fare, 4),
                    row.Cabin,
                    row.Embarked,
                ]
            )


def train_full(df: pd.DataFrame, y: np.ndarray, config: dict, epochs: int):
    cols = model_columns(df)
    scaler = fit_scaler(cols)
    X = design_matrix(cols, scaler, config["feature_set"])
    weights, losses = fit_gd(
        X,
        y,
        config["method"],
        config["lr"],
        epochs,
        config["batch_size"],
        config["lam"],
        config["decay"],
        seed=42,
    )
    return weights, losses, scaler


def transform_test(df: pd.DataFrame, scaler: dict, feature_set: str) -> np.ndarray:
    return design_matrix(model_columns(df), scaler, feature_set)


def plot_curves(histories: dict[str, list[float]], path: Path) -> None:
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(8.2, 5.2), dpi=140)
    styles = {
        "bgd": ("批量梯度下降 BGD", "#1f77b4"),
        "sgd": ("随机梯度下降 SGD", "#ff7f0e"),
        "mini": ("小批量梯度下降 Mini-batch", "#2ca02c"),
    }
    for key, (label, color) in styles.items():
        series = histories[key]
        plt.plot(np.arange(1, len(series) + 1), series, label=label, color=color, linewidth=1.8)
    plt.xlabel("遍历训练集的轮数（epoch）")
    plt.ylabel("训练集交叉熵损失")
    plt.title("三种梯度下降的损失下降曲线")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def config_line(config: dict) -> str:
    return (
        f"{config['method']} lr={config['lr']} decay={config['decay']} lam={config['lam']} "
        f"batch={config['batch_size']} feats={config['feature_set']} epoch={config['epoch']} "
        f"threshold={config['threshold']:.2f} oof_acc={config['oof_acc']:.4f}"
    )


def main() -> None:
    train_raw = read_table(TRAIN_PATH)
    test_raw = read_table(TEST_PATH)
    train_rule, train_log = rule_clean(train_raw, has_label=True)
    test_rule, test_log = rule_clean(test_raw, has_label=False)
    y = train_rule["Survived"].to_numpy(dtype=float)

    print("searching hyperparameters...", flush=True)
    results = search_configs(train_rule, y)
    by_method = {}
    for method in ("bgd", "sgd", "mini"):
        by_method[method] = max((item for item in results if item["method"] == method), key=lambda item: item["oof_acc"])
    best = max(results, key=lambda item: item["oof_acc"])

    # 三条曲线使用同一套特征和正则，学习率仍取各方法在该约束下的最优，损失才可比。
    locked = []
    for method in ("bgd", "sgd", "mini"):
        pool = [
            item
            for item in results
            if item["method"] == method
            and item["feature_set"] == best["feature_set"]
            and item["lam"] == best["lam"]
        ]
        locked.append(max(pool, key=lambda item: item["oof_acc"]))

    stats = fit_stats(train_rule)
    train_clean = impute(train_rule, stats)
    test_clean = impute(test_rule, stats)
    save_cleaned(train_clean, CLEAN_PATH)

    plot_epochs = {"bgd": 250, "sgd": 30, "mini": 80}
    histories = {}
    chosen_models = {}
    for config in locked:
        epochs = plot_epochs[config["method"]]
        weights, losses, scaler = train_full(train_clean, y, config, epochs)
        use_epoch = min(config["epoch"], epochs)
        histories[config["method"]] = losses
        chosen_models[config["method"]] = (weights[use_epoch - 1], scaler, use_epoch, losses)
    plot_curves(histories, CURVE_PATH)
    with HISTORY_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "epoch", "loss"])
        for method, series in histories.items():
            for epoch, value in enumerate(series, start=1):
                writer.writerow([method, epoch, f"{value:.8f}"])

    w, scaler, _, _ = chosen_models[best["method"]]
    # 若最优配置的训练轮数少于作图轮数，提交仍使用交叉验证选中的那一轮参数。
    test_x = transform_test(test_clean, scaler, best["feature_set"])
    prob = predict_proba(test_x, w)
    pred = (prob >= best["threshold"]).astype(int)
    SUBMIT_PATH.write_text("\n".join(str(int(v)) for v in pred) + "\n", encoding="utf-8")

    train_x = design_matrix(model_columns(train_clean), scaler, best["feature_set"])
    train_prob = predict_proba(train_x, w)
    train_acc = float(np.mean((train_prob >= best["threshold"]).astype(int) == y))
    majority = float(np.mean(y == 0))

    lines = [
        f"train_rows={len(train_raw)} test_rows={len(test_raw)}",
        f"positive_rate={y.mean():.4f} majority_acc={majority:.4f}",
        "train_clean_log=" + ", ".join(f"{k}:{v}" for k, v in sorted(train_log.items())),
        "test_clean_log=" + ", ".join(f"{k}:{v}" for k, v in sorted(test_log.items())),
        "best=" + config_line(best),
        f"train_acc={train_acc:.4f}",
        f"submit_positive={int(pred.sum())}/{len(pred)}",
    ]
    for config in locked:
        end_loss = histories[config["method"]][-1]
        start_loss = histories[config["method"]][0]
        lines.append(
            "curve="
            + config_line(config)
            + f" loss_epoch1={start_loss:.4f} loss_last={end_loss:.4f}"
        )
    for method, config in by_method.items():
        lines.append("method_best=" + config_line(config))
    RESULT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
