# -*- coding: utf-8 -*-
"""版本四提交：三种梯度下降概率平均，阈值 0.45，再修正一等舱无舱位男性。"""
from __future__ import annotations

import numpy as np

import titanic_logistic_regression as tlr


def main() -> None:
    train_raw = tlr.read_table(tlr.TRAIN_PATH)
    test_raw = tlr.read_table(tlr.TEST_PATH)
    train_rule, _ = tlr.rule_clean(train_raw, True)
    test_rule, _ = tlr.rule_clean(test_raw, False)
    y = train_rule["Survived"].to_numpy(dtype=float)

    results = tlr.search_configs(train_rule, y)
    extra = [
        item
        for item in results
        if item["feature_set"] == "extra" and item["lam"] == 0.0
    ]
    chosen = {}
    for method in ("bgd", "sgd", "mini"):
        chosen[method] = max((item for item in extra if item["method"] == method), key=lambda item: item["oof_acc"])

    stats = tlr.fit_stats(train_rule)
    train_clean = tlr.impute(train_rule, stats)
    test_clean = tlr.impute(test_rule, stats)

    probs = []
    for method in ("bgd", "sgd", "mini"):
        config = chosen[method]
        weights, _, scaler = tlr.train_full(train_clean, y, config, config["epoch"])
        test_x = tlr.transform_test(test_clean, scaler, "extra")
        probs.append(tlr.predict_proba(test_x, weights[config["epoch"] - 1]))
        print(method, "epoch", config["epoch"], "lr", config["lr"], flush=True)

    ens = np.mean(np.vstack(probs), axis=0)
    pred = (ens >= 0.45).astype(int)

    male = test_clean["Sex"].to_numpy() == "male"
    pclass = test_clean["Pclass"].to_numpy().astype(int)
    cabin = (test_clean["Cabin"].fillna("").astype(str).str.strip() != "").to_numpy()
    pred[male & (pclass == 1) & ~cabin] = 0

    tlr.SUBMIT_PATH.write_text("\n".join(str(int(v)) for v in pred) + "\n", encoding="utf-8")
    print(f"wrote {tlr.SUBMIT_PATH}  survived={int(pred.sum())}/{len(pred)}")


if __name__ == "__main__":
    main()
