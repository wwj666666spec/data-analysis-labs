"""第六版：第五版的模型不变，只在预测时做 logit 调整。

调整为 logit_c - τ * log(π_c)，π_c 是该折训练集的类别比例。
τ = 0 就是原来的预测。epoch 仍按 τ = 0 的验证 Macro-F1 选取，
再在五折上选一个共用的 τ。
"""

import json

import numpy as np
import torch

import baseline_v1 as v1
import baseline_v5 as v5
from baseline_v3 import class_weights

OUT = v1.ROOT / "results" / "baseline_v6.json"
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


@torch.no_grad()
def collect_logits(model, loader, dev):
    model.eval()
    logits, truths = [], []
    for xb, yb in loader:
        logits.append(model(xb.to(dev)).cpu().numpy())
        truths.append(yb.numpy())
    return np.concatenate(logits), np.concatenate(truths)


def train_one_fold(images, labels, val_idx, fold_id: int, dev):
    v1.set_seed(v1.SEED + fold_id)
    mask = np.ones(len(labels), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    weights = class_weights(labels[train_idx]).to(dev)
    counts = np.bincount(labels[train_idx], minlength=10).astype(np.float64)
    prior = counts / counts.sum()

    train_set = v5.PretrainedImageSet(images[train_idx], labels[train_idx], train=True)
    train_eval = v5.PretrainedImageSet(images[train_idx], labels[train_idx], train=False)
    val_set = v5.PretrainedImageSet(images[val_idx], labels[val_idx], train=False)
    train_loader = v5.DataLoader(train_set, batch_size=v1.BATCH, shuffle=True)
    train_eval_loader = v5.DataLoader(train_eval, batch_size=v1.BATCH, shuffle=False)
    val_loader = v5.DataLoader(val_set, batch_size=v1.BATCH, shuffle=False)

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

    best = None
    best_state = None
    for epoch in range(1, v1.EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        y_true, y_pred = v5.predict(model, val_loader, dev)
        f1s = v1.per_class_f1(y_true, y_pred)
        macro = float(np.mean(f1s))
        if best is None or macro > best["val_macro_f1"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = {
                "epoch": epoch,
                "val_macro_f1": macro,
                "per_class_f1": f1s,
                "support": [int(np.sum(y_true == c)) for c in range(10)],
            }
        if epoch % 10 == 0 or epoch == 1:
            print(f"  fold {fold_id} epoch {epoch:02d} val Macro-F1 {macro:.3f}", flush=True)

    model.load_state_dict(best_state)
    logits, y_true = collect_logits(model, val_loader, dev)
    train_logits, train_y = collect_logits(model, train_eval_loader, dev)
    best["train_macro_f1"] = float(np.mean(v1.per_class_f1(train_y, train_logits.argmax(1))))
    best["n_train"] = int(len(train_idx))
    best["n_val"] = int(len(val_idx))
    return best, logits, y_true, prior


def metrics_at_tau(fold_packs, tau):
    per_fold = []
    for pack in fold_packs:
        adjusted = pack["logits"] - tau * np.log(pack["prior"])
        pred = adjusted.argmax(axis=1)
        f1s = v1.per_class_f1(pack["y_true"], pred)
        per_fold.append(f1s)
    per_fold = np.array(per_fold)
    return per_fold.mean(axis=0), per_fold.std(axis=0, ddof=1), per_fold


def main():
    torch.set_num_threads(4)
    dev = v5.device()
    print(f"device {dev}", flush=True)
    images, labels = v1.load_train()
    folds = v1.stratified_folds(labels, v1.N_FOLDS, v1.SEED)
    v5_summary = json.loads((v1.ROOT / "results" / "baseline_v5.json").read_text())

    fold_results = []
    packs = []
    for fold_id, val_idx in enumerate(folds):
        result, logits, y_true, prior = train_one_fold(images, labels, val_idx, fold_id, dev)
        fold_results.append(result)
        packs.append(
            {
                "fold": fold_id,
                "logits": logits,
                "y_true": y_true,
                "prior": prior,
            }
        )
        print(
            f"fold {fold_id}: best epoch {result['epoch']:2d}  "
            f"tau0 Macro-F1 {result['val_macro_f1']:.3f}  "
            f"train Macro-F1 {result['train_macro_f1']:.3f}",
            flush=True,
        )
        if dev.type == "mps":
            torch.mps.empty_cache()

    sweep = []
    for tau in TAUS:
        mean_f1, std_f1, per_fold = metrics_at_tau(packs, tau)
        macro = float(mean_f1.mean())
        sweep.append(
            {
                "tau": tau,
                "mean_macro_f1": round(macro, 4),
                "std_macro_f1": round(float(per_fold.mean(axis=1).std(ddof=1)), 4),
                "per_class_f1_mean": [round(float(v), 4) for v in mean_f1],
                "per_class_f1_std": [round(float(v), 4) for v in std_f1],
                "fold_macro_f1": [round(float(v), 4) for v in per_fold.mean(axis=1)],
                "fold_per_class_f1": [[round(float(v), 4) for v in row] for row in per_fold],
            }
        )
        print(
            f"tau {tau:.2f}  macro {macro:.3f}  "
            f"马 {mean_f1[7]:.3f}  猫 {mean_f1[3]:.3f}  狗 {mean_f1[5]:.3f}  "
            f"汽车 {mean_f1[1]:.3f}  船 {mean_f1[8]:.3f}",
            flush=True,
        )

    selected = max(sweep, key=lambda row: (row["mean_macro_f1"], -row["tau"]))
    baseline = sweep[0]
    summary = {
        "name": "baseline_v6",
        "idea": "第五版模型不变，预测时 logit_c - τ log π_c，τ 在五折验证集上选取",
        "change_from_v5": "post-hoc logit adjustment",
        "selected_tau": selected["tau"],
        "selected_mean_macro_f1": selected["mean_macro_f1"],
        "selected_std_macro_f1": selected["std_macro_f1"],
        "tau0_mean_macro_f1": baseline["mean_macro_f1"],
        "tau0_per_class_f1": baseline["per_class_f1_mean"],
        "selected_per_class_f1": selected["per_class_f1_mean"],
        "selected_per_class_f1_std": selected["per_class_f1_std"],
        "selected_fold_macro_f1": selected["fold_macro_f1"],
        "tau0_fold_macro_f1": baseline["fold_macro_f1"],
        "v5_mean_macro_f1": v5_summary["mean_macro_f1"],
        "v5_per_class_f1": v5_summary["per_class_f1_mean"],
        "class_names": v1.CLASS_NAMES,
        "sweep": sweep,
        "folds": [
            {
                "fold": i,
                "best_epoch": r["epoch"],
                "tau0_macro_f1": round(r["val_macro_f1"], 4),
                "train_macro_f1": round(r["train_macro_f1"], 4),
                "support": r["support"],
                "prior": [round(float(p), 4) for p in packs[i]["prior"]],
            }
            for i, r in enumerate(fold_results)
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        f"selected tau {selected['tau']}  macro {selected['mean_macro_f1']:.3f}  "
        f"tau0 {baseline['mean_macro_f1']:.3f}  saved v5 {v5_summary['mean_macro_f1']:.3f}",
        flush=True,
    )
    for name, new, old in zip(
        v1.CLASS_NAMES, selected["per_class_f1_mean"], baseline["per_class_f1_mean"]
    ):
        print(f"  {name:4}  tau {new:.3f}   tau0 {old:.3f}   delta {new - old:+.3f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
