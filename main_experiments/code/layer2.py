"""
程式用途：第 2 層 + ensemble + 消融。預設在外層 5 折 CV 上評估（只用 train，完全不碰 dev / test）；
  加 --final 時改用整個 train fit、在 dev 與 test 上各算一次指標（test 只在所有決定都做完後跑這一次）。
  第 2 層把第 1 層的「文字分數」和 4 個文風特徵（長度、標點、情緒詞、轉傳）組合成最後的謠言機率。

主要流程：
  1. 讀第 1 層各模型每一折的結果：外層訓練部分的折外分數、外層驗證折的分數
  2. 每個外層折，在訓練部分 fit 第 2 層、對驗證折打分數。系統包括：
       baseline      ：全猜謠言、只看長度、只看文風（LR 頭 / 樹模型頭）
       每個文字模型 m ：m:A   只用文字分數
                       m:B1–B4 在訓練部分挑和標籤相關最高的 k 個輸入（作業的 Set B）
                       m:C   文字分數 + 4 個文風特徵（作業的 Set C；夥伴的 C 就是 lr 版本）
                       m:C_gbm 同樣 5 個輸入，第 2 層換成樹模型
                       m:C-xxx 從 C 拿掉一個文風特徵（消融）
       ensemble      ：ens:mean 各模型機率平均；ens:stack 只用各模型文字分數做 stacking；
                       ens:stack+style 再加文風特徵；ens:stack+style_gbm 第 2 層換成樹模型
  3. 用夥伴的 statistics() 算每折指標；分類門檻 = 該折訓練部分的謠言比例（和夥伴相同）
  4. 輸出到 results/main_exp/<tag>/：
       cv_fold_metrics.tsv（每折每系統）、cv_summary.tsv（平均 ± 標準差）、
       cv_predictions.tsv.gz（每則訓練訊息在它所屬驗證折的分數）、head_choices.json（B 挑了哪些、樹模型頭的參數）
  --check：用 lr_check 的結果和夥伴的 results/fold_metrics.tsv 逐折比對，確認這套程式算出一樣的數字
  --final：輸出到 results/main_exp/final/：held_metrics.tsv（dev、test 各系統指標）、
           held_predictions.tsv.gz（每則 dev / test 訊息各系統的機率）、head_choices.json；
           有 lr_check 時自動和夥伴 results/predictions.tsv.gz、model_summary.json 的 dev / test 結果比對

用法：python main_experiments/code/layer2.py --models lr nb svm gbm
      python main_experiments/code/layer2.py --models lr_check --check
      python main_experiments/code/layer2.py --models lr_check lr nb svm gbm --final
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import (
    OUT,
    PARTNER_RESULTS,
    SEED,
    STYLE_NAMES,
    final_partition,
    load_corpus,
    outer_folds,
    read_json,
    split_groups,
    statistics,
    write_json,
)

INPUTS = ["text", *STYLE_NAMES]  # 5 個輸入，順序和夥伴的 FEATURE_NAMES 一致
HEAD_GBM_GRID = [{"max_depth": d, "max_iter": it} for d in (2, 3) for it in (100, 300)]
METRICS = ["macro_f1", "precision20", "roc_auc", "average_precision", "f1_factual", "f1_misinfo"]


# LR 頭：設定和夥伴 models.fit_heads 完全相同（先標準化，C=1）
def head_lr(x_fit, y_fit, x_apply):
    scaler = StandardScaler().fit(x_fit)
    model = LogisticRegression(C=1, max_iter=500, random_state=2605)
    model.fit(scaler.transform(x_fit), y_fit)
    return model.predict_proba(scaler.transform(x_apply))[:, 1]


def gbm(params):
    return HistGradientBoostingClassifier(
        learning_rate=0.05, early_stopping=False, random_state=SEED, **params
    )


# 樹模型頭：在外層訓練部分用內層 3 折（看 AUC）挑深度與樹數，再用整個訓練部分 fit
def head_gbm(x_fit, y_fit, groups_fit, x_apply):
    inner = split_groups(y_fit, groups_fit, 3)

    def inner_auc(params):
        return np.mean(
            [
                roc_auc_score(y_fit[va], gbm(params).fit(x_fit[tr], y_fit[tr]).predict_proba(x_fit[va])[:, 1])
                for tr, va in inner
            ]
        )

    best = max(HEAD_GBM_GRID, key=inner_auc)
    return gbm(best).fit(x_fit, y_fit).predict_proba(x_apply)[:, 1], best


# Set B：依訓練部分的 Spearman 相關（絕對值）挑前 k 個輸入，做法和夥伴 fit_heads 相同
def top_k_columns(x_fit, y_fit, k):
    ranking = []
    for j in range(x_fit.shape[1]):
        r = spearmanr(x_fit[:, j], y_fit).statistic if np.ptp(x_fit[:, j]) else 0
        ranking.append(abs(float(r)))
    return sorted(np.argsort(-np.array(ranking), kind="stable")[:k].tolist())


# 讀第 1 層某模型指定分區（fold0–fold4 或 final）的結果；缺任何一個就停下來，避免用到沒跑完的結果
def load_layer1(model, parts):
    loaded = {}
    for part in parts:
        if not (OUT / "layer1" / model / f"{part}.json").exists():
            raise SystemExit(f"layer1 {model} {part} 還沒跑完")
        data = np.load(OUT / "layer1" / model / f"{part}.npz")
        loaded[part] = {key: data[key] for key in data.files}
    return loaded


# 一個分區（外層第 k 折或 final）：在 fit 部分訓練第 2 層，算出所有系統在 apply 部分的分數
def run_fold(fold, fit_rows, valid_rows, layer1, style, labels, groups, models):
    y_fit, g_fit = labels[fit_rows], groups[fit_rows]
    s_fit, s_valid = style[fit_rows], style[valid_rows]
    scores = {"majority": np.full(len(valid_rows), y_fit.mean())}
    choices = {}

    # baseline：只看長度、只看文風
    scores["length"] = head_lr(s_fit[:, [0]], y_fit, s_valid[:, [0]])
    scores["style"] = head_lr(s_fit, y_fit, s_valid)
    scores["style_gbm"], choices["style_gbm"] = head_gbm(s_fit, y_fit, g_fit, s_valid)

    # 每個文字模型：A、B1–B4、C、C_gbm、C 拿掉一個文風特徵
    for m in models:
        part = layer1[m][fold]
        assert np.array_equal(part["fit_rows"], fit_rows) and np.array_equal(part["valid_rows"], valid_rows)
        x_fit = np.column_stack((part["oof"], s_fit))
        x_valid = np.column_stack((part["valid_scores"], s_valid))
        scores[f"{m}:A"] = head_lr(x_fit[:, [0]], y_fit, x_valid[:, [0]])
        for k in range(1, 5):
            cols = top_k_columns(x_fit, y_fit, k)
            choices[f"{m}:B{k}"] = [INPUTS[c] for c in cols]
            scores[f"{m}:B{k}"] = head_lr(x_fit[:, cols], y_fit, x_valid[:, cols])
        scores[f"{m}:C"] = head_lr(x_fit, y_fit, x_valid)
        scores[f"{m}:C_gbm"], choices[f"{m}:C_gbm"] = head_gbm(x_fit, y_fit, g_fit, x_valid)
        for j, name in enumerate(STYLE_NAMES, start=1):
            keep = [c for c in range(5) if c != j]
            scores[f"{m}:C-{name}"] = head_lr(x_fit[:, keep], y_fit, x_valid[:, keep])

    # ensemble：至少兩個文字模型才做（lr_check 只是驗證用，不算成員）
    members = [m for m in models if m != "lr_check"]
    if len(members) >= 2:
        scores["ens:mean"] = np.mean([scores[f"{m}:A"] for m in members], axis=0)
        t_fit = np.column_stack([layer1[m][fold]["oof"] for m in members])
        t_valid = np.column_stack([layer1[m][fold]["valid_scores"] for m in members])
        scores["ens:stack"] = head_lr(t_fit, y_fit, t_valid)
        # 拿掉一個成員的 stacking：看每個文字模型對 ensemble 的貢獻（判斷慢的成員值不值得留）
        for j, m in enumerate(members):
            keep = [c for c in range(len(members)) if c != j]
            scores[f"ens:stack-{m}"] = head_lr(t_fit[:, keep], y_fit, t_valid[:, keep])
        e_fit, e_valid = np.column_stack((t_fit, s_fit)), np.column_stack((t_valid, s_valid))
        scores["ens:stack+style"] = head_lr(e_fit, y_fit, e_valid)
        scores["ens:stack+style_gbm"], choices["ens:stack+style_gbm"] = head_gbm(
            e_fit, y_fit, g_fit, e_valid
        )

    print(f"{fold}: {len(scores)} systems scored", flush=True)
    return scores, choices


# 各系統的指標；分類門檻 = fit 部分的謠言比例（和夥伴相同），majority 固定用 0.5
def metric_rows(keys, y_true, scores, cutoff):
    return [
        {**keys, "system": name, **statistics(y_true, s, cutoff, name == "majority")}
        for name, s in scores.items()
    ]


# 驗證：lr_check 的結果應該和夥伴 train_models.py 算出的每折指標完全相同
def compare_with_partner(frame, fold_metrics):
    partner = pd.read_csv(PARTNER_RESULTS / "fold_metrics.tsv", sep="\t")
    predictions = pd.read_csv(
        PARTNER_RESULTS / "predictions.tsv.gz", sep="\t", dtype={"id": str}, usecols=["id", "fold"]
    )
    folds = pd.Series(-1, index=frame.id)
    for k, (_, valid_rows) in enumerate(outer_folds(frame)):
        folds.iloc[valid_rows] = k
    same_folds = (predictions.set_index("id").fold.reindex(frame.id) == folds).all()
    print("同一組外層 5 折：", bool(same_folds))
    mapping = {"majority": "majority", "length": "length", "style": "style",
               "lr_check:A": "A", "lr_check:B2": "B", "lr_check:C": "C"}
    ours = fold_metrics[fold_metrics.system.isin(mapping)].assign(model=lambda d: d.system.map(mapping))
    merged = ours.merge(partner, on=["fold", "model"], suffixes=("_ours", "_partner"))
    worst = 0.0
    for metric in METRICS + ["tn", "fp", "fn", "tp"]:
        diff = (merged[f"{metric}_ours"] - merged[f"{metric}_partner"]).abs().max()
        worst = max(worst, float(diff))
        print(f"  {metric:18s} 最大差異 {diff:.2e}")
    ok = same_folds and len(merged) == 30 and worst < 1e-9
    print("CHECK_PASSED" if ok else "CHECK_FAILED", f"（比對 {len(merged)} 列，最大差異 {worst:.2e}）")
    return ok


# 驗證：lr_check 的 final 結果應該和夥伴 train_models.py 的 dev / test 機率與指標完全相同
def compare_final_with_partner(frame, held_rows, scores, metrics):
    mapping = {"majority": "majority", "length": "length", "style": "style",
               "lr_check:A": "A", "lr_check:B2": "B", "lr_check:C": "C"}
    partner = pd.read_csv(PARTNER_RESULTS / "predictions.tsv.gz", sep="\t", dtype={"id": str})
    partner = partner.set_index("id").loc[frame.id.to_numpy()[held_rows]]
    worst = max(float(np.abs(scores[ours] - partner[theirs].to_numpy()).max()) for ours, theirs in mapping.items())
    print(f"dev + test 機率最大差異 {worst:.2e}")
    summary = read_json(PARTNER_RESULTS / "model_summary.json")
    for part in ("dev", "test"):
        for ours, theirs in mapping.items():
            row = metrics[(metrics.partition == part) & (metrics.system == ours)].iloc[0]
            for metric, value in summary[part][theirs].items():
                worst = max(worst, abs(float(row[metric]) - float(value)))
    ok = worst < 1e-9
    print("FINAL_CHECK_PASSED" if ok else "FINAL_CHECK_FAILED", f"（機率與指標最大差異 {worst:.2e}）")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--tag", default=None, help="輸出資料夾名稱，預設 cv（--check 時為 cv_check）")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--final", action="store_true", help="用整個 train fit，在 dev / test 上算指標")
    parser.add_argument("--jobs", type=int, default=5)
    # 第 2 層的樹模型只吃 5–9 個數字，單執行緒最快；多執行緒在機器忙時反而互相卡住（實測 0.6s vs 0.9s）
    parser.add_argument("--threads", type=int, default=1, help="每個子程序可用的執行緒數")
    args = parser.parse_args()
    out_dir = OUT / (args.tag or ("final" if args.final else "cv_check" if args.check else "cv"))
    out_dir.mkdir(parents=True, exist_ok=True)

    frame, _, style = load_corpus()
    labels, groups = frame.label.to_numpy(), frame.group.to_numpy()
    if args.final:
        raise SystemExit(run_final(args, frame, style, labels, groups, out_dir))

    parts = [f"fold{k}" for k in range(5)]
    layer1 = {m: load_layer1(m, parts) for m in args.models}
    folds = outer_folds(frame)
    with parallel_config(backend="loky", inner_max_num_threads=args.threads):
        results = Parallel(n_jobs=args.jobs)(
            delayed(run_fold)(part, fit_rows, valid_rows, layer1, style, labels, groups, args.models)
            for part, (fit_rows, valid_rows) in zip(parts, folds)
        )

    # 每折指標與平均 ± 標準差
    fold_metrics = pd.DataFrame(
        [
            row
            for k, ((fit_rows, valid_rows), (scores, _)) in enumerate(zip(folds, results))
            for row in metric_rows({"fold": k}, labels[valid_rows], scores, labels[fit_rows].mean())
        ]
    )
    fold_metrics.to_csv(out_dir / "cv_fold_metrics.tsv", sep="\t", index=False)
    order = list(dict.fromkeys(fold_metrics.system))
    summary = fold_metrics.groupby("system", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.loc[order].to_csv(out_dir / "cv_summary.tsv", sep="\t", float_format="%.6f")

    # 每則訓練訊息在它所屬驗證折的分數（之後做切片分析、挑例子用）
    train_rows = np.flatnonzero(frame.split == "train")
    preds = frame.loc[train_rows, ["id", "group", "label"]].copy()
    preds["fold"] = -1
    for k, ((_, valid_rows), (scores, _)) in enumerate(zip(folds, results)):
        preds.loc[valid_rows, "fold"] = k
        for name, s in scores.items():
            preds.loc[valid_rows, name] = s
    preds.to_csv(out_dir / "cv_predictions.tsv.gz", sep="\t", index=False, float_format="%.6g")
    write_json(out_dir / "head_choices.json", {part: c for part, (_, c) in zip(parts, results)})

    print(summary.loc[order, ["macro_f1_mean", "macro_f1_std", "roc_auc_mean", "precision20_mean"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    if args.check:
        raise SystemExit(0 if compare_with_partner(frame, fold_metrics) else 1)


# 最終模型：第 2 層用整個 train（第 1 層 final 分區的折外分數）fit，對 dev + test 打分數，各算一次指標
def run_final(args, frame, style, labels, groups, out_dir):
    layer1 = {m: load_layer1(m, ["final"]) for m in args.models}
    fit_rows, held_rows = final_partition(frame)
    with parallel_config(backend="loky", inner_max_num_threads=args.threads):
        scores, choices = run_fold("final", fit_rows, held_rows, layer1, style, labels, groups, args.models)
    held_split = frame.split.to_numpy()[held_rows]
    cutoff = labels[fit_rows].mean()
    metrics = pd.DataFrame(
        [
            row
            for part in ("dev", "test")
            for row in metric_rows(
                {"partition": part},
                labels[held_rows][held_split == part],
                {name: s[held_split == part] for name, s in scores.items()},
                cutoff,
            )
        ]
    )
    metrics.to_csv(out_dir / "held_metrics.tsv", sep="\t", index=False, float_format="%.6f")
    preds = frame.loc[held_rows, ["id", "group", "split", "label"]].copy()
    for name, s in scores.items():
        preds[name] = s
    preds["class_cutoff"] = cutoff
    preds.to_csv(out_dir / "held_predictions.tsv.gz", sep="\t", index=False, float_format="%.6g")
    write_json(out_dir / "head_choices.json", {"final": choices})
    test = metrics[metrics.partition == "test"].set_index("system")
    print(test[["macro_f1", "roc_auc", "precision20"]].to_string(float_format=lambda v: f"{v:.4f}"))
    if "lr_check" in args.models:
        return 0 if compare_final_with_partner(frame, held_rows, scores, metrics) else 1
    return 0


if __name__ == "__main__":
    # 平行處理的子程序要靠「模組名稱」找到函式，所以改從 layer2 模組呼叫 main()，
    # 而不是直接用 __main__ 裡的函式（那樣子程序會找不到 expit 等函式而失敗）
    import layer2

    layer2.main()
