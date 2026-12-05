"""
程式用途：第 1 層「文字模型」的巢狀交叉驗證，以及最終模型（用整個 train fit、對 dev + test 打分數）。
  第 1 層讀整則訊息的字元片段，輸出一個「文字分數」（越高越像謠言）。
  這支程式只產生分數，不讀 dev / test 的標籤；指標由 layer2.py 計算。
  可選模型：
    lr        logistic regression（夥伴用的模型，這裡把超參數範圍放大）
    nb        naive Bayes（multinomial / complement 兩種）
    svm       線性 SVM
    gbm       先用 SVD 把字元特徵壓到幾百維，再用 gradient boosting（作業要求的 strong baseline 類型）
    lr_check  完全照夥伴的超參數範圍與選參方式，用來確認這套程式能重現夥伴的數字

主要流程（6 個「分區」，各做一次：外層 5 折 + 最終模型）：
  外層第 k 折：fit 部分 = 其餘 4 折，apply 部分 = 第 k 折
  final     ：fit 部分 = 整個 train，apply 部分 = dev + test（和夥伴 train_models.py 的 final fit 相同）
  每個分區：
  1. fit 部分再切 3 個內層折；每組超參數都在內層訓練折 fit、在內層驗證折打分數
  2. 依內層平均分數選出最佳超參數
     （新模型看 AUC：第 1 層只負責排序，分類門檻交給第 2 層；lr_check 照夥伴看 macro-F1）
  3. 最佳超參數在內層驗證折打出的分數 = fit 部分的「折外分數」，給第 2 層當輸入
     （每則訊息的分數都來自沒看過它的模型，避免洩漏）
  4. 用最佳超參數在整個 fit 部分重新 fit，對 apply 部分打分數
  5. 存檔到 results/main_exp/layer1/<model>/：fold<k>.npz / final.npz（分數）與同名 .json（選參紀錄）
     json 最後才寫，當作「這個分區已完成」的記號；重跑時已完成的分區會跳過

用法：python main_experiments/code/layer1.py --model lr --jobs 6
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC

from common import (
    OUT,
    SEED,
    char_counts,
    final_partition,
    load_corpus,
    outer_folds,
    split_groups,
    write_json,
)
from models import C_GRID, WEIGHTING_GRID, signed_nb_weights, weight_matrix

NGRAMS = [(1, 2), (1, 3), (1, 4)]


# 把字元計數轉成模型的輸入；IDF、NB 權重、SVD 都只用 fit 那部分的資料估計（防洩漏）
#   input = counts：原始計數（naive Bayes 用）
#   input = tfidf / nb_tfidf：和夥伴相同的 TF-IDF，nb_tfidf 再乘上 NB 權重
#   svd：有設定時再壓縮成幾百維（gradient boosting 用）
def text_features(params, counts, y_fit, fit_rows, apply_rows):
    matrix = counts[tuple(params["ngram"])]
    x_fit, x_apply = matrix[fit_rows], matrix[apply_rows]
    if params["input"] == "counts":
        return x_fit, x_apply
    tfidf = TfidfTransformer(sublinear_tf=True)
    f_fit = tfidf.fit_transform(x_fit)
    f_apply = tfidf.transform(x_apply)
    if params["input"] == "nb_tfidf":
        weights = signed_nb_weights(x_fit, y_fit)
        f_fit, f_apply = weight_matrix(f_fit, weights), weight_matrix(f_apply, weights)
    if params.get("svd"):
        svd = TruncatedSVD(params["svd"], random_state=SEED).fit(f_fit)
        f_fit, f_apply = svd.transform(f_fit), svd.transform(f_apply)
    return f_fit, f_apply


# ---- 各模型：fit 後回傳 [(實際用的超參數, 連續分數)]（分數越高越像謠言）----
# 多數模型一次 fit 只得到一組結果；gbm 一次 fit 可以取出好幾個樹數的結果，所以統一回傳串列


# LR 設定和夥伴 models.lexical_estimator 相同，只多了 class_weight 可調
def score_lr(params, x_fit, y_fit, x_apply):
    model = LogisticRegression(
        C=params["c"],
        solver="liblinear",
        dual=True,
        max_iter=600,
        random_state=2605,
        tol=1e-4,
        class_weight=params["class_weight"],
    )
    return [(params, model.fit(x_fit, y_fit).decision_function(x_apply))]


def score_svm(params, x_fit, y_fit, x_apply):
    model = LinearSVC(C=params["c"], dual=True, max_iter=5000, random_state=SEED)
    return [(params, model.fit(x_fit, y_fit).decision_function(x_apply))]


# naive Bayes 的分數 = 兩類對數似然的差（log odds）
def score_nb(params, x_fit, y_fit, x_apply):
    kind = MultinomialNB if params["type"] == "multinomial" else ComplementNB
    joint = kind(alpha=params["alpha"]).fit(x_fit, y_fit).predict_joint_log_proba(x_apply)
    return [(params, joint[:, 1] - joint[:, 0])]


# gradient boosting：max_iter 可以是好幾個樹數（例如 (200, 500, 1000)）。
# 只 fit 最多棵樹的那一次，再用 staged_decision_function 取出前 200、500 棵樹時的分數；
# 沒有 early stopping 時，這和分別 fit 200、500 棵樹的結果完全相同（已實測差異 0），但省下重複訓練的時間
def score_gbm(params, x_fit, y_fit, x_apply):
    rounds = params["max_iter"] if isinstance(params["max_iter"], tuple) else (params["max_iter"],)
    model = HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        max_iter=max(rounds),
        early_stopping=False,
        random_state=SEED,
    ).fit(x_fit, y_fit)
    return [
        ({**params, "max_iter": i}, scores)
        for i, scores in enumerate(model.staged_decision_function(x_apply), start=1)
        if i in rounds
    ]


# 每個模型的超參數範圍：features = 特徵相關的參數，models = 模型本身的參數
# 同一組 features 只算一次特徵，再試所有 models 參數（省時間）
SPECS = {
    "lr_check": {
        "features": [{"ngram": (1, 3), "input": w} for w in WEIGHTING_GRID],
        "models": [{"c": c, "class_weight": None} for c in C_GRID],
        "score": score_lr,
        "criterion": "prior_f1",
    },
    "lr": {
        "features": [{"ngram": n, "input": w} for n in NGRAMS for w in ("tfidf", "nb_tfidf")],
        "models": [
            {"c": c, "class_weight": cw}
            for c in (0.5, 1, 2, 4, 8, 16, 32)
            for cw in (None, "balanced")
        ],
        "score": score_lr,
        "criterion": "auc",
    },
    "svm": {
        "features": [{"ngram": n, "input": w} for n in NGRAMS for w in ("tfidf", "nb_tfidf")],
        "models": [{"c": c} for c in (0.03, 0.1, 0.3, 1, 3)],
        "score": score_svm,
        "criterion": "auc",
    },
    "nb": {
        "features": [{"ngram": n, "input": w} for n in NGRAMS for w in ("counts", "tfidf")],
        "models": [
            {"type": t, "alpha": a}
            for t in ("multinomial", "complement")
            for a in (0.01, 0.03, 0.1, 0.3, 1.0)
        ],
        "score": score_nb,
        "criterion": "auc",
    },
    # 第一版範圍（SVD 100/300、葉子 15/31、樹 200/500）的最佳值全落在邊緣，所以每個方向再往外擴一格
    "gbm": {
        "features": [{"ngram": (1, 3), "input": "tfidf", "svd": d} for d in (100, 300, 500)],
        "models": [
            {"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": (200, 500, 1000)}
            for lr in (0.05, 0.1)
            for leaves in (15, 31, 63)
        ],
        "score": score_gbm,
        "criterion": "auc",
    },
}


# 選參標準：auc（新模型）或 prior_f1（夥伴的做法：logit 轉機率後以訓練部分謠言比例為門檻算 macro-F1）
def criterion(name, y_valid, scores, y_fit):
    if name == "auc":
        return float(roc_auc_score(y_valid, scores))
    predicted = expit(scores) >= y_fit.mean()
    return float(f1_score(y_valid, predicted, average="macro"))


# 在 fit_rows 上用內層 3 折選超參數；回傳 fit_rows 的折外分數、apply_rows 的分數、選參紀錄
def run_partition(spec, counts, labels, groups, fit_rows, apply_rows):
    y_fit = labels[fit_rows]
    # 每組超參數一筆紀錄（依第一次出現的順序）：內層各折分數 + 折外分數
    combos = {}
    for inner_fit, inner_valid in split_groups(y_fit, groups[fit_rows], 3):
        for f_index, f_params in enumerate(spec["features"]):
            x_fit, x_valid = text_features(
                f_params, counts, y_fit[inner_fit], fit_rows[inner_fit], fit_rows[inner_valid]
            )
            for m_params in spec["models"]:
                for used, scores in spec["score"](m_params, x_fit, y_fit[inner_fit], x_valid):
                    key = (f_index, repr(sorted(used.items())))
                    entry = combos.setdefault(
                        key,
                        {"features": f_params, "model": used, "inner_scores": [], "oof": np.empty(len(fit_rows))},
                    )
                    entry["oof"][inner_valid] = scores
                    entry["inner_scores"].append(
                        criterion(spec["criterion"], y_fit[inner_valid], scores, y_fit[inner_fit])
                    )
    # 平均分數最高者勝；同分時取範圍裡排前面的（和夥伴的 max() 行為一致）
    best = max(combos.values(), key=lambda e: np.mean(e["inner_scores"]))
    x_fit, x_apply = text_features(best["features"], counts, y_fit, fit_rows, apply_rows)
    [(_, apply_scores)] = spec["score"](best["model"], x_fit, y_fit, x_apply)
    grid = [
        {"features": e["features"], "model": e["model"], "inner_scores": e["inner_scores"],
         "mean": float(np.mean(e["inner_scores"]))}
        for e in combos.values()
    ]
    return best["oof"], apply_scores, {"features": best["features"], "model": best["model"]}, grid


# 跑一個分區（外層第 k 折或 final）並存檔
def run_fold(name, part, counts, labels, groups, fit_rows, valid_rows, out_dir):
    started = time.monotonic()
    spec = SPECS[name]
    oof, valid_scores, chosen, grid = run_partition(
        spec, counts, labels, groups, fit_rows, valid_rows
    )
    np.savez_compressed(
        out_dir / f"{part}.npz",
        fit_rows=fit_rows,
        oof=oof,
        valid_rows=valid_rows,
        valid_scores=valid_scores,
    )
    seconds = time.monotonic() - started
    write_json(
        out_dir / f"{part}.json",
        {
            "model": name,
            "partition": part,
            "criterion": spec["criterion"],
            "chosen": chosen,
            "grid": grid,
            "seconds": seconds,
        },
    )
    print(f"{name} {part} done in {seconds:.0f}s, chosen {chosen}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(SPECS))
    parser.add_argument("--jobs", type=int, default=6, help="同時跑幾個分區")
    parser.add_argument("--threads", type=int, default=4, help="每個分區可用的執行緒數")
    args = parser.parse_args()

    frame, clean, _ = load_corpus()
    spec = SPECS[args.model]
    counts = {n: char_counts(clean, n) for n in sorted({tuple(f["ngram"]) for f in spec["features"]})}
    labels = frame.label.to_numpy()
    groups = frame.group.to_numpy()
    out_dir = OUT / "layer1" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6 個分區：外層 5 折 + final；已完成（json 存在）的跳過
    partitions = [(f"fold{k}", fit, valid) for k, (fit, valid) in enumerate(outer_folds(frame))]
    partitions.append(("final", *final_partition(frame)))
    todo = [p for p in partitions if not (out_dir / f"{p[0]}.json").exists()]
    print(f"{args.model}: {[p[0] for p in todo]} to run", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=args.threads):
        Parallel(n_jobs=max(1, min(args.jobs, len(todo))))(
            delayed(run_fold)(args.model, part, counts, labels, groups, fit_rows, valid_rows, out_dir)
            for part, fit_rows, valid_rows in todo
        )
    print(f"{args.model}: all partitions finished", flush=True)


if __name__ == "__main__":
    # 平行處理的子程序要靠「模組名稱」找到函式，所以改從 layer1 模組呼叫 main()，
    # 而不是直接用 __main__ 裡的函式（那樣子程序會找不到 expit 等函式而失敗）
    import layer1

    layer1.main()
