"""
程式用途：量每個文字模型（用 final 選中的超參數）的成本，給主實驗的「成本／效益」表用。
  預設單執行緒，讓各模型在同一條件下比較；數字是共用 server 上的實測值，只看相對大小。

主要流程：
  1. 讀語料，取出 train（33,985 則）與 test（9,710 則）
  2. 每個文字模型：讀 layer1/<model>/final.json 選中的設定，依序計時
       訓練：字元計數（train）→ TF-IDF／NB 權重／SVD 的 fit → 模型 fit
       預測：字元計數（test）→ 特徵轉換 → 模型打分數
  3. 和 layer1 final.npz 存的 test 分數比對（證明量的就是正式結果用的模型）
     線性模型與 naive Bayes 必須完全相同；gbm 只記錄差異、排序相關係數與兩邊的 test AUC
     （gbm 的 SVD 與樹模型在不同執行緒數下浮點數加總順序不同，結果可能不完全相同）
  4. 另外量 4 個文風特徵的計算時間（Set C 需要）
  5. 寫到 results/main_exp/timing.json；調參時間（nested CV，平行執行的實際經過時間）直接取自 final.json

用法：python main_experiments/code/timing.py
      python main_experiments/code/timing.py --threads 2 --models gbm --out timing_gbm_2threads.json（檢查 gbm 差異的來源）
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from common import OUT, SEED, char_counts, final_partition, load_corpus, read_json, write_json
from models import clean_text, signed_nb_weights, style_values, weight_matrix

MODELS = ["lr_check", "lr", "svm", "nb", "gbm"]


# 依模型名稱和選中的參數建立分類器；設定和 layer1.py 的 score_* 完全相同
def estimator(model, p):
    if model in ("lr_check", "lr"):
        return LogisticRegression(C=p["c"], solver="liblinear", dual=True, max_iter=600,
                                  random_state=2605, tol=1e-4, class_weight=p["class_weight"])
    if model == "svm":
        return LinearSVC(C=p["c"], dual=True, max_iter=5000, random_state=SEED)
    if model == "nb":
        return (MultinomialNB if p["type"] == "multinomial" else ComplementNB)(alpha=p["alpha"])
    return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                          max_iter=p["max_iter"], early_stopping=False, random_state=SEED)


# 模型打分數；naive Bayes 用兩類對數似然的差，其他用 decision_function（和 layer1.py 相同）
def score(model, fitted, x):
    if model == "nb":
        joint = fitted.predict_joint_log_proba(x)
        return joint[:, 1] - joint[:, 0]
    return fitted.decision_function(x)


# 一個模型：計時訓練與預測，並回傳 test 分數供比對
def time_model(model, f, p, train_texts, y_train, test_texts):
    clock = {}
    start = time.perf_counter()
    x_train = char_counts(train_texts, f["ngram"])
    clock["hash_train"] = time.perf_counter() - start

    # 訓練：特徵轉換的 fit（TF-IDF、NB 權重、SVD）+ 模型 fit
    start = time.perf_counter()
    tfidf, weights, svd = None, None, None
    features = x_train
    if f["input"] != "counts":
        tfidf = TfidfTransformer(sublinear_tf=True).fit(x_train)
        features = tfidf.transform(x_train)
        if f["input"] == "nb_tfidf":
            weights = signed_nb_weights(x_train, y_train)
            features = weight_matrix(features, weights)
        if f.get("svd"):
            svd = TruncatedSVD(f["svd"], random_state=SEED).fit(features)
            features = svd.transform(features)
    clock["features_fit"] = time.perf_counter() - start
    start = time.perf_counter()
    fitted = estimator(model, p).fit(features, y_train)
    clock["model_fit"] = time.perf_counter() - start

    # 預測：test 訊息的字元計數 → 同一套轉換 → 打分數
    start = time.perf_counter()
    x_test = char_counts(test_texts, f["ngram"])
    if tfidf is not None:
        x_test = tfidf.transform(x_test)
        if weights is not None:
            x_test = weight_matrix(x_test, weights)
        if svd is not None:
            x_test = svd.transform(x_test)
    scores = score(model, fitted, x_test)
    clock["predict"] = time.perf_counter() - start
    return clock, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--out", default="timing.json")
    args = parser.parse_args()
    # 限制 BLAS 與 OpenMP（樹模型）的執行緒數；整個量測都在這個範圍內
    with threadpool_limits(limits=args.threads):
        measure(args)


def measure(args):
    frame, clean, _ = load_corpus()
    train_rows, held_rows = final_partition(frame)
    test_rows = held_rows[frame.split.to_numpy()[held_rows] == "test"]
    train_texts = [clean[i] for i in train_rows]
    test_texts = [clean[i] for i in test_rows]
    y_train = frame.label.to_numpy()[train_rows]
    result = {"n_train": len(train_rows), "n_test": len(test_rows), "threads": args.threads, "models": {}}

    for model in args.models:
        final = read_json(OUT / "layer1" / model / "final.json")
        f, p = final["chosen"]["features"], final["chosen"]["model"]
        clock, scores = time_model(model, f, p, train_texts, y_train, test_texts)
        saved = np.load(OUT / "layer1" / model / "final.npz")
        position = {row: i for i, row in enumerate(saved["valid_rows"])}
        reference = saved["valid_scores"][[position[row] for row in test_rows]]
        gap = float(np.abs(scores - reference).max())
        rank_corr = float(spearmanr(scores, reference).statistic)
        assert gap < 1e-6 or model == "gbm", f"{model} 分數和正式結果不同（{gap}）"
        # gbm 只記錄差異大小：兩邊在 test 上的 AUC（只用來說明可重現程度，不拿來做任何選擇）
        y_test = frame.label.to_numpy()[test_rows]
        auc_pair = [float(roc_auc_score(y_test, scores)), float(roc_auc_score(y_test, reference))]
        result["models"][model] = {
            "chosen": final["chosen"],
            "settings_searched": len(final["grid"]),
            "search_seconds_parallel_wall": final["seconds"],
            "train_seconds": clock["hash_train"] + clock["features_fit"] + clock["model_fit"],
            "predict_ms_per_message": 1000 * clock["predict"] / len(test_rows),
            "detail_seconds": clock,
            "max_score_gap_vs_saved": gap,
            "rank_corr_vs_saved": rank_corr,
            "test_auc_this_run_vs_saved": auc_pair,
        }
        print(model, {k: round(v, 2) for k, v in clock.items()}, "gap", gap, "rank corr", rank_corr, "auc", auc_pair, flush=True)

    # 所有模型共用的文字清理，以及 Set C 額外需要的 4 個文風線索（每則訊息的毫秒數）
    start = time.perf_counter()
    cleaned = [clean_text(text) for text in frame.text.to_numpy()[test_rows]]
    result["clean_ms_per_message"] = 1000 * (time.perf_counter() - start) / len(test_rows)
    start = time.perf_counter()
    for text in cleaned:
        style_values(text)
    result["style_ms_per_message"] = 1000 * (time.perf_counter() - start) / len(test_rows)
    write_json(OUT / args.out, result)
    print("TIMING_DONE", result["clean_ms_per_message"], result["style_ms_per_message"], flush=True)


if __name__ == "__main__":
    main()
