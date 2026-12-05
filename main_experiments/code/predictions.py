"""
程式用途：輸出逐則訊息的預測結果（作業要求的「實際預測結果」）與代表性例子，到 main_experiments/predictions/。

主要流程：
  1. 讀 results/main_exp/final/held_predictions.tsv.gz（最終模型對 dev / test 每則訊息的謠言機率）
  2. 主實驗表的每個系統（tables.MAIN_ROWS）各輸出 3 欄：
       <名稱>_prob  謠言機率
       <名稱>_pred  預測類別（1 = 謠言；機率 ≥ 門檻，門檻 = train 的謠言比例，和夥伴相同）
       <名稱>_rank  審核佇列名次（1 = 最可疑；名次 ≤ 前 20% 的訊息進入審核佇列）
  3. 寫 test_predictions.tsv.gz、dev_predictions.tsv.gz、methods.tsv（欄名、系統代號、表上名稱對照）
  4. 例子：ours（Set C）在 test 上最有把握的對與錯，4 種情況各 3 則（同一家族只取一則），
     附 GBM 與 stacking 的機率對照，以及訊息開頭 80 字（Cofacts 資料，CC BY-SA 4.0）

用法：python main_experiments/code/predictions.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT, load_corpus
from tables import DELIVER, MAIN_ROWS

EXAMPLES_PER_CASE = 3
PREVIEW_CHARS = 80


# 一個分區（dev 或 test）的預測檔：每個系統的機率、預測類別、佇列名次
def prediction_frame(held, partition):
    part = held[held.split == partition].reset_index(drop=True)
    out = part[["id", "group", "label"]].copy()
    budget = int(np.ceil(0.2 * len(part)))
    for system, short, _, _ in MAIN_ROWS:
        prob = part[system].to_numpy()
        cutoff = 0.5 if system == "majority" else part.class_cutoff.to_numpy()
        out[f"{short}_prob"] = prob
        out[f"{short}_pred"] = (prob >= cutoff).astype(int)
        out[f"{short}_rank"] = pd.Series(-prob).rank(method="min").astype(int).to_numpy()
    out.attrs["budget"] = budget
    return out


# ours 最有把握的對與錯：依機率排序後，每個家族只留第一則，取前幾則
def examples(test, texts):
    cases = [
        ("Correct: misinformation scored highest", test.label == 1, False),
        ("Correct: factual message scored lowest", test.label == 0, True),
        ("False alarm: factual message scored highest", test.label == 0, False),
        ("Miss: misinformation scored lowest", test.label == 1, True),
    ]
    rows = []
    for case, mask, ascending in cases:
        picked = (test[mask].sort_values("ours_C_prob", ascending=ascending, kind="stable")
                  .drop_duplicates("group").head(EXAMPLES_PER_CASE))
        for _, r in picked.iterrows():
            text = " ".join(texts[r.id].split())
            rows.append({
                "case": case, "id": r.id, "label": "misinformation" if r.label else "factual",
                "ours_C_prob": r.ours_C_prob, "ours_C_rank": r.ours_C_rank,
                "gbm_prob": r.gbm_prob, "ens_stack_prob": r.ens_stack_prob,
                "chars": len(texts[r.id]), "text_start": text[:PREVIEW_CHARS],
            })
    return pd.DataFrame(rows)


def main():
    out_dir = DELIVER / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    held = pd.read_csv(OUT / "final" / "held_predictions.tsv.gz", sep="\t", dtype={"id": str, "group": str})
    print("classification cutoff (training misinformation rate):", held.class_cutoff.iloc[0])

    for partition in ("test", "dev"):
        frame = prediction_frame(held, partition)
        frame.to_csv(out_dir / f"{partition}_predictions.tsv.gz", sep="\t", index=False, float_format="%.6f")
        print(partition, len(frame), "messages; review queue =", frame.attrs["budget"])
        if partition == "test":
            test = frame

    pd.DataFrame(
        [{"column": short, "system": system, "label": label, "role": role} for system, short, label, role in MAIN_ROWS]
    ).to_csv(out_dir / "methods.tsv", sep="\t", index=False)

    corpus, _, _ = load_corpus()
    texts = dict(zip(corpus.id, corpus.text))
    cases = examples(test, texts)
    cases.to_csv(out_dir / "examples.tsv", sep="\t", index=False, float_format="%.4f")
    print(cases.drop(columns="text_start").to_string())


if __name__ == "__main__":
    main()
