"""
程式用途：主實驗與消融實驗共用的工具（讀資料、切折、字元特徵、存讀檔）。

主要流程：這個檔案不執行實驗，只提供函式給 layer1.py、layer2.py 使用。

設計重點：切折（split_groups）、指標（statistics）、文字清理與文風特徵（clean_text、style_values）
都直接 import 夥伴 scripts/ 裡的函式，不自己重寫，確保每個新模型和夥伴的 A/B/C 用的是
同一組 5 折、同一套指標、同一個分類門檻，比較才公平。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer

ROOT = Path(__file__).resolve().parents[2]  # 這個檔案在 main_experiments/code/，往上兩層是 repo 根目錄
sys.path.insert(0, str(ROOT / "scripts"))

from models import HASH_SIZE, STYLE_NAMES, clean_text, style_values  # noqa: E402
from train_models import SEED, split_groups, statistics  # noqa: E402

DATA = ROOT / "data/processed/messages.tsv.gz"
OUT = ROOT / "results/main_exp"
PARTNER_RESULTS = ROOT / "results"

__all__ = [
    "HASH_SIZE",
    "OUT",
    "PARTNER_RESULTS",
    "ROOT",
    "SEED",
    "STYLE_NAMES",
    "char_counts",
    "final_partition",
    "load_corpus",
    "outer_folds",
    "read_json",
    "split_groups",
    "statistics",
    "write_json",
]


# 讀夥伴整理好的語料，並算出清理後文字與 4 個文風特徵（長度、標點、情緒詞、轉傳）
def load_corpus():
    frame = pd.read_csv(
        DATA, sep="\t", keep_default_na=False, dtype={"id": str, "group": str, "text": str}
    )
    assert frame.id.is_unique and set(frame.split) == {"train", "dev", "test"}
    clean = [clean_text(text) for text in frame.text]
    style = np.array([style_values(text) for text in clean])
    return frame, clean, style


# 字元 n-gram 計數；參數和夥伴的 character_counts 相同，只多開放 n-gram 長度可調
# （ngram=(1, 3) 時結果和夥伴完全一樣）
def char_counts(clean_texts, ngram):
    vectorizer = HashingVectorizer(
        analyzer="char",
        ngram_range=tuple(ngram),
        n_features=HASH_SIZE,
        norm=None,
        binary=False,
        lowercase=False,
        alternate_sign=False,
        dtype=np.float32,
    )
    return vectorizer.transform(clean_texts)


# 外層 5 折：和夥伴 train_models.py 的切法一模一樣（只用 train，同一家族不跨折）
# 回傳的是整個 frame 的列號，方便直接取特徵與標籤
def outer_folds(frame):
    train_idx = np.flatnonzero(frame.split == "train")
    labels = frame.label.to_numpy()[train_idx]
    groups = frame.group.to_numpy()[train_idx]
    return [(train_idx[fit], train_idx[valid]) for fit, valid in split_groups(labels, groups, 5)]


# 最終模型：用整個 train fit，對 dev + test 打分數（和夥伴 train_models.py 的 final fit 相同）
def final_partition(frame):
    return np.flatnonzero(frame.split == "train"), np.flatnonzero(frame.split != "train")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())
