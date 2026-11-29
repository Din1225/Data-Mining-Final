"""Leakage-safe text and style representation, model fitting and inference.

Run external inference using `python scripts/models.py "MESSAGE" ...` after training.
The five scalar inputs are in FEATURE_NAMES order throughout the project.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["lexical", "length", "punctuation", "affect", "forwarding"]
STYLE_NAMES = FEATURE_NAMES[1:]
C_GRID = (1.0, 8.0)
WEIGHTING_GRID = ("tfidf", "nb_tfidf")
HASH_SIZE = 2**18
DEFAULT_MODEL = Path("results/classifier.joblib")
URL = re.compile(r"(?i)(?:https?://|www\.)[\x21-\x7e]+")
SPACE = re.compile(r"\s+")
EMPHASIS = re.compile(r"[!?]")
# Traditional and simplified spellings form one prespecified, inspectable dictionary.
AFFECT_TERMS = """
震驚 震惊 驚人 惊人 驚嚇 惊吓 可怕 恐怖 嚇人 吓人 憤怒 愤怒 氣憤 气愤
痛心 心痛 可惡 可恶 悲痛 悲傷 悲伤 擔心 担心 害怕 慌張 慌张 恐慌
感動 感动 感人 太棒 太讚 太赞 開心 开心 高興 高兴 驚喜 惊喜
""".split()
AFFECT = re.compile("|".join(sorted(AFFECT_TERMS, key=len, reverse=True)))
FORWARDING = re.compile(
    r"(?:轉[傳發告貼寄]|转[传发告贴寄]|廣[傳發]|广[传发]|"
    r"(?:分享|傳|传|發|发)給(?:大家|親友|家人|朋友|群組|更多人)|"
    r"(?:分享|传|发)给(?:大家|亲友|家人|朋友|群组|更多人)|"
    r"(?:請|请|幫忙|帮忙|務必|务必|趕快|赶快|快快|記得|记得|一起|立即|馬上|马上)分享|"
    r"(?:告訴|告诉|通知|提醒)(?:你的|您的|身邊的|身边的)?(?:親友|亲友|家人|朋友))"
)


def clean_text(value):
    # Mask ASCII URL contents before NFKC, which folds Chinese punctuation into ASCII.
    value = URL.sub(" URL ", value)
    return SPACE.sub(" ", unicodedata.normalize("NFKC", value).casefold()).strip()


def style_values(clean):
    length = max(1, len(clean.replace(" ", "")))
    return [
        np.log1p(length),
        np.log1p(100 * len(EMPHASIS.findall(clean)) / length),
        np.log1p(100 * len(AFFECT.findall(clean)) / length),
        float(bool(FORWARDING.search(clean))),
    ]


def character_counts(clean_texts):
    # Stable feature hashing needs no vocabulary fit; IDF and NB weights are fit per fold.
    vectorizer = HashingVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        n_features=HASH_SIZE,
        norm=None,
        binary=False,
        lowercase=False,
        alternate_sign=False,
        dtype=np.float32,
    )
    return vectorizer.transform(clean_texts)


def prepared(raw_texts):
    clean = [clean_text(str(x)) for x in raw_texts]
    style = np.asarray([style_values(x) for x in clean], dtype=np.float64)
    return character_counts(clean), style


def signed_nb_weights(counts, labels):
    """Smoothed log ratio of class-conditional binary n-gram counts (Wang & Manning)."""
    document_terms = counts.copy()
    document_terms.data.fill(1)
    positive = 1 + np.asarray(document_terms[labels == 1].sum(axis=0), dtype=np.float64).ravel()
    negative = 1 + np.asarray(document_terms[labels == 0].sum(axis=0), dtype=np.float64).ravel()
    ratio = np.log((positive / positive.sum()) / (negative / negative.sum()))
    return ratio.astype(np.float32)


def weight_matrix(matrix, weights):
    if weights is None:
        return matrix
    weighted = matrix.copy()
    weighted.data *= weights[weighted.indices]
    return weighted


def lexical_estimator(c):
    return LogisticRegression(
        C=c, solver="liblinear", dual=True, max_iter=600, random_state=2605, tol=1e-4
    )


def fit_lexical(counts, labels, weighting, c):
    tfidf = TfidfTransformer(sublinear_tf=True)
    features = tfidf.fit_transform(counts)
    weights = signed_nb_weights(counts, labels) if weighting == "nb_tfidf" else None
    estimator = lexical_estimator(c).fit(weight_matrix(features, weights), labels)
    return {"tfidf": tfidf, "weights": weights, "estimator": estimator}


def lexical_logits(model, counts):
    features = model["tfidf"].transform(counts)
    return model["estimator"].decision_function(weight_matrix(features, model["weights"]))


def fit_heads(features, labels):
    ranking = []
    for j in range(features.shape[1]):
        r = spearmanr(features[:, j], labels).statistic if np.ptp(features[:, j]) else 0
        ranking.append(abs(float(r)))
    top = np.argsort(-np.array(ranking), kind="stable")[:2]
    columns = {
        "length": [1],
        "style": [1, 2, 3, 4],
        "A": [0],
        "B": sorted(top.tolist()),
        "C": [0, 1, 2, 3, 4],
    }
    heads = {}
    for name, indexes in columns.items():
        scaler = StandardScaler().fit(features[:, indexes])
        scaled = scaler.transform(features[:, indexes])
        estimator = LogisticRegression(C=1, max_iter=500, random_state=2605).fit(scaled, labels)
        heads[name] = (indexes, scaler, estimator)
    return heads


def head_probabilities(heads, features, prevalence):
    probabilities = {"majority": np.full(len(features), prevalence)}
    for name, (indexes, scaler, estimator) in heads.items():
        probabilities[name] = estimator.predict_proba(scaler.transform(features[:, indexes]))[:, 1]
    return probabilities


def predict_messages(messages, model_path=DEFAULT_MODEL):
    bundle = joblib.load(model_path)
    counts, style = prepared(messages)
    lexical = lexical_logits(bundle["lexical"], counts)
    features = np.column_stack((lexical, style))
    return head_probabilities(bundle["heads"], features, bundle["prevalence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", nargs="+")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    probabilities = predict_messages(args.messages, args.model)
    for name, scores in probabilities.items():
        print(name, *[round(float(score), 5) for score in scores], sep="\t")
