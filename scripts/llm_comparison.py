"""Compare a classifier's score alone and with a local language model's pressure rating.

The default uses the fixed ratings distributed with this repository. To use a
new local scoring run, pass --ratings results/llm_ratings.tsv. Both estimators
train on the same 256 development families and score the same 384 test families.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_models import precision_at_budget

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
REFERENCE = ROOT / "data/reference/llm_ratings.tsv"
KEYS = ["id", "split", "group"]


def comparison(ratings_path):
    ratings = pd.read_csv(ratings_path, sep="\t", dtype={"id": str, "group": str}).sort_values("id")
    expected = pd.read_csv(REFERENCE, sep="\t", usecols=KEYS, dtype={"id": str, "group": str})
    if (
        not ratings[KEYS]
        .reset_index(drop=True)
        .equals(expected[KEYS].sort_values("id").reset_index(drop=True))
    ):
        raise ValueError("The ratings must match the IDs and splits in the 640-message panel.")
    if not ratings.pressure.isin([0, 1, 2, 3]).all():
        raise ValueError("Every pressure rating must be an integer from 0 to 3.")
    predictions = pd.read_csv(
        OUT / "predictions.tsv.gz",
        sep="\t",
        usecols=KEYS + ["label", "C"],
        dtype={"id": str, "group": str},
    )
    panel = ratings.merge(predictions, on=KEYS, validate="one_to_one")
    if not panel.group.is_unique or panel.split.value_counts().to_dict() != {
        "dev": 256,
        "test": 384,
    }:
        raise ValueError(
            "The predictions do not cover the required disjoint development and test families."
        )
    panel["base_logit"] = logit(panel.C)
    train = panel.loc[panel.split == "dev"]
    test = panel.loc[panel.split == "test"].copy()
    labels = test.label.to_numpy()
    cutoff = float(train.label.mean())
    budget = int(np.ceil(0.2 * len(test)))
    metrics = {}
    features = {"control": ["base_logit"], "with_pressure": ["base_logit", "pressure"]}
    for name, columns in features.items():
        head = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        head.fit(train[columns], train.label)
        scores = head.predict_proba(test[columns])[:, 1]
        test[name] = scores
        queue_precision = precision_at_budget(labels, scores)
        metrics[name] = {
            "auc": float(roc_auc_score(labels, scores)),
            "macro_f1": float(f1_score(labels, scores >= cutoff, average="macro")),
            "precision20": queue_precision,
            "expected_positives_in_queue": queue_precision * budget,
        }
    # Exactly one message represents each family, so a row draw resamples a whole family.
    rng = np.random.default_rng(1905)
    control, with_pressure = test.control.to_numpy(), test.with_pressure.to_numpy()
    draws = []
    for _ in range(2000):
        sampled = rng.choice(len(labels), len(labels), replace=True)
        draws.append(
            roc_auc_score(labels[sampled], with_pressure[sampled])
            - roc_auc_score(labels[sampled], control[sampled])
        )
    result = {
        "fit_n": len(train),
        "test_n": len(test),
        "train_base_rate": cutoff,
        "test_base_rate": float(labels.mean()),
        "queue_size": budget,
        "test_ratings": test.pressure.value_counts().sort_index().to_dict(),
        "metrics": metrics,
        "delta_auc": metrics["with_pressure"]["auc"] - metrics["control"]["auc"],
        "delta_auc_ci": np.quantile(draws, [0.025, 0.975]).tolist(),
    }
    (OUT / "llm_comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    test[["id", "label", "pressure", "control", "with_pressure"]].to_csv(
        OUT / "llm_predictions.tsv", sep="\t", index=False
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratings",
        type=Path,
        default=REFERENCE,
        help="TSV of pressure ratings for the same fixed family sample",
    )
    comparison(parser.parse_args().ratings)
