"""Uncertainty, operating slices, conditional feature effects and largest errors."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from models import FEATURE_NAMES
from train_models import SEED, dump_json, precision_at_budget


def macro_confusion(c):
    tn, fp, fn, tp = np.moveaxis(c, -1, 0)
    return tp / np.maximum(2 * tp + fp + fn, 1) + tn / np.maximum(2 * tn + fp + fn, 1)


def grouped_confusion(labels, predictions, group_index, n):
    cell_ids = 2 * labels + predictions.astype(int)
    return np.bincount(4 * group_index + cell_ids, minlength=n * 4).reshape(n, 4)


class RankedQueue:
    """Pre-sort once; bootstrap a whole queue, resolving ties by expected precision."""

    def __init__(self, scores, labels):
        self.order = np.argsort(-scores, kind="stable")
        ordered = scores[self.order]
        self.starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        self.labels = labels[self.order]

    def precision(self, weights):
        w = weights[self.order]
        population = np.add.reduceat(w, self.starts)
        positives = np.add.reduceat(self.labels * w, self.starts)
        k = int(np.ceil(0.2 * w.sum()))
        total = np.cumsum(population)
        cut = np.searchsorted(total, k)
        missing = k - (total[cut] - population[cut])
        return float((positives[:cut].sum() + missing * positives[cut] / population[cut]) / k)


def uncertainty(frame, repeats=2000):
    labels = frame.label.to_numpy()
    groups, g = np.unique(frame.group, return_inverse=True)
    n = len(groups)
    models = ["A", "B", "C"]
    cutoff = frame.class_cutoff.to_numpy()
    tables = {m: grouped_confusion(labels, frame[m].to_numpy() >= cutoff, g, n) for m in models}
    queues = {m: RankedQueue(frame[m].to_numpy(), labels) for m in models}
    bootstrap = {m: np.empty((repeats, 2)) for m in models}
    rng = np.random.default_rng(SEED)
    for k in range(repeats):
        multiplicities = np.bincount(rng.integers(n, size=n), minlength=n)
        w = multiplicities[g]
        for m in models:
            bootstrap[m][k] = [macro_confusion(multiplicities @ tables[m]), queues[m].precision(w)]
    result = {"family_bootstrap_replicates": repeats, "families": n}
    for m in models:
        result[m] = {
            name: np.quantile(bootstrap[m][:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(["macro_f1_ci95", "precision20_ci95"])
        }
    for competitor in ["A", "B"]:
        delta = bootstrap["C"] - bootstrap[competitor]
        diffs = tables["C"] - tables[competitor]
        changed = diffs[np.any(diffs != 0, axis=1)]
        total_c, total_base = tables["C"].sum(axis=0), tables[competitor].sum(axis=0)
        observed = float(macro_confusion(total_c) - macro_confusion(total_base))
        greater, swap_runs = 0, 10000
        for _ in range(swap_runs // 100):
            exchange = rng.integers(2, size=(100, len(changed))) @ changed
            permuted = macro_confusion(total_c - exchange) - macro_confusion(total_base + exchange)
            greater += int(np.sum(np.abs(permuted) >= abs(observed) - 1e-12))
        result[f"C_minus_{competitor}"] = {
            "macro_f1": observed,
            "macro_f1_ci95": np.quantile(delta[:, 0], [0.025, 0.975]).tolist(),
            "precision20": float(
                queues["C"].precision(np.ones(len(frame), dtype=int))
                - queues[competitor].precision(np.ones(len(frame), dtype=int))
            ),
            "precision20_ci95": np.quantile(delta[:, 1], [0.025, 0.975]).tolist(),
            "two_sided_p_family_swap_macro_f1": (greater + 1) / (swap_runs + 1),
            "family_swap_draws": swap_runs,
        }
    return result


def conditional_effects(fit_frame, eval_frame, bundle, repeats=1000):
    # Refitting the five-coefficient head conditions on the cross-fitted lexical score.
    # Standardization is held fixed at its original training mean and standard deviation.
    indexes, scaler, estimator = bundle["heads"]["C"]
    assert indexes == list(range(len(FEATURE_NAMES)))
    train_x = scaler.transform(fit_frame[FEATURE_NAMES].to_numpy())
    test_x = scaler.transform(eval_frame[[f"input_{n}" for n in FEATURE_NAMES]].to_numpy())
    labels = fit_frame.label.to_numpy()
    groups, codes = np.unique(fit_frame.group, return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(SEED)
    coef_samples, risk_samples = [], []

    def interpretation(coef, intercept):
        logit = test_x @ coef + intercept
        moved = expit(logit[:, None] + coef) - expit(logit)[:, None]
        # Forwarding is binary, so its effect compares presence with absence.
        base_forward = logit - coef[-1] * test_x[:, -1]
        centered_zero = -scaler.mean_[-1] / scaler.scale_[-1]
        moved[:, -1] = expit(
            base_forward + coef[-1] * (centered_zero + 1 / scaler.scale_[-1])
        ) - expit(base_forward + coef[-1] * centered_zero)
        return moved.mean(axis=0)

    coef = estimator.coef_[0]
    risks = interpretation(coef, estimator.intercept_[0])
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[codes]
        boot = LogisticRegression(C=1, max_iter=500, random_state=SEED)
        boot.fit(train_x, labels, sample_weight=weights)
        coef_samples.append(boot.coef_[0].copy())
        risk_samples.append(interpretation(boot.coef_[0], boot.intercept_[0]))
    intervals = np.quantile(coef_samples, [0.025, 0.975], axis=0)
    risk_ci = np.quantile(risk_samples, [0.025, 0.975], axis=0)
    return pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "coef_per_sd": coef,
            "coef_lower": intervals[0],
            "coef_upper": intervals[1],
            "odds_ratio_per_sd": np.exp(coef),
            "odds_ratio_lower": np.exp(intervals[0]),
            "odds_ratio_upper": np.exp(intervals[1]),
            "mean_risk_change": risks,
            "risk_lower": risk_ci[0],
            "risk_upper": risk_ci[1],
        }
    )


def slices(train, test):
    median = train.input_length.median()
    groups = {
        "shorter": test.input_length <= median,
        "longer": test.input_length > median,
        "punctuation": test.input_punctuation > 0,
        "no_punctuation": test.input_punctuation == 0,
        "affect": test.input_affect > 0,
        "no_affect": test.input_affect == 0,
        "forwarding": test.input_forwarding > 0,
        "no_forwarding": test.input_forwarding == 0,
    }
    rows = []
    for name, condition in groups.items():
        subset = test.loc[condition]
        row = {"slice": name, "n": len(subset), "positive_rate": subset.label.mean()}
        for model in ["A", "C"]:
            row[f"{model}_macro_f1"] = f1_score(
                subset.label, subset[model] >= subset.class_cutoff, average="macro"
            )
            row[f"{model}_precision20"] = precision_at_budget(
                subset.label.to_numpy(), subset[model].to_numpy()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def run(input_path, output):
    predictions = pd.read_csv(
        output / "predictions.tsv.gz", sep="\t", dtype={"id": str, "group": str}
    )
    train = predictions[predictions.split == "train"].copy()
    test = predictions[predictions.split == "test"].copy()
    dump_json(output / "significance.json", uncertainty(test))
    slices(train, test).to_csv(output / "slices.tsv", sep="\t", index=False)
    stack_inputs = pd.read_csv(output / "stack_training_inputs.tsv.gz", sep="\t", dtype={"id": str})
    fit_frame = train[["id", "group", "label"]].merge(stack_inputs, validate="one_to_one")
    bundle = joblib.load(output / "classifier.joblib")
    effects = conditional_effects(fit_frame, test, bundle)
    effects.to_csv(output / "effects.tsv", sep="\t", index=False)
    messages = pd.read_csv(input_path, sep="\t", keep_default_na=False, dtype={"id": str})
    ranked = test.assign(residual=test.label - test.C).sort_values(
        "residual", key=abs, ascending=False
    )
    ranked["absolute_error_rank"] = np.arange(1, len(ranked) + 1)
    # Distinct families prevent syndicated copies of the same mistake filling the examples.
    ranked = ranked.drop_duplicates(subset="group").head(20)
    ranked = ranked.merge(
        messages[["id", "text", "source_url", "reply_urls"]], validate="one_to_one"
    )
    ranked["excerpt"] = ranked.text.map(
        lambda t: re.sub(r"https?://\S+", "[link]", t).replace("\n", " ")[:220]
    )
    ranked[
        [
            "absolute_error_rank",
            "id",
            "group",
            "label",
            "C",
            "residual",
            "excerpt",
            "source_url",
            "reply_urls",
        ]
    ].to_csv(output / "error_cases.tsv", sep="\t", index=False)
    print(effects.to_string(index=False))
    print((output / "significance.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=Path("data/processed/messages.tsv.gz"), type=Path)
    parser.add_argument("--output", default=Path("results"), type=Path)
    args = parser.parse_args()
    run(args.input, args.output)
