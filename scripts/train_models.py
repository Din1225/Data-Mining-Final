"""Fit and compare classifiers. External test labels are never used by fitting or tuning."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from models import (
    C_GRID,
    FEATURE_NAMES,
    HASH_SIZE,
    STYLE_NAMES,
    WEIGHTING_GRID,
    character_counts,
    clean_text,
    fit_heads,
    fit_lexical,
    head_probabilities,
    lexical_estimator,
    lexical_logits,
    signed_nb_weights,
    style_values,
    weight_matrix,
)

SEED = 2605
MODELS = ["majority", "length", "style", "A", "B", "C"]


def dump_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def precision_at_budget(labels, score, fraction=0.2):
    """Expected precision in ceil(q*n) positions under uniform ties at the boundary."""
    k = int(np.ceil(fraction * len(labels)))
    cutoff = np.partition(score, -k)[-k]
    higher = score > cutoff
    tied = score == cutoff
    return float((labels[higher].sum() + (k - higher.sum()) * labels[tied].mean()) / k)


def statistics(labels, score, cutoff, majority=False):
    predicted = score >= (0.5 if majority else cutoff)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    by_class = f1_score(labels, predicted, average=None, labels=[0, 1], zero_division=0)
    return {
        "macro_f1": float(by_class.mean()),
        "f1_factual": float(by_class[0]),
        "f1_misinfo": float(by_class[1]),
        "precision20": precision_at_budget(labels, score),
        "average_precision": float(average_precision_score(labels, score)),
        "roc_auc": float(roc_auc_score(labels, score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def split_groups(labels, groups, k):
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    folds = list(cv.split(np.zeros(len(labels)), labels, groups))
    for train, valid in folds:
        assert not set(groups[train]) & set(groups[valid])
    return folds


def select_and_crossfit(counts, labels, groups):
    """Inner out-of-fold upstream predictions furnish honest inputs for a downstream head."""
    grid = [(w, c) for w in WEIGHTING_GRID for c in C_GRID]
    scores = {key: [] for key in grid}
    predictions = {key: np.empty(len(labels)) for key in grid}
    for train, valid in split_groups(labels, groups, 3):
        y_train = labels[train]
        x_train, x_valid = counts[train], counts[valid]
        tfidf = TfidfTransformer(sublinear_tf=True)
        train_features = tfidf.fit_transform(x_train)
        valid_features = tfidf.transform(x_valid)
        for weighting in WEIGHTING_GRID:
            weights = signed_nb_weights(x_train, y_train) if weighting == "nb_tfidf" else None
            weighted_train = weight_matrix(train_features, weights)
            weighted_valid = weight_matrix(valid_features, weights)
            for c in C_GRID:
                estimator = lexical_estimator(c).fit(weighted_train, y_train)
                logits = estimator.decision_function(weighted_valid)
                predicted = expit(logits) >= y_train.mean()
                scores[weighting, c].append(
                    float(f1_score(labels[valid], predicted, average="macro"))
                )
                predictions[weighting, c][valid] = logits
    winner = max(grid, key=lambda key: np.mean(scores[key]))
    tuning = [
        {
            "weighting": w,
            "c": c,
            "fold_macro_f1": scores[w, c],
            "mean": float(np.mean(scores[w, c])),
        }
        for w, c in grid
    ]
    return winner, predictions[winner], tuning


def fit_predict(train_counts, train_style, labels, groups, evaluation_counts, evaluation_style):
    winner, oof_logits, tuning = select_and_crossfit(train_counts, labels, groups)
    lexical = fit_lexical(train_counts, labels, *winner)
    lexical_scores = lexical_logits(lexical, evaluation_counts)
    oof_features = np.column_stack((oof_logits, train_style))
    evaluation_features = np.column_stack((lexical_scores, evaluation_style))
    heads = fit_heads(oof_features, labels)
    prevalence = float(labels.mean())
    bundle = {"lexical": lexical, "heads": heads, "prevalence": prevalence}
    info = {
        "chosen": {"weighting": winner[0], "c": winner[1]},
        "grid": tuning,
        "selected_B": [FEATURE_NAMES[j] for j in heads["B"][0]],
        "cutoff": prevalence,
    }
    return (
        head_probabilities(heads, evaluation_features, prevalence),
        evaluation_features,
        oof_features,
        info,
        bundle,
    )


def summarise_eda(style, labels):
    """All correlations and binned label frequencies below describe only the training partition."""
    association = {
        name: float(spearmanr(style[:, j], labels).statistic) for j, name in enumerate(STYLE_NAMES)
    }
    redundancy = pd.DataFrame(style, columns=STYLE_NAMES).corr(method="spearman").to_dict()
    binned = {}
    for j, name in enumerate(STYLE_NAMES):
        numbers = style[:, j]
        if name == "length":
            # Quartiles chosen from the training sample, with exact empirical cutpoints saved.
            edges = np.quantile(numbers, [0.25, 0.5, 0.75]).tolist()
            codes = np.searchsorted(edges, numbers, side="right")
        else:
            edges = [0.0]
            codes = (numbers > 0).astype(int)
        rows = []
        for level in sorted(set(codes)):
            sample = labels[codes == level]
            rows.append({"bin": int(level), "n": len(sample), "misinfo_rate": float(sample.mean())})
        binned[name] = {"edges": edges, "rows": rows}
    return {
        "spearman_with_label": association,
        "spearman_matrix": redundancy,
        "binned_target": binned,
        "class_prevalence": float(labels.mean()),
        "n": len(labels),
    }


def run(input_path, output_path):
    started = time.monotonic()
    output_path.mkdir(parents=True, exist_ok=True)
    messages = pd.read_csv(
        input_path, sep="\t", keep_default_na=False, dtype={"id": str, "group": str, "text": str}
    )
    assert messages.id.is_unique and set(messages.split) == {"train", "dev", "test"}
    assert (messages.groupby("group").split.nunique() == 1).all()
    train_idx = np.flatnonzero(messages.split == "train")
    held_idx = np.flatnonzero(messages.split != "train")
    train_y = messages.label.to_numpy()[train_idx]
    groups = messages.group.to_numpy()[train_idx]
    clean = [clean_text(msg) for msg in messages.text]
    style = np.array([style_values(msg) for msg in clean])
    eda = summarise_eda(style[train_idx], train_y)
    dump_json(output_path / "eda.json", eda)
    print("Wrote training exploration; hashing messages", len(messages), flush=True)
    counts = character_counts(clean)
    print("Character counts", counts.shape, counts.nnz, flush=True)
    train_counts = counts[train_idx]
    train_style = style[train_idx]
    results = messages[["id", "group", "split", "label"]].copy()
    columns = MODELS + [f"input_{name}" for name in FEATURE_NAMES] + ["class_cutoff"]
    for col in columns:
        results[col] = np.nan
    results["fold"] = -1
    fold_metrics, fold_design = [], []
    for fold, (train, valid) in enumerate(split_groups(train_y, groups, 5)):
        print("Starting outer fold", fold + 1, flush=True)
        probabilities, inputs, _, info, _ = fit_predict(
            train_counts[train],
            train_style[train],
            train_y[train],
            groups[train],
            train_counts[valid],
            train_style[valid],
        )
        row_idx = train_idx[valid]
        results.loc[row_idx, "fold"] = fold
        results.loc[row_idx, "class_cutoff"] = info["cutoff"]
        results.loc[row_idx, [f"input_{s}" for s in FEATURE_NAMES]] = inputs
        for name, scores in probabilities.items():
            results.loc[row_idx, name] = scores
            fold_metrics.append(
                {
                    "fold": fold,
                    "model": name,
                    **statistics(train_y[valid], scores, info["cutoff"], name == "majority"),
                }
            )
        fold_design.append(info)
        print("Finished fold", fold + 1, info["chosen"], time.monotonic() - started, flush=True)
    print("Fitting final model", flush=True)
    probabilities, inputs, oof_inputs, info, bundle = fit_predict(
        train_counts,
        train_style,
        train_y,
        groups,
        counts[held_idx],
        style[held_idx],
    )
    results.loc[held_idx, "class_cutoff"] = info["cutoff"]
    results.loc[held_idx, [f"input_{s}" for s in FEATURE_NAMES]] = inputs
    for name, scores in probabilities.items():
        results.loc[held_idx, name] = scores
    assert not results.isna().any().any()
    # Frozen artifact and design are written before held-out performance is calculated.
    joblib.dump(bundle, output_path / "classifier.joblib", compress=3)
    dump_json(
        output_path / "tuning.json",
        {"outer_folds": fold_design, "final": info, "hash_buckets": HASH_SIZE, "seed": SEED},
    )
    results.to_csv(output_path / "predictions.tsv.gz", sep="\t", index=False)
    train_inputs = pd.DataFrame(oof_inputs, columns=FEATURE_NAMES)
    train_inputs.insert(0, "id", messages.id.to_numpy()[train_idx])
    train_inputs.to_csv(output_path / "stack_training_inputs.tsv.gz", sep="\t", index=False)
    frame = pd.DataFrame(fold_metrics)
    frame.to_csv(output_path / "fold_metrics.tsv", sep="\t", index=False)
    averages = {}
    for name in MODELS:
        subset = frame.loc[frame.model == name]
        averages[name] = {
            metric: {"mean": float(subset[metric].mean()), "sd": float(subset[metric].std(ddof=1))}
            for metric in (
                "macro_f1",
                "f1_factual",
                "f1_misinfo",
                "precision20",
                "roc_auc",
                "average_precision",
            )
        }
    summary = {
        "cv": averages,
        "chosen_lexical": info["chosen"],
        "selected_B": info["selected_B"],
        "classification_cutoff": info["cutoff"],
        "operating_precision_goal": 0.9,
        "review_budget_fraction": 0.2,
    }
    for partition in ["dev", "test"]:
        subset = results[results.split == partition]
        summary[partition] = {
            name: statistics(
                subset.label.to_numpy(), subset[name].to_numpy(), info["cutoff"], name == "majority"
            )
            for name in MODELS
        }
    dump_json(output_path / "model_summary.json", summary)
    print(json.dumps(summary["test"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/messages.tsv.gz"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.input, args.output)
