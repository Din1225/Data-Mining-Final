"""Evaluate frozen Chinese encoder vectors on the same family folds as the character models.

Prepare cross-fitted lexical inputs with --prepare-folds, run encode_bge.py locally,
then run this file without arguments. Each classifier uses the training positive
rate as its decision threshold and the highest-scoring fifth as the review queue.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from encode_bge import CACHE, INPUT, ROOT, digest
from evaluate_models import RankedQueue, grouped_confusion, macro_confusion
from models import STYLE_NAMES, character_counts, clean_text, fit_lexical, lexical_logits
from train_models import SEED, dump_json, split_groups, statistics

RESULTS = ROOT / "results"
LEX_CACHE = CACHE / "bge_fold_lexical.npz"
SYSTEMS = ["embedding", "embedding_style", "embedding_lexical", "embedding_lexical_style"]


def load_frame():
    data = pd.read_csv(
        INPUT,
        sep="\t",
        usecols=["id", "text", "label", "split", "group"],
        dtype={"id": str, "group": str},
        keep_default_na=False,
    )
    pred = pd.read_csv(RESULTS / "predictions.tsv.gz", sep="\t", dtype={"id": str, "group": str})
    frame = data.merge(
        pred, on=["id", "label", "split", "group"], how="left", validate="one_to_one", sort=False
    )
    assert frame.id.tolist() == data.id.tolist() and frame.fold.notna().all()
    return frame


def prepare_folds():
    frame = load_frame()
    train = frame[frame.split == "train"].reset_index(drop=True)
    counts = character_counts([clean_text(s) for s in train.text])
    y, groups = train.label.to_numpy(), train.group.to_numpy()
    design = json.loads((RESULTS / "tuning.json").read_text())
    cache = {"ids": train.id.to_numpy(dtype=str), "tuning_sha256": digest(RESULTS / "tuning.json")}
    for fold in range(5):
        train_idx = np.flatnonzero(train.fold != fold)
        chosen = design["outer_folds"][fold]["chosen"]
        lexical = np.zeros(len(train_idx))
        for fit, val in split_groups(y[train_idx], groups[train_idx], 3):
            fitted = fit_lexical(
                counts[train_idx[fit]], y[train_idx[fit]], chosen["weighting"], chosen["c"]
            )
            lexical[val] = lexical_logits(fitted, counts[train_idx[val]])
        cache["lex_" + str(fold)] = lexical
        cache["idx_" + str(fold)] = train_idx
        print("Prepared lexical inputs for fold", fold + 1, flush=True)
    np.savez_compressed(LEX_CACHE, **cache)


def four_heads(h_train, lexical_train, style_train, y_train, h_eval, lexical_eval, style_eval):
    scores = {}
    for system in SYSTEMS:
        train, valid = [h_train], [h_eval]
        if "lexical" in system:
            train.append(lexical_train[:, None])
            valid.append(lexical_eval[:, None])
        if "style" in system:
            train.append(style_train)
            valid.append(style_eval)
        train, valid = np.column_stack(train), np.column_stack(valid)
        scaler = StandardScaler().fit(train)
        model = LogisticRegression(C=1, max_iter=800, tol=1e-5, random_state=SEED)
        model.fit(scaler.transform(train), y_train)
        scores[system] = model.predict_proba(scaler.transform(valid))[:, 1]
    return scores


def paired_intervals(test, repeats=2000):
    y, prior = test.label.to_numpy(), test.class_cutoff.to_numpy()
    names, groups = np.unique(test.group, return_inverse=True)
    n = len(names)
    with_primary = SYSTEMS + ["A", "C"]
    tables = {m: grouped_confusion(y, test[m].to_numpy() >= prior, groups, n) for m in with_primary}
    queues = {m: RankedQueue(test[m].to_numpy(), y) for m in with_primary}
    draws = {m: np.empty((repeats, 2)) for m in with_primary}
    rng = np.random.default_rng(SEED)
    for k in range(repeats):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        row_weights = counts[groups]
        for m in with_primary:
            draws[m][k] = [macro_confusion(counts @ tables[m]), queues[m].precision(row_weights)]
    contrasts = [
        ("embedding_style", "embedding"),
        ("embedding_lexical_style", "embedding_lexical"),
        ("embedding_lexical", "A"),
        ("C", "embedding_lexical"),
    ]
    results = {}
    for a, b in contrasts:
        delta = draws[a] - draws[b]
        ci = np.quantile(delta, [0.025, 0.975], axis=0)
        results[f"{a}_minus_{b}"] = {
            "macro_f1_ci95": ci[:, 0].tolist(),
            "precision20_ci95": ci[:, 1].tolist(),
        }
    return results


def run():
    frame = load_frame()
    embeddings = np.load(CACHE / "bge_embeddings.npy", mmap_mode="r")
    encoder = json.loads((RESULTS / "bge_encoder.json").read_text())
    assert digest(INPUT) == encoder["dataset_sha256"]
    assert digest(CACHE / "bge_embeddings.npy") == encoder["embeddings_sha256"]
    assert embeddings.shape == (len(frame), encoder["dimensions"])
    train_idx = np.flatnonzero(frame.split == "train")
    test_idx = np.flatnonzero(frame.split == "test")
    style = frame[["input_" + k for k in STYLE_NAMES]].to_numpy()
    lexical = frame.input_lexical.to_numpy()
    labels = frame.label.to_numpy()
    folds = frame.fold.to_numpy()
    cv = []
    for m in SYSTEMS:
        frame[m] = np.nan
    with np.load(LEX_CACHE) as cache:
        if str(cache["tuning_sha256"]) != digest(RESULTS / "tuning.json"):
            raise ValueError(
                "The fold cache does not match tuning.json. Run --prepare-folds again."
            )
        assert cache["ids"].tolist() == frame.id.to_numpy()[train_idx].tolist()
        for fold in range(5):
            fit = train_idx[cache["idx_" + str(fold)]]
            if not np.array_equal(fit, train_idx[folds[train_idx] != fold]):
                raise ValueError("The fold assignments changed. Run --prepare-folds again.")
            valid = train_idx[folds[train_idx] == fold]
            assert not set(frame.group.to_numpy()[fit]) & set(frame.group.to_numpy()[valid])
            scores = four_heads(
                embeddings[fit],
                cache["lex_" + str(fold)],
                style[fit],
                labels[fit],
                embeddings[valid],
                lexical[valid],
                style[valid],
            )
            for m in SYSTEMS:
                frame.loc[valid, m] = scores[m]
                cv.append(
                    {
                        "system": m,
                        "fold": fold,
                        **statistics(labels[valid], scores[m], float(labels[fit].mean())),
                    }
                )
    train_inputs = pd.read_csv(
        RESULTS / "stack_training_inputs.tsv.gz", sep="\t", dtype={"id": str}
    )
    assert train_inputs.id.tolist() == frame.id.to_numpy()[train_idx].tolist()
    scores = four_heads(
        embeddings[train_idx],
        train_inputs.lexical.to_numpy(),
        style[train_idx],
        labels[train_idx],
        embeddings[test_idx],
        lexical[test_idx],
        style[test_idx],
    )
    cutoff = float(labels[train_idx].mean())
    test_scores = {}
    for m in SYSTEMS:
        frame.loc[test_idx, m] = scores[m]
        test_scores[m] = statistics(labels[test_idx], scores[m], cutoff)
    predictions = frame.loc[
        frame.split != "dev", ["id", "group", "split", "label", "fold", "class_cutoff", *SYSTEMS]
    ]
    predictions.to_csv(RESULTS / "bge_predictions.tsv.gz", sep="\t", index=False)
    draws = paired_intervals(frame.loc[test_idx])
    cv = pd.DataFrame(cv)
    cv.to_csv(RESULTS / "bge_fold_metrics.tsv", sep="\t", index=False)
    cv_summary = {}
    for m in SYSTEMS:
        part = cv[cv.system == m]
        cv_summary[m] = {
            k: {"mean": float(part[k].mean()), "sd": float(part[k].std(ddof=1))}
            for k in ["macro_f1", "precision20", "roc_auc"]
        }
    output = {
        "encoder": encoder["id"],
        "revision": encoder["revision"],
        "frozen_logistic_C": 1.0,
        "cutoff": cutoff,
        "folds": 5,
        "seed": SEED,
        "standardization": "mean and SD of each coordinate in the fit partition",
        "classify_software": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "bootstrap_families_draws": 2000,
        "cv": cv_summary,
        "test": test_scores,
        "contrasts": draws,
    }
    dump_json(RESULTS / "bge_robustness.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-folds", action="store_true")
    args = p.parse_args()
    if args.prepare_folds:
        prepare_folds()
    else:
        run()
