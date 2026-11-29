"""Development-only matched edits and descriptive associations for the frozen lexical model."""

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models import AFFECT, FORWARDING, STYLE_NAMES, character_counts, clean_text, lexical_logits
from train_models import SEED, dump_json

RESULTS = Path("results")


def paired_edit_interval(difference, families, repeats=2000):
    names, codes = np.unique(families, return_inverse=True)
    totals = np.bincount(codes, weights=difference)
    sizes = np.bincount(codes)
    rng = np.random.default_rng(SEED)
    means = np.empty(repeats)
    for k in range(repeats):
        sampled = rng.integers(len(names), size=len(names))
        means[k] = totals[sampled].sum() / sizes[sampled].sum()
    return np.quantile(means, [0.025, 0.975]).tolist()


def run():
    df = pd.read_csv(RESULTS / "predictions.tsv.gz", sep="\t", dtype={"id": str, "group": str})
    messages = pd.read_csv(
        "data/processed/messages.tsv.gz", sep="\t", keep_default_na=False, dtype={"id": str}
    )
    # Use only out-of-fold predictions for within-label training associations.
    train = df[df.split == "train"]
    associations = {
        str(label): {
            name: float(spearmanr(subset.A, subset["input_" + name]).statistic)
            for name in STYLE_NAMES
        }
        for label, subset in train.groupby("label")
    }
    dev = df[df.split == "dev"].merge(messages[["id", "text"]], validate="one_to_one")
    cleaned = dev.text.map(clean_text)
    bundle = joblib.load(RESULTS / "classifier.joblib")
    _, scaler, estimator = bundle["heads"]["A"]
    edits = {
        "exclamation": (re.compile(r"!"), "."),
        "question": (re.compile(r"\?"), "."),
        "affect": (AFFECT, " "),
        "forwarding": (FORWARDING, " "),
    }
    results = {}
    for name, (pattern, replacement) in edits.items():
        chosen = cleaned.map(lambda t: bool(pattern.search(t)))
        original = cleaned[chosen]
        variants = original.map(lambda t: " ".join(pattern.sub(replacement, t).split()))
        logits = lexical_logits(bundle["lexical"], character_counts(variants))
        probs = estimator.predict_proba(scaler.transform(logits[:, None]))[:, 1]
        before = dev.A[chosen].to_numpy()
        difference = before - probs
        results[name] = {
            "messages": len(probs),
            "families": int(dev.group[chosen].nunique()),
            "before_minus_after_mean": float(difference.mean()),
            "before_minus_after_median": float(np.median(difference)),
            "before_minus_after_mean_ci95": paired_edit_interval(difference, dev.group[chosen]),
            "before_mean": float(before.mean()),
            "after_mean": float(probs.mean()),
        }
    test = df[df.split == "test"]
    original = test.A >= test.class_cutoff
    full = test.C >= test.class_cutoff
    flips = {}
    for key in ["all", "punctuation", "affect", "forwarding"]:
        subset = np.full(len(test), True) if key == "all" else test["input_" + key].to_numpy() > 0
        changed = (full.to_numpy() != original.to_numpy()) & subset
        flips[key] = {
            "size": int(subset.sum()),
            "flipped": int(changed.sum()),
            "fixed": int(((full == test.label) & changed).sum()),
            "broke": int(((full != test.label) & changed).sum()),
        }
    out = {
        "training_oof_spearman_by_label": associations,
        "dev_matched_edits": results,
        "test_classification_flips_A_to_C": flips,
    }
    dump_json(RESULTS / "cue_diagnostic.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
