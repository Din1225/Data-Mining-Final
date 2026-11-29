"""Backtest new 2026 families using only pre-2026, date-audited training labels."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from evaluate_models import RankedQueue, grouped_confusion, macro_confusion
from models import prepared, fit_heads, fit_lexical, lexical_logits, head_probabilities
from prepare_cofacts import ROOT, rows
from train_models import SEED, dump_json, split_groups, statistics

CUTOFF = "2026-01-01"
FIXED_C = 8.0
REPEATS = 2000


def before_cutoff(value):
    return bool(value) and value[:10] < CUTOFF


def copy_key(text):
    return " ".join(
        unicodedata.normalize("NFKC", text.strip().replace("\x00", "")).casefold().split()
    )


def historical_eligibility(messages):
    """Require both active and inactive link states to be settled before cutoff."""
    binary_candidates = defaultdict(set)
    link_updates_ok = defaultdict(lambda: True)
    for row in rows("article_replies"):
        aid = row["articleId"]
        if row["status"] == "NORMAL":
            binary_candidates[aid].add(row["replyType"])
        if not (before_cutoff(row["createdAt"]) and before_cutoff(row["updatedAt"])):
            link_updates_ok[aid] = False
    known_labels = {"RUMOR": 1, "NOT_RUMOR": 0}
    key_to_id = {copy_key(r.text): r.id for r in messages.itertuples()}
    key_to_label = dict(zip(messages.id, messages.label))
    pre_states = defaultdict(list)
    dates = defaultdict(list)
    for row in rows("articles"):
        if row["status"] != "NORMAL" or row["articleType"] != "TEXT":
            continue
        aid = row["id"]
        types = binary_candidates.get(aid, set())
        if len(types) != 1 or not types.issubset(known_labels):
            continue
        rep = key_to_id.get(copy_key(row["text"]))
        if rep is None:
            continue
        assert key_to_label[rep] == known_labels[next(iter(types))]
        # Re-evaluate every original copy feeding the retained observation.
        # No later copy or moderation action is allowed to affect a train label.
        pre_states[rep].append(
            before_cutoff(row["createdAt"])
            and before_cutoff(row["updatedAt"])
            and link_updates_ok[aid]
        )
        dates[rep].append(row["createdAt"])
    assert set(pre_states) == set(messages.id)
    return pre_states, dates


def partitions(frame):
    states, dates = historical_eligibility(frame)
    summary = Counter()
    train = frame[frame.split == "train"]
    test = frame[frame.split == "test"]
    summary["all_main_train"] = len(train)
    summary["all_main_test"] = len(test)
    pre = train.created_at.map(before_cutoff)
    summary["main_train_created_through_2025"] = int(pre.sum())
    dated_train = train[pre & train.id.map(lambda aid: all(states[aid]))]
    is_2026 = test.created_at.str.slice(0, 4) == "2026"
    summary["main_test_created_in_2026"] = int(is_2026.sum())
    new_families = frame.id.map(lambda aid: all(date.startswith("2026") for date in dates[aid]))
    valid_new = set(frame.group) - set(frame.loc[~new_families, "group"])
    future = test[is_2026 & test.group.isin(valid_new)]
    assert set(future.group).isdisjoint(dated_train.group)
    assert dated_train.created_at.max() < CUTOFF < future.created_at.min()
    assert set(future.id).isdisjoint(frame.loc[frame.split != "test", "id"])
    return dated_train.reset_index(drop=True), future.reset_index(drop=True), summary


def describe(frame):
    return dict(
        n=len(frame),
        families=int(frame.group.nunique()),
        factual=int((frame.label == 0).sum()),
        misinformation=int(frame.label.sum()),
        prevalence=float(frame.label.mean()),
        first_submission=frame.created_at.min(),
        last_submission=frame.created_at.max(),
    )


def bootstrap(frame, scores, cutoff):
    label = frame.label.to_numpy()
    groups, g = np.unique(frame.group, return_inverse=True)
    n = len(groups)
    tables = {m: grouped_confusion(label, s >= cutoff, g, n) for m, s in scores.items()}
    queues = {m: RankedQueue(s, label) for m, s in scores.items()}
    values = {m: np.empty((REPEATS, 2)) for m in scores}
    rng = np.random.default_rng(SEED)
    for i in range(REPEATS):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        for name in scores:
            values[name][i] = (
                macro_confusion(counts @ tables[name]),
                queues[name].precision(counts[g]),
            )
    values["C_minus_A"] = values["C"] - values["A"]
    return {
        m: dict(
            macro_f1_ci95=np.quantile(v[:, 0], [0.025, 0.975]).tolist(),
            precision20_ci95=np.quantile(v[:, 1], [0.025, 0.975]).tolist(),
        )
        for m, v in values.items()
    }


def evaluate(weighting, train, future, counts, styles, fut_counts, fut_styles, folds):
    y = train.label.to_numpy()
    held_logits = np.empty(len(train))
    for fit, valid in folds:
        model = fit_lexical(counts[fit], y[fit], weighting, FIXED_C)
        held_logits[valid] = lexical_logits(model, counts[valid])
    heads = fit_heads(np.column_stack((held_logits, styles)), y)
    head_pair = {name: heads[name] for name in ["A", "C"]}
    lex = fit_lexical(counts, y, weighting, FIXED_C)
    inputs = np.column_stack((lexical_logits(lex, fut_counts), fut_styles))
    prevalence = float(y.mean())
    scores = head_probabilities(head_pair, inputs, prevalence)
    del scores["majority"]
    result = {
        model: statistics(future.label.to_numpy(), pred, prevalence)
        for model, pred in scores.items()
    }
    result["C_minus_A"] = {k: result["C"][k] - result["A"][k] for k in ["macro_f1", "precision20"]}
    result["bootstrap"] = bootstrap(future, scores, prevalence)
    return result


def main():
    messages = pd.read_csv(
        ROOT / "data/processed/messages.tsv.gz",
        sep="\t",
        keep_default_na=False,
        dtype={"id": str, "group": str},
    )
    train, future, counts = partitions(messages)
    results = dict(
        cutoff_exclusive_utc=CUTOFF,
        primary_partition="train before cutoff; test new in 2026",
        training_label_rule="Every consolidated copy's article and ALL active/inactive reply links have known creation and latest update strictly before cutoff. All visible types agree.",
        future_group_rule="All consolidated copies in every retained member of the test family have known 2026 submission dates in this snapshot.",
        coverage=dict(counts),
        train=describe(train),
        future=describe(future),
        cross_split_group_overlap=len(set(train.group) & set(future.group)),
        lexical_C=FIXED_C,
        inner_folds=3,
        seed=SEED,
        bootstrap_family_draws=REPEATS,
        fixed_decision_cutoff=float(train.label.mean()),
        review_fraction=0.2,
        precision_goal=0.9,
    )
    print(
        json.dumps({k: results[k] for k in ("coverage", "train", "future")}, indent=2), flush=True
    )
    x, s = prepared(train.text)
    xf, sf = prepared(future.text)
    folds = split_groups(train.label.to_numpy(), train.group.to_numpy(), 3)
    for weighting in ["nb_tfidf", "tfidf"]:
        results[weighting] = evaluate(weighting, train, future, x, s, xf, sf, folds)
        print(weighting, results[weighting], flush=True)
    dump_json(ROOT / "results/temporal.json", results)


if __name__ == "__main__":
    main()
