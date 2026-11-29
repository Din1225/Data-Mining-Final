"""Build a Markdown summary of classifier performance, queue yield and prediction errors."""

import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COFACTS_CREDIT = (
    "本編輯資料取自「Cofacts 真的假的」訊息回報機器人與查證協作社群，"
    "採 CC BY-SA 4.0 授權提供。若欲補充資訊請訪問 Cofacts LINE bot https://line.me/ti/p/@cofacts"
)
FEATURES = {
    "lexical": "Text score",
    "length": "Length",
    "punctuation": "Punctuation density",
    "affect": "Affect density",
    "forwarding": "Forwarding cue",
}
PRIMARY = {
    "majority": "Majority",
    "length": "Length only",
    "style": "Style only",
    "A": "Character score only",
    "B": "Two inputs selected on training folds",
    "C": "Character score and four style cues",
}
ENCODERS = {
    "embedding": "Contextual encoder",
    "embedding_style": "Encoder and style",
    "embedding_lexical": "Encoder and text score",
    "embedding_lexical_style": "Encoder, text score, and style",
}
CASE_NAMES = {
    "5507874440254-rumor": "Travel subsidy",
    "5506027832068-rumor": "Open letter",
    "1v4bakkcfnote": "Sticker offer",
}
CLAIMS = {
    "hq-rumor": "Taipei HQ canceled (rumor)",
    "hq-record": "Taipei site signed (correction)",
    "ballot-rumor": "Ballot boxes transparent (rumor)",
    "ballot-record": "Ballot boxes opaque (correction)",
}


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(title, description, columns, rows):
    def line(cells):
        return (
            "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
        )

    return "\n".join(
        [
            f"## {title}",
            "",
            description,
            "",
            line(columns),
            line(["---"] * len(columns)),
            *(line(row) for row in rows),
        ]
    )


def pp(value):
    return f"{100 * value:+.2f}"


def interval(bounds):
    return f"[{pp(bounds[0])}, {pp(bounds[1])}]"


def score_percent(value):
    return f"{100 * value:.2f}"


def data_table(manifest):
    rows = []
    for key, name in (("train", "Training"), ("dev", "Development"), ("test", "Test")):
        split = manifest["split_counts"][key]
        rows.append([name, split["families"], split["factual"], split["misinformation"]])
    rows.append(["Total", *(sum(row[j] for row in rows) for j in (1, 2, 3))])
    return table(
        "Cofacts families and messages by partition",
        f"The {manifest['snapshot']} snapshot yielded {manifest['retained']:,} messages. "
        f"Median raw length was {manifest['median_text_characters']:g} characters.",
        ["Partition", "Families", "Correct", "Misinformation"],
        [[name, *(f"{n:,}" for n in counts)] for name, *counts in rows],
    )


def performance_rows(summary, names):
    rows = []
    for key, name in names.items():
        cv, test = summary["cv"][key], summary["test"][key]
        spread = [
            f"{score_percent(cv[m]['mean'])} ± {score_percent(cv[m]['sd'])}"
            for m in ("macro_f1", "precision20")
        ]
        rows.append(
            [name, *spread, score_percent(test["macro_f1"]), score_percent(test["precision20"])]
        )
    return rows


def effect_error_tables(results):
    effects = pd.read_csv(results / "effects.tsv", sep="\t")
    effect_table = table(
        "Conditional feature effects",
        "Average change in predicted misinformation probability, in percentage points. "
        "Continuous inputs increase by one training standard deviation. Forwarding changes from "
        "absent to present. Intervals resample training families and refit the final regression.",
        ["Input varied", "Change (pp)", "95% interval (pp)"],
        [
            [
                FEATURES[row.feature],
                pp(row.mean_risk_change),
                interval((row.risk_lower, row.risk_upper)),
            ]
            for row in effects.itertuples()
        ],
    )
    cases = pd.read_csv(
        results / "error_cases.tsv", sep="\t", keep_default_na=False, dtype={"id": str}
    )
    cases = cases.sort_values("absolute_error_rank").head(3)
    rows = []
    for row in cases.itertuples():
        links = ", ".join(f"[reply {i}]({url})" for i, url in enumerate(row.reply_urls.split(), 1))
        rows.append(
            [
                f"[{CASE_NAMES.get(row.id, row.id)}]({row.source_url})",
                row.label,
                f"{row.C:.3f}",
                f"{row.residual:+.3f}",
                links,
            ]
        )
    error_table = table(
        "Largest test errors",
        "The label is 1 for misinformation and 0 for correct "
        "information. Error is label minus predicted probability. The links identify the source records.",
        ["Submission", "Label", "Probability", "Error", "Cofacts replies"],
        rows,
    )
    return effect_table, error_table, cases


def probes_table(results):
    probes = pd.read_csv(results / "probes.tsv", sep="\t")
    paired = probes.pivot(index=["case", "source"], columns="frame", values="C")
    rows = []
    for case, source in (
        probes[["case", "source"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        scores = paired.loc[(case, source)]
        rows.append(
            [
                f"[{CLAIMS.get(case, case)}]({source})",
                f"{scores.neutral:.3f}",
                f"{scores.forwarding:.3f}",
            ]
        )
    return table(
        "Effect of an urgent forwarding request",
        "The character-and-style classifier scores each Chinese paraphrase twice, "
        "once on its own and once with an urgent request to forward it.",
        ["Claim (English gloss)", "Plain probability", "Urgent probability"],
        rows,
    )


def associations_table(results):
    predictions = pd.read_csv(
        results / "predictions.tsv.gz",
        sep="\t",
        dtype={"id": str},
        usecols=["id", "label", "split"],
    )
    training = predictions.loc[predictions.split == "train", ["id", "label"]].set_index("id")
    inputs = pd.read_csv(
        results / "stack_training_inputs.tsv.gz", sep="\t", dtype={"id": str}
    ).set_index("id")
    if (
        not training.index.is_unique
        or not inputs.index.is_unique
        or set(training.index) != set(inputs.index)
    ):
        raise ValueError(
            "Cross-fitted inputs and labels must cover the same training IDs exactly once."
        )
    labels = training.label.reindex(inputs.index)
    ranks = inputs[list(FEATURES)].corrwith(labels, method="spearman")
    eda = json_file(results / "eda.json")
    rows = []
    for key, name in FEATURES.items():
        rates = ["—", "—"]
        if key in ("punctuation", "affect", "forwarding"):
            rates = [
                score_percent(row["misinfo_rate"]) for row in eda["binned_target"][key]["rows"]
            ]
        rows.append([name, f"{ranks[key]:.3f}", *rates])
    return table(
        "Training associations",
        f"Spearman correlations with the binary label on {len(labels):,} training "
        "messages. The text score is cross-fitted. The last columns give the misinformation rate in percent.",
        ["Input", "Spearman correlation", "Cue absent (%)", "Cue present (%)"],
        rows,
    )


def comparisons_table(results, main, encoder):
    sig = json_file(results / "significance.json")
    rows = []
    for baseline in ("A", "B"):
        diff = sig[f"C_minus_{baseline}"]
        rows.append(
            [
                f"{PRIMARY['C']} minus {PRIMARY[baseline]}",
                pp(diff["macro_f1"]),
                interval(diff["macro_f1_ci95"]),
                pp(diff["precision20"]),
                interval(diff["precision20_ci95"]),
                f"{diff['two_sided_p_family_swap_macro_f1']:.3f}",
            ]
        )
    if encoder:
        scores = {**main["test"], **encoder["test"]}
        for contrast, ci in encoder["contrasts"].items():
            a, b = contrast.split("_minus_")
            bounds = ci["macro_f1_ci95"], ci["precision20_ci95"]
            if a == "C" and b == "embedding_lexical":
                a, b = b, a
                bounds = [[-hi, -lo] for lo, hi in bounds]
            delta = [
                scores[a][metric] - scores[b][metric] for metric in ("macro_f1", "precision20")
            ]
            names = {**PRIMARY, **ENCODERS}
            rows.append(
                [
                    f"{names[a]} minus {names[b]}",
                    pp(delta[0]),
                    interval(bounds[0]),
                    pp(delta[1]),
                    interval(bounds[1]),
                    "—",
                ]
            )
    return table(
        "Paired model comparisons",
        "Differences are in percentage points. Paired intervals resample whole test families. "
        "The permutation test swaps the two models’ predictions for whole families.",
        [
            "Contrast",
            "Macro-F1 (pp)",
            "95% interval (pp)",
            "Queue precision (pp)",
            "95% interval (pp)",
            "Permutation p",
        ],
        rows,
    )


def supplementary(results, main, encoder, manifest):
    yield associations_table(results)
    yield comparisons_table(results, main, encoder)
    n = manifest["split_counts"]["test"]["n"]
    k = math.ceil(main["review_budget_fraction"] * n)
    names = {"A": PRIMARY["A"], "B": PRIMARY["B"], "C": PRIMARY["C"]}
    scores = main["test"].copy()
    if encoder:
        names.update(ENCODERS)
        scores.update(encoder["test"])
    yield table(
        "Test queue yield",
        f"Expected positive cases across the first {k:,} of {n:,} test messages. "
        "Uniform ties at the cutoff can produce a fractional count.",
        ["Method", "Positive cases"],
        [[name, f"{scores[key]['precision20'] * k:,.2f}"] for key, name in names.items()],
    )
    slices = pd.read_csv(results / "slices.tsv", sep="\t")
    yield table(
        "Test slices",
        "Macro-F1 evaluates each full slice. Queue precision uses the highest-scoring fifth of "
        "each slice. Both metrics are percentages.",
        [
            "Slice",
            "Messages",
            "Text macro-F1",
            "Text + style macro-F1",
            "Text queue precision",
            "Text + style queue precision",
        ],
        [
            [
                row.slice,
                f"{row.n:,}",
                score_percent(row.A_macro_f1),
                score_percent(row.C_macro_f1),
                score_percent(row.A_precision20),
                score_percent(row.C_precision20),
            ]
            for row in slices.itertuples()
        ],
    )
    if (results / "cue_diagnostic.json").is_file():
        cues = json_file(results / "cue_diagnostic.json")
        yield table(
            "Changes in held-out decisions",
            "Changes in predicted labels after adding four style cues to the character score.",
            ["Slice", "Messages", "Changed", "Corrected", "New errors"],
            [
                [name, d["size"], d["flipped"], d["fixed"], d["broke"]]
                for name, d in cues["test_classification_flips_A_to_C"].items()
            ],
        )
        yield table(
            "Matched development edits",
            "Mean difference in text-only probability, original minus edited, "
            "in percentage points. Intervals resample families.",
            ["Edit", "Messages", "Mean (pp)", "95% interval (pp)"],
            [
                [
                    name,
                    d["messages"],
                    pp(d["before_minus_after_mean"]),
                    interval(d["before_minus_after_mean_ci95"]),
                ]
                for name, d in cues["dev_matched_edits"].items()
            ],
        )
    if (results / "temporal.json").is_file():
        temporal = json_file(results / "temporal.json")
        comparison = temporal["tfidf"]
        future = temporal["future"]
        k = math.ceil(temporal["review_fraction"] * future["n"])
        yield table(
            "Later-family backtest",
            f"Training used {temporal['train']['n']:,} pre-cutoff messages. The "
            f"test set contained {future['n']} later messages from {future['families']} families. "
            f"The cutoff was {temporal['cutoff_exclusive_utc']}. The paired 95% interval for the change "
            f"in macro-F1 after adding style cues was "
            f"{interval(comparison['bootstrap']['C_minus_A']['macro_f1_ci95'])} percentage points.",
            ["Model", "Macro-F1 (%)", "Queue precision (%)", f"Expected positives in {k} slots"],
            [
                [
                    PRIMARY[key],
                    score_percent(comparison[key]["macro_f1"]),
                    score_percent(comparison[key]["precision20"]),
                    f"{k * comparison[key]['precision20']:.2f}",
                ]
                for key in ("A", "C")
            ],
        )
    if (results / "llm_comparison.json").is_file():
        llm = json_file(results / "llm_comparison.json")
        panel = pd.read_csv(results / "llm_predictions.tsv", sep="\t")
        if len(panel) != llm["test_n"]:
            raise ValueError(
                "The saved pressure predictions do not match the comparison's test panel."
            )
        k = math.ceil(len(panel) * main["review_budget_fraction"])
        rows = []
        for key in ("control", "with_pressure"):
            boundary = panel[key].nlargest(k).min()
            above, tied = panel[key] > boundary, panel[key] == boundary
            count = (
                panel.loc[above, "label"].sum()
                + (k - above.sum()) * panel.loc[tied, "label"].mean()
            )
            m = llm["metrics"][key]
            rows.append(
                [
                    key.replace("_", " "),
                    f"{m['auc']:.5f}",
                    score_percent(m["macro_f1"]),
                    f"{count:.2f}",
                ]
            )
        lo, hi = llm["delta_auc_ci"]
        yield table(
            "Language-model pressure ratings",
            f"Fit on {llm['fit_n']} development families and tested on "
            f"{llm['test_n']} families. The paired 95% interval for the AUC change was [{lo:.4f}, {hi:.4f}].",
            ["Inputs", "ROC AUC", "Macro-F1 (%)", f"Expected positives in {k} slots"],
            rows,
        )


def reply_evidence(path, cases):
    """Attach source replies and evidence links to the selected prediction errors."""
    articles = []
    needed = set()
    for case in cases.itertuples():
        ids = [url.rsplit("/", 1)[-1] for url in case.reply_urls.split()]
        needed.update(ids)
        articles.append(
            {
                "id": case.id,
                "article_uri": case.source_url,
                "label": int(case.label),
                "reply_ids": ids,
            }
        )
    found = {}
    csv.field_size_limit(20_000_000)
    with zipfile.ZipFile(path) as archive, archive.open("replies.csv") as source:
        for row in csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig", newline="")):
            if row["id"] in needed:
                found[row["id"]] = {
                    "uri": f"https://cofacts.tw/reply/{row['id']}",
                    "type": row["type"],
                    "text": row["text"],
                    "reference": row["reference"],
                    "created_at": row["createdAt"],
                }
            if len(found) == len(needed):
                break
    if needed - found.keys():
        raise ValueError(
            f"The supplied reply archive is missing {len(needed - found.keys())} case replies."
        )
    for case in articles:
        case["replies"] = [found[reply] for reply in case.pop("reply_ids")]
    return {
        "attribution": COFACTS_CREDIT,
        "license": "https://creativecommons.org/licenses/by-sa/4.0/",
        "source_terms": "https://github.com/cofacts/opendata/blob/master/LEGAL.md",
        "cases": articles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=ROOT / "results", help="classifier evaluation directory"
    )
    parser.add_argument(
        "--output", type=Path, help="Markdown destination (default: RESULTS/report_tables.md)"
    )
    parser.add_argument(
        "--replies",
        type=Path,
        help="official reply archive (uses data/raw/replies.csv.zip when present)",
    )
    args = parser.parse_args()
    results = args.results
    output = args.output or results / "report_tables.md"
    evidence_path = results / "local" / "error_evidence.json"
    manifest = json_file(results / "data_manifest.json")
    primary = json_file(results / "model_summary.json")
    encoder_path = results / "bge_robustness.json"
    encoder = json_file(encoder_path) if encoder_path.is_file() else None
    rows = performance_rows(primary, PRIMARY)
    description = (
        "Cross-validation scores show the mean ± sample standard deviation over five "
        "family-disjoint folds. Queue precision uses the highest-scoring fifth of submissions. "
        "All scores are percentages."
    )
    if encoder:
        rows.extend(performance_rows(encoder, ENCODERS))
    else:
        description += " Encoder comparisons require bge_robustness.json."
    main_table = table(
        "Classification and review-queue performance",
        description,
        ["Method", "CV macro-F1", "CV queue precision", "Test macro-F1", "Test queue precision"],
        rows,
    )
    effects, errors, cases = effect_error_tables(results)
    tables = [
        data_table(manifest),
        main_table,
        effects,
        errors,
        probes_table(results),
        *supplementary(results, primary, encoder, manifest),
    ]
    archive = args.replies or ROOT / "data/raw/replies.csv.zip"
    evidence = reply_evidence(archive, cases) if args.replies or archive.is_file() else None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "# Cofacts message triage results\n\n"
        + "\n\n".join(tables)
        + "\n\n"
        + COFACTS_CREDIT
        + "\n",
        encoding="utf-8",
    )
    print(output)
    if evidence is not None:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(evidence_path)


if __name__ == "__main__":
    main()
