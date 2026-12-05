"""
程式用途：把 CV 與 test 結果整理成報告用的表格和圖，輸出到 main_experiments/。
  表格格式跟夥伴 results/report_tables.md 一致：英文、百分比、CV 寫「平均 ± 樣本標準差」。

主要流程：
  1. 讀 CV 每折指標（results/main_exp/cv/）、dev / test 指標和機率（results/main_exp/final/）、成本（timing.json）
  2. 主實驗表：MAIN_ROWS 列出的系統（在看 test 之前就依 CV 與角色定好，不依 test 挑）
     test macro-F1 附「家族 bootstrap」95% 信賴區間（整個家族一起抽，和夥伴 evaluate_models.py 相同）
  3. 顯著性：COMPARISONS 列出的幾組比較（同樣事先定好）
     CV：5 折配對 t 檢定；test：差異的家族 bootstrap 95% 信賴區間
  4. 混淆矩陣與審核佇列：每個主表系統在 test 的 TN/FP/FN/TP、兩類的 precision / recall、佇列命中數
  5. 消融：每個文字模型的 Set A、Set B（k = 1–4）、Set C、樹模型頭、拿掉一個文風特徵；附長條圖
  6. 切片：和夥伴相同的 8 個切片（長短、標點、情緒詞、轉傳），看主要系統在各切片的表現
  7. 成本：調參時間、單執行緒訓練時間、每則訊息預測毫秒數，對照 test 表現
  8. 調參表：每個模型的超參數範圍、final 選中的值、5 折選中的值；完整搜尋紀錄另存 tsv
  9. 寫出 main_experiments/tables.md（給人看）與各表 .tsv、figures/（給程式和論文用）

用法：python main_experiments/code/tables.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from common import OUT, ROOT, SEED, STYLE_NAMES, load_corpus, read_json  # noqa: E402
from evaluate_models import RankedQueue, grouped_confusion, macro_confusion  # noqa: E402
from layer1 import SPECS  # noqa: E402
from train_models import precision_at_budget  # noqa: E402

DELIVER = ROOT / "main_experiments"
TEXT_MODELS = ["lr_check", "lr", "svm", "nb", "gbm"]
ENSEMBLE_MEMBERS = ["lr", "svm", "nb", "gbm"]  # layer2.py 的 ensemble 成員（lr_check 只是驗證用）
MODEL_LABELS = {
    "lr_check": "Logistic regression (partner's grid)",
    "lr": "Logistic regression (wider grid)",
    "svm": "Linear SVM",
    "nb": "Naive Bayes",
    "gbm": "Gradient boosting on SVD",
}
BOOTSTRAP_REPEATS = 2000

# 主實驗表的列（系統代號, 預測檔欄名, 表上的名稱, 角色）；看 test 之前定好
MAIN_ROWS = [
    ("majority", "majority", "Always misinformation", "trivial baseline"),
    ("length", "length", "Length only", "simple baseline"),
    ("style", "style", "Four style cues", "simple baseline"),
    ("gbm:A", "gbm", "Gradient boosting on character n-grams (SVD)", "strong baseline"),
    ("nb:A", "nb", "Naive Bayes, character n-grams", "text model"),
    ("svm:A", "svm", "Linear SVM, character n-grams", "text model"),
    ("lr_check:A", "lr_A", "Logistic regression, character n-grams (Set A)", "text model"),
    ("lr:A", "lr_wide", "Logistic regression, wider hyperparameter grid", "text model"),
    ("lr_check:C", "ours_C", "Ours: character score + four style cues (Set C)", "ours"),
    ("ens:mean", "ens_mean", "Mean of four text models", "ensemble"),
    ("ens:stack", "ens_stack", "Stacking of four text scores", "ensemble"),
    ("ens:stack+style", "ens_stack_style", "Stacking of four text scores + style cues", "ensemble"),
]

# 事先定好的比較（系統, 對照, 問題）
COMPARISONS = [
    ("lr_check:C", "gbm:A", "Ours vs strong baseline"),
    ("lr_check:C", "lr_check:A", "Do style cues help? (Set C vs Set A)"),
    ("ens:stack", "lr_check:C", "Best CV ensemble vs ours"),
    ("svm:A", "lr_check:A", "Linear SVM vs logistic regression"),
    ("lr:A", "lr_check:A", "Wider hyperparameter grid vs partner's grid"),
]

# 消融的列（代號後綴, 表上名稱, 圖上名稱）
ABLATION_ROWS = [
    ("A", "Set A: text score only", "Set A (text only)"),
    ("B1", "Set B, k = 1", "Set B, k = 1"),
    ("B2", "Set B, k = 2", "Set B, k = 2"),
    ("B3", "Set B, k = 3", "Set B, k = 3"),
    ("B4", "Set B, k = 4", "Set B, k = 4"),
    ("C", "Set C: text score + four style cues", None),
    ("C_gbm", "Set C, gradient-boosting head", "Set C, boosted head"),
    ("C-length", "Set C without length", "C − length"),
    ("C-punctuation", "Set C without punctuation", "C − punctuation"),
    ("C-affect", "Set C without affect words", "C − affect"),
    ("C-forwarding", "Set C without forwarding cue", "C − forwarding"),
]
SLICE_SYSTEMS = [("lr_check:C", "Ours"), ("lr_check:A", "Set A"), ("gbm:A", "GBM"), ("ens:stack", "Stacking")]
METRICS = ["macro_f1", "roc_auc", "precision20"]

# 圖的顏色：參考調色盤的第 1 個類別色與文字色（dataviz 技能 references/palette.md）
SERIES, TEXT, TEXT_2, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"


# ---- 格式小工具：百分比字串；CV 寫成「平均 ± 標準差」 ----
def pct(value):
    return f"{100 * value:.2f}"


def signed_pct(value):
    return f"{100 * value:+.2f}"


def mean_sd(values):
    return f"{pct(np.mean(values))} ± {pct(np.std(values, ddof=1))}"


def interval(bounds):
    return f"[{signed_pct(bounds[0])}, {signed_pct(bounds[1])}]"


# markdown 表格；bold 指定的格子加粗
def markdown(columns, rows, bold=frozenset()):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for i, row in enumerate(rows):
        cells = [f"**{c}**" if (i, j) in bold else str(c) for j, c in enumerate(row)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# 每欄最高的格子（指標全部越高越好）；values[i][j] 是第 i 列第 j 欄用來比較的數字
def best_cells(values, columns):
    bold = set()
    for j in columns:
        top = max(v[j] for v in values)
        bold |= {(i, j) for i, v in enumerate(values) if abs(v[j] - top) < 1e-12}
    return bold


# 分類結果：majority 固定用 0.5，其他用訓練部分謠言比例當門檻（和夥伴 statistics() 相同）
def predicted(frame, system):
    return frame[system].to_numpy() >= (0.5 if system == "majority" else frame.class_cutoff.to_numpy())


# ---- 家族 bootstrap：每次有放回地抽家族，同一家族的訊息一起進出，和夥伴 evaluate_models.uncertainty 相同 ----
def family_bootstrap(test, systems):
    labels = test.label.to_numpy()
    _, family = np.unique(test.group, return_inverse=True)
    n = family.max() + 1
    tables = {s: grouped_confusion(labels, predicted(test, s), family, n) for s in systems}
    queues = {s: RankedQueue(test[s].to_numpy(), labels) for s in systems}
    draws = {s: np.empty((BOOTSTRAP_REPEATS, 3)) for s in systems}
    rng = np.random.default_rng(SEED)
    for k in range(BOOTSTRAP_REPEATS):
        multiplicities = np.bincount(rng.integers(n, size=n), minlength=n)
        w = multiplicities[family]
        for s in systems:
            auc = roc_auc_score(labels, test[s].to_numpy(), sample_weight=w)
            draws[s][k] = [macro_confusion(multiplicities @ tables[s]), auc, queues[s].precision(w)]
    return draws  # 欄位順序和 METRICS 相同


# ---- 1. 主實驗表 ----
def main_table(cv, test_metrics, draws):
    rows, values, records = [], [], []
    for system, short, label, role in MAIN_ROWS:
        folds = cv[cv.system == system]
        t = test_metrics.loc[system]
        ci = np.quantile(draws[system][:, 0], [0.025, 0.975])
        rows.append([
            label, role,
            mean_sd(folds.macro_f1), mean_sd(folds.roc_auc), mean_sd(folds.precision20),
            f"{pct(t.macro_f1)} [{pct(ci[0])}, {pct(ci[1])}]", pct(t.roc_auc), pct(t.precision20),
        ])
        values.append([None, None, folds.macro_f1.mean(), folds.roc_auc.mean(), folds.precision20.mean(),
                       t.macro_f1, t.roc_auc, t.precision20])
        records.append({"system": system, "column": short, "label": label, "role": role,
                        **{f"cv_{m}_mean": folds[m].mean() for m in METRICS},
                        **{f"cv_{m}_sd": folds[m].std(ddof=1) for m in METRICS},
                        **{f"test_{m}": t[m] for m in METRICS},
                        "test_macro_f1_ci_low": ci[0], "test_macro_f1_ci_high": ci[1]})
    columns = ["Method", "Role", "CV macro-F1", "CV AUC", "CV queue precision",
               "Test macro-F1 [95% CI]", "Test AUC", "Test queue precision"]
    return markdown(columns, rows, best_cells(values, range(2, 8))), pd.DataFrame(records)


# ---- 2. 顯著性：CV 配對 t 檢定 + test 差異的家族 bootstrap 信賴區間 ----
def significance_table(cv, test_metrics, draws):
    rows, records = [], []
    for system, baseline, question in COMPARISONS:
        a = cv[cv.system == system].set_index("fold")
        b = cv[cv.system == baseline].set_index("fold")
        record = {"system": system, "baseline": baseline, "question": question}
        row = [question]
        for j, m in enumerate(METRICS):
            diff = a[m] - b[m]
            p = ttest_rel(a[m], b[m]).pvalue
            delta = test_metrics.loc[system, m] - test_metrics.loc[baseline, m]
            ci = np.quantile(draws[system][:, j] - draws[baseline][:, j], [0.025, 0.975])
            wins = int((diff > 0).sum())
            row += [f"{signed_pct(diff.mean())} ({wins}/5, p = {p:.3f})", f"{signed_pct(delta)} {interval(ci)}"]
            record |= {f"cv_{m}_diff": diff.mean(), f"cv_{m}_folds_better": wins, f"cv_{m}_paired_t_p": p,
                       f"test_{m}_diff": delta, f"test_{m}_ci_low": ci[0], f"test_{m}_ci_high": ci[1]}
        rows.append(row)
        records.append(record)
    columns = ["Comparison", "CV Δ macro-F1", "Test Δ macro-F1 [95% CI]", "CV Δ AUC", "Test Δ AUC [95% CI]",
               "CV Δ queue precision", "Test Δ queue precision [95% CI]"]
    return markdown(columns, rows), pd.DataFrame(records)


# ---- 3. 混淆矩陣與審核佇列（test）：分類門檻下各類的對錯，以及佇列（前 20%）抓到幾則謠言 ----
def confusion_table(test, test_metrics):
    budget = int(np.ceil(0.2 * len(test)))
    rows, records = [], []
    for system, short, label, _ in MAIN_ROWS:
        t = test_metrics.loc[system]
        tn, fp, fn, tp = (int(t[c]) for c in ("tn", "fp", "fn", "tp"))
        record = {
            "system": system, "label": label, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "misinfo_precision": tp / max(tp + fp, 1), "misinfo_recall": tp / (tp + fn),
            "factual_precision": tn / max(tn + fn, 1), "factual_recall": tn / (tn + fp),
            "queue_size": budget, "queue_misinfo": t.precision20 * budget,
        }
        records.append(record)
        rows.append([label, f"{tn:,}", f"{fp:,}", f"{fn:,}", f"{tp:,}",
                     pct(record["misinfo_precision"]), pct(record["misinfo_recall"]),
                     pct(record["factual_precision"]), pct(record["factual_recall"]),
                     f"{record['queue_misinfo']:,.0f} / {budget:,}"])
    columns = ["Method", "TN", "FP", "FN", "TP", "Misinfo precision", "Misinfo recall",
               "Factual precision", "Factual recall", "Misinfo in review queue"]
    return markdown(columns, rows), pd.DataFrame(records)


# ---- 4. 消融表：每個文字模型一張小表，另附 Set B 每折挑了哪些輸入 ----
def ablation_tables(cv, test_metrics, choices):
    sections, records = [], []
    for model in TEXT_MODELS:
        base = cv[cv.system == f"{model}:C"].set_index("fold")
        rows, values = [], []
        for suffix, label, _ in ABLATION_ROWS:
            system = f"{model}:{suffix}"
            folds = cv[cv.system == system].set_index("fold")
            diff = folds.macro_f1 - base.macro_f1
            p = ttest_rel(folds.macro_f1, base.macro_f1).pvalue if suffix != "C" else np.nan
            t = test_metrics.loc[system]
            rows.append([label, mean_sd(folds.macro_f1), mean_sd(folds.roc_auc),
                         "—" if suffix == "C" else f"{signed_pct(diff.mean())} (p = {p:.3f})",
                         pct(t.macro_f1), pct(t.roc_auc), pct(t.precision20)])
            values.append([None, folds.macro_f1.mean(), folds.roc_auc.mean(), None,
                           t.macro_f1, t.roc_auc, t.precision20])
            records.append({"model": model, "set": suffix, "label": label,
                            **{f"cv_{m}_mean": folds[m].mean() for m in METRICS},
                            **{f"cv_{m}_sd": folds[m].std(ddof=1) for m in METRICS},
                            "cv_macro_f1_diff_vs_C": diff.mean(), "cv_paired_t_p_vs_C": p,
                            **{f"test_{m}": t[m] for m in METRICS}})
        picked = [", ".join(choices[f"fold{k}"][f"{model}:B2"]) for k in range(5)]
        final_pick = ", ".join(choices["final"][f"{model}:B2"])
        columns = ["Feature set", "CV macro-F1", "CV AUC", "CV Δ macro-F1 vs Set C (paired t)",
                   "Test macro-F1", "Test AUC", "Test queue precision"]
        sections.append(
            f"### {MODEL_LABELS[model]}\n\n"
            + markdown(columns, rows, best_cells(values, [1, 2, 4, 5, 6]))
            + f"\n\nSet B (k = 2) inputs chosen on each training fold: {' / '.join(picked)}; "
            f"final model: {final_pick}."
        )
    return "\n\n".join(sections), pd.DataFrame(records)


# 消融圖：每個文字模型一格（小倍數圖），橫軸 = 和 Set C 比的 CV macro-F1 差異（百分點）
# 誤差線 = 5 折配對差異的 95% t 信賴區間；實心點 = 信賴區間不含 0（和表上 p < 0.05 一致），空心 = 含 0
def ablation_figure(cv, path):
    variants = [(suffix, short) for suffix, _, short in ABLATION_ROWS if short]
    t_crit = student_t.ppf(0.975, df=4)
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.edgecolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT})
    fig, axes = plt.subplots(1, len(TEXT_MODELS), figsize=(7.0, 2.5), sharex=True, sharey=True)
    y = np.arange(len(variants))[::-1]
    for ax, model in zip(axes, TEXT_MODELS):
        base = cv[cv.system == f"{model}:C"].set_index("fold").macro_f1
        for yi, (suffix, _) in zip(y, variants):
            diff = 100 * (cv[cv.system == f"{model}:{suffix}"].set_index("fold").macro_f1 - base)
            half = t_crit * diff.std(ddof=1) / np.sqrt(len(diff))
            reliable = abs(diff.mean()) > half
            ax.errorbar(diff.mean(), yi, xerr=half, fmt="o", ms=4, mew=1.2, elinewidth=1, capsize=0,
                        color=SERIES, mfc=SERIES if reliable else "white", zorder=3)
        ax.axvline(0, color=TEXT_2, lw=0.8, zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(MODEL_LABELS[model].replace("Logistic regression", "LR").replace("Gradient boosting", "GBM"),
                     fontsize=7, color=TEXT)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2)
    axes[0].set_yticks(y, [short for _, short in variants])
    fig.supxlabel("Difference from Set C in CV macro-F1 (percentage points)", fontsize=7, color=TEXT)
    handles = [Line2D([], [], marker="o", ls="", color=SERIES, mfc=SERIES, ms=4, label="95% interval excludes 0"),
               Line2D([], [], marker="o", ls="", color=SERIES, mfc="white", ms=4, label="95% interval includes 0")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


# ---- 5. 切片（test）：和夥伴 evaluate_models.slices 相同的切法；長短以 train 的長度中位數切 ----
def slice_table(test, style, train_median_length):
    groups = {
        "Shorter than training median": style[:, 0] <= train_median_length,
        "Longer than training median": style[:, 0] > train_median_length,
        "Has !/? punctuation": style[:, 1] > 0,
        "No !/? punctuation": style[:, 1] == 0,
        "Has affect words": style[:, 2] > 0,
        "No affect words": style[:, 2] == 0,
        "Has forwarding cue": style[:, 3] > 0,
        "No forwarding cue": style[:, 3] == 0,
    }
    rows, records = [], []
    for name, mask in groups.items():
        subset = test.loc[mask]
        labels = subset.label.to_numpy()
        record = {"slice": name, "n": int(mask.sum()), "misinfo_rate": labels.mean()}
        for system, _ in SLICE_SYSTEMS:
            record[f"{system}_macro_f1"] = f1_score(labels, predicted(subset, system), average="macro")
            record[f"{system}_precision20"] = precision_at_budget(labels, subset[system].to_numpy())
        records.append(record)
        rows.append([name, f"{record['n']:,}", pct(record["misinfo_rate"])]
                    + [pct(record[f"{s}_macro_f1"]) for s, _ in SLICE_SYSTEMS]
                    + [pct(record[f"{s}_precision20"]) for s, _ in SLICE_SYSTEMS])
    columns = (["Slice", "n", "Misinfo rate"] + [f"{label} macro-F1" for _, label in SLICE_SYSTEMS]
               + [f"{label} queue precision" for _, label in SLICE_SYSTEMS])
    return markdown(columns, rows), pd.DataFrame(records)


# ---- 6. 成本：調參（巢狀 CV，平行執行的實際經過時間）、單執行緒訓練、每則訊息預測時間 ----
def cost_table(timing, test_metrics):
    per_model = timing["models"]
    style_train_s = timing["style_ms_per_message"] * timing["n_train"] / 1000

    def entry(models, extra_train=0.0, extra_predict=0.0):
        return {
            "settings": sum(per_model[m]["settings_searched"] for m in models),
            "search_min": sum(per_model[m]["search_seconds_parallel_wall"] for m in models) / 60,
            "train_s": sum(per_model[m]["train_seconds"] for m in models) + extra_train,
            "predict_ms": sum(per_model[m]["predict_ms_per_message"] for m in models) + extra_predict,
        }

    plan = [
        ("nb:A", entry(["nb"])),
        ("svm:A", entry(["svm"])),
        ("lr_check:A", entry(["lr_check"])),
        ("lr:A", entry(["lr"])),
        ("gbm:A", entry(["gbm"])),
        ("lr_check:C", entry(["lr_check"], style_train_s, timing["style_ms_per_message"])),
        ("ens:stack", entry(ENSEMBLE_MEMBERS)),
        ("ens:stack+style", entry(ENSEMBLE_MEMBERS, style_train_s, timing["style_ms_per_message"])),
    ]
    labels = {system: label for system, _, label, _ in MAIN_ROWS}
    rows, records = [], []
    for system, cost in plan:
        t = test_metrics.loc[system]
        records.append({"system": system, "label": labels[system], **cost,
                        **{f"test_{m}": t[m] for m in METRICS}})
        rows.append([labels[system], cost["settings"], f"{cost['search_min']:.1f}", f"{cost['train_s']:.1f}",
                     f"{cost['predict_ms']:.3f}", pct(t.macro_f1), pct(t.roc_auc), pct(t.precision20)])
    columns = ["Method", "Settings searched", "Search time (min)", "Training time (s)",
               "Prediction (ms / message)", "Test macro-F1", "Test AUC", "Test queue precision"]
    return markdown(columns, rows), pd.DataFrame(records)


# ---- 7. 調參表：範圍、final 選中的值、5 折各自選中的值 ----
def show(value):
    return "–".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def describe(params):
    return ", ".join(f"{k}={show(v)}" for k, v in params.items())


def search_ranges(spec):
    ranges = {}
    for params in spec["features"] + spec["models"]:
        for key, value in params.items():
            values = value if key == "max_iter" and isinstance(value, tuple) else (value,)
            for v in values:
                ranges.setdefault(key, [])
                if show(v) not in ranges[key]:
                    ranges[key].append(show(v))
    return "; ".join(f"{k}: {', '.join(v)}" for k, v in ranges.items())


def tuning_tables():
    rows, chosen_records, grid_records = [], [], []
    for model in TEXT_MODELS:
        layer1 = OUT / "layer1" / model
        parts = [f"fold{k}" for k in range(5)] + ["final"]
        runs = {part: read_json(layer1 / f"{part}.json") for part in parts}
        final = runs["final"]["chosen"]
        same = sum(runs[p]["chosen"] == final for p in parts[:5])
        rows.append([MODEL_LABELS[model], search_ranges(SPECS[model]), len(runs["final"]["grid"]),
                     runs["final"]["criterion"], describe({**final["features"], **final["model"]}), f"{same}/5"])
        for part in parts:
            chosen = runs[part]["chosen"]
            chosen_records.append({"model": model, "partition": part,
                                   "chosen": describe({**chosen["features"], **chosen["model"]})})
            for g in runs[part]["grid"]:
                grid_records.append({"model": model, "partition": part,
                                     "setting": describe({**g["features"], **g["model"]}),
                                     "criterion": runs[part]["criterion"], "inner_mean": g["mean"],
                                     **{f"inner_fold{i}": s for i, s in enumerate(g["inner_scores"])}})
    columns = ["Model", "Search range", "Settings", "Inner-CV criterion", "Selected (final model)",
               "Outer folds choosing the same"]
    return markdown(columns, rows), pd.DataFrame(chosen_records), pd.DataFrame(grid_records)


def main():
    (DELIVER / "figures").mkdir(parents=True, exist_ok=True)
    cv = pd.read_csv(OUT / "cv" / "cv_fold_metrics.tsv", sep="\t")
    held = pd.read_csv(OUT / "final" / "held_metrics.tsv", sep="\t")
    test_metrics = held[held.partition == "test"].set_index("system")
    held_preds = pd.read_csv(OUT / "final" / "held_predictions.tsv.gz", sep="\t", dtype={"id": str, "group": str})
    test = held_preds[held_preds.split == "test"].reset_index(drop=True)
    choices = read_json(OUT / "cv" / "head_choices.json") | read_json(OUT / "final" / "head_choices.json")
    timing = read_json(OUT / "timing.json")

    # 切片要用 4 個文風特徵；按 test 訊息的 id 對回語料
    frame, _, style = load_corpus()
    row_of = pd.Series(np.arange(len(frame)), index=frame.id)
    test_style = style[row_of.loc[test.id].to_numpy()]
    train_median_length = float(np.median(style[(frame.split == "train").to_numpy(), 0]))
    assert STYLE_NAMES[0] == "length"

    systems = sorted({s for s, _, _, _ in MAIN_ROWS} | {s for c in COMPARISONS for s in c[:2]})
    draws = family_bootstrap(test, systems)
    main_md, main_df = main_table(cv, test_metrics, draws)
    sig_md, sig_df = significance_table(cv, test_metrics, draws)
    conf_md, conf_df = confusion_table(test, test_metrics)
    abl_md, abl_df = ablation_tables(cv, test_metrics, choices)
    ablation_figure(cv, DELIVER / "figures" / "ablation_delta")
    slice_md, slice_df = slice_table(test, test_style, train_median_length)
    cost_md, cost_df = cost_table(timing, test_metrics)
    tune_md, chosen_df, grid_df = tuning_tables()

    for name, table in [("main_table", main_df), ("significance", sig_df), ("confusion", conf_df),
                        ("ablation_table", abl_df), ("slices", slice_df), ("cost_table", cost_df),
                        ("hyperparameters", chosen_df), ("hyperparameter_grid", grid_df)]:
        table.to_csv(DELIVER / f"{name}.tsv", sep="\t", index=False, float_format="%.6f")
    n_test, n_fam = len(test), test.group.nunique()
    (DELIVER / "tables.md").write_text(
        "# Main experiments and ablation\n\n"
        "All scores are percentages. CV = mean ± sample standard deviation over the partner's five "
        "family-disjoint folds of the training partition (identical folds for every method). "
        f"Test = one evaluation on {n_test:,} test messages ({n_fam:,} families) after every choice was fixed. "
        "Classification cutoff = training misinformation rate; queue precision = precision in the "
        "highest-scoring fifth (goal ≥ 90%). Bold = best in column.\n\n"
        "## Main results\n\n"
        "Test macro-F1 intervals: 95% family bootstrap "
        f"({BOOTSTRAP_REPEATS:,} resamples of whole families).\n\n"
        f"{main_md}\n\n"
        "## Significance of the planned comparisons\n\n"
        "CV: mean paired difference over the five folds (folds where the first system is better; "
        "paired t-test). Test: difference with a 95% family-bootstrap interval; an interval that "
        "excludes zero marks a reliable difference.\n\n"
        f"{sig_md}\n\n"
        "## Test confusion matrices and review queue\n\n"
        "Counts at the classification cutoff (positive = misinformation). The review queue is the "
        f"{int(np.ceil(0.2 * n_test)):,} highest-scoring test messages; ties count by expected value.\n\n"
        f"{conf_md}\n\n"
        "## Ablation: feature sets (same model, folds and tuning; only the inputs change)\n\n"
        "Set A = text score only; Set B = the k inputs most correlated (|Spearman|) with the label, "
        "chosen inside each training fold; Set C = ours (text score + length, punctuation, affect words, "
        "forwarding cue). Head = standardised logistic regression unless stated.\n\n"
        "![Ablation](figures/ablation_delta.png)\n\n"
        "Figure: difference from Set C in CV macro-F1, per text model. Bars are 95% t-intervals of the "
        "five paired fold differences; filled dots exclude zero.\n\n"
        f"{abl_md}\n\n"
        "## Test slices\n\n"
        "Same slices as the partner's analysis; the length split uses the training median.\n\n"
        f"{slice_md}\n\n"
        "## Cost\n\n"
        "Search = nested-CV tuning of the final model (wall-clock, run in parallel on a shared server). "
        f"Training and prediction = one fit of the selected setting on one thread, {timing['n_train']:,} "
        f"training and {timing['n_test']:,} test messages, from cleaned text to score (the out-of-fold "
        "scores that a second-layer head is fitted on come out of the search). Set C adds the style cues; "
        "ensembles add up their members. Text cleaning shared by all methods takes "
        f"{timing['clean_ms_per_message']:.3f} ms per message and is not included. "
        "Every one-thread refit reproduces the reported scores exactly except gradient boosting, whose SVD and "
        "trees depend on the floating-point summation order: on one thread its test scores have rank "
        f"correlation {timing['models']['gbm']['rank_corr_vs_saved']:.3f} with the reported two-thread model "
        f"(test AUC {pct(timing['models']['gbm']['test_auc_this_run_vs_saved'][0])} vs "
        f"{pct(timing['models']['gbm']['test_auc_this_run_vs_saved'][1])}); on two threads they are identical.\n\n"
        f"{cost_md}\n\n"
        "## Hyperparameter search (nested CV on the training partition only)\n\n"
        "Each outer fold and the final model repeat the search with three inner family-disjoint folds. "
        "Every setting and score: hyperparameter_grid.tsv; choice per fold: hyperparameters.tsv.\n\n"
        f"{tune_md}\n"
    )
    print((DELIVER / "tables.md").read_text())


if __name__ == "__main__":
    main()
