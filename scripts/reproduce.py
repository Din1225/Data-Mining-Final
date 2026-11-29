"""Train and evaluate Cofacts message-ranking models on a fixed data release."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    command = [sys.executable, str(ROOT / "scripts" / script), *args]
    print(f"\nRunning {script} {' '.join(args)}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=("core", "encoder", "all"),
        default="all",
        nargs="?",
        help=(
            "core rebuilds the corpus and evaluates the character models. "
            "encoder adds the frozen encoder comparisons to a completed core run. "
            "all runs both suites."
        ),
    )
    suite = parser.parse_args().suite
    if suite in ("core", "all"):
        run("download_cofacts.py", "--with-replies")
        run("prepare_cofacts.py")
        run("train_models.py")
        run("evaluate_models.py")
        run("probe_style_mechanism.py")
        run("temporal_check.py")
        run("probes.py")
        run("llm_comparison.py")
    if suite in ("encoder", "all"):
        if not (ROOT / "results/predictions.tsv.gz").is_file():
            parser.error(
                "The encoder comparison needs the lexical predictions. Run the core suite first."
            )
        run("encode_bge.py", "--download")
        run("encode_bge.py")
        run("bge_robustness.py", "--prepare-folds")
        run("bge_robustness.py")
    run("plot_results.py")
    run("report_tables.py")
    run("verify_results.py", *(["--with-encoder"] if suite in ("encoder", "all") else []))


if __name__ == "__main__":
    main()
