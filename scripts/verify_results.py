"""Check computed classifier metrics against the reference benchmark."""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "benchmarks/reference_metrics.tsv"


def verify(with_encoder):
    results = {}
    failures = []
    checked = 0
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            filename, metric = row["file"], row["metric"]
            if filename == "bge_robustness.json" and not with_encoder:
                continue
            if filename not in results:
                results[filename] = json.loads((ROOT / "results" / filename).read_text())
            actual = results[filename]
            for part in metric.split("."):
                actual = actual[int(part)] if isinstance(actual, list) else actual[part]
            expected = float(row["expected"])
            # Half of the last reported digit for scores displayed as percentages to two decimals.
            if not math.isclose(actual, expected, rel_tol=0, abs_tol=0.00005):
                failures.append(f"{filename} {metric}: got {actual:.10g}, expected {expected:.10g}")
            checked += 1
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Verified {checked} benchmark values across {len(results)} result files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-encoder", action="store_true", help="also check the four encoder models"
    )
    verify(parser.parse_args().with_encoder)
