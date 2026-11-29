"""Score source-documented Chinese paraphrases in neutral and forwarding frames."""

from pathlib import Path

import pandas as pd
from models import predict_messages

ROOT = Path(__file__).resolve().parents[1]
FRAME = "重要！請立刻轉傳給家人朋友！"


def main():
    cases = pd.read_csv(ROOT / "data/probes/claims.tsv", sep="\t")
    plain = cases.assign(frame="neutral", text=cases.claim)
    urgent = cases.assign(frame="forwarding", text=FRAME + cases.claim)
    pairs = pd.concat((plain, urgent), ignore_index=True)
    scores = predict_messages(pairs.text, ROOT / "results/classifier.joblib")
    for name in ("A", "C"):
        pairs[name] = scores[name]
    pairs.to_csv(ROOT / "results/probes.tsv", sep="\t", index=False)
    print(pairs[["case", "frame", "A", "C"]].to_string(index=False))


if __name__ == "__main__":
    main()
