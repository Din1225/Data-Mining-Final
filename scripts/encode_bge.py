"""Download one pinned Chinese BGE checkpoint and locally embed URL-masked messages.

Run `python scripts/encode_bge.py --download` once, then run without that flag.
The download branch only requests public model files and never reads the dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
MODEL_PATH = ROOT / "data/raw/bge-small-zh-v1.5"
MODEL_FILES = {
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    "config.json": "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "tokenizer_config.json": "e6f3b96db926a37d4039995fbf5ad17de158dfb8f6343d607e4dbaad18d75f5a",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
}
CACHE = ROOT / "data/processed"
MAX_TOKENS = 128
INPUT = CACHE / "messages.tsv.gz"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download():
    import requests

    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    for filename, wanted in MODEL_FILES.items():
        path = MODEL_PATH / filename
        if not path.is_file() or digest(path) != wanted:
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}"
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                part = path.with_suffix(path.suffix + ".part")
                with part.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        output.write(chunk)
                if digest(part) != wanted:
                    part.unlink()
                    raise ValueError(f"Unexpected SHA-256 for {filename}")
                part.replace(path)
        print(filename, path.stat().st_size, MODEL_FILES[filename], flush=True)


def run(batch_size, device, threads):
    import pandas as pd
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    # Normalize encoder inputs with the same function as the character models.
    from models import clean_text

    if threads < 1 or batch_size < 1:
        raise ValueError("Thread count and batch size must be positive.")
    torch.set_num_threads(threads)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(2605)
    for name, wanted in MODEL_FILES.items():
        path = MODEL_PATH / name
        if not path.is_file() or digest(path) != wanted:
            raise ValueError(f"Run encode_bge.py --download to restore {name}.")
    started = time.monotonic()
    messages = pd.read_csv(INPUT, sep="\t", dtype={"id": str}, keep_default_na=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_PATH, local_files_only=True).eval().to(device)
    if device == "mps":
        model = model.half()
    prep = tokenizer(
        [clean_text(text) for text in messages.text],
        truncation=True,
        max_length=MAX_TOKENS,
        padding=False,
        return_token_type_ids=False,
        verbose=False,
    )
    token_ids = prep["input_ids"]
    order = np.argsort([len(ids) for ids in token_ids], kind="stable")
    metadata = {
        "id": MODEL_ID,
        "revision": REVISION,
        "sha256": {name: digest(MODEL_PATH / name) for name in MODEL_FILES},
        "max_tokens_including_special": MAX_TOKENS,
        "pooling": "L2-normalized CLS, final layer",
        "input": "main clean_text; right truncation; no retrieval instruction",
        "dataset_sha256": digest(INPUT),
        "n": len(messages),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": device,
        "model_dtype": str(next(model.parameters()).dtype),
        "batch": batch_size,
    }
    print(json.dumps(metadata), flush=True)
    embeddings = np.empty((len(messages), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for start in range(0, len(messages), batch_size):
            idx = order[start : start + batch_size]
            batch = tokenizer.pad(
                {"input_ids": [token_ids[i] for i in idx]}, padding=True, return_tensors="pt"
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state[:, 0, :].float()
            arr = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
            embeddings[idx] = arr
            if start % (batch_size * 32) == 0:
                print(
                    f"{start + len(idx)}/{len(messages)} at {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    assert np.isfinite(embeddings).all() and np.allclose(
        np.linalg.norm(embeddings, axis=1), 1, atol=1e-4
    )
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "bge_embeddings.npy", embeddings)
    metadata.update(
        dimensions=embeddings.shape[1], embeddings_sha256=digest(CACHE / "bge_embeddings.npy")
    )
    (ROOT / "results/bge_encoder.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "mps"])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.download:
        download()
    else:
        run(args.batch, args.device, args.threads)
