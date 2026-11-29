"""Fetch the immutable Cofacts release used to build the benchmark."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Cofacts/line-msg-fact-check-tw"
REVISION = "3617a191a9925c354e59336a641a9a7e22767be3"
TABLES = ("article_replies", "articles")
SHA256 = {
    "article_replies": "eb89ee8a8b125de95083b8fedfafefbc595330623eb57056fa79e5b10084d508",
    "articles": "1ec86da3fb46d833d77a520efd92a95c6d60f470a06b5c853c555d75a83a72db",
    "replies": "a0beac04a1df0ab1c7daa6f4dd0899cacb09ebf3d409e1a2f8d7b927ee9b7a55",
}


def verify(path, table):
    """Check the full archive against the SHA-256 for this release."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256[table]:
        raise SystemExit(f"Unexpected SHA-256 for {path.name}. Check the archive in {path.parent}.")
    return digest


def fetch(table, path):
    import requests

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit(f"Set HF_TOKEN for a Hugging Face account with access to {REPO}.")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path.name}"
    headers = {"Authorization": f"Bearer {token}"}

    # Stage beside the destination so a concurrent or interrupted download
    # never exposes an incomplete archive to the preprocessing step.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        pending = Path(stream.name)
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 180)) as response:
                if response.status_code in (401, 403):
                    raise SystemExit(
                        f"Hugging Face denied access to {REPO}. Check dataset access and HF_TOKEN."
                    )
                if response.status_code != 200:
                    raise SystemExit(
                        f"Download failed for {path.name} (HTTP {response.status_code})."
                    )
                for block in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(block)
            stream.close()
            verify(pending, table)
            pending.replace(path)
        except requests.exceptions.RequestException as exc:
            raise SystemExit(
                f"Download interrupted for {path.name} ({type(exc).__name__}). Retry the command."
            ) from None
        finally:
            stream.close()
            pending.unlink(missing_ok=True)


def download(tables=TABLES):
    destination = ROOT / "data/raw"
    destination.mkdir(parents=True, exist_ok=True)
    for table in tables:
        path = destination / f"{table}.csv.zip"
        if not path.exists():
            fetch(table, path)
        print(path.name, path.stat().st_size, verify(path, table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-replies",
        action="store_true",
        help="Also download written replies and their sources for qualitative error analysis.",
    )
    args = parser.parse_args()
    download(TABLES + ("replies",) if args.with_replies else TABLES)
