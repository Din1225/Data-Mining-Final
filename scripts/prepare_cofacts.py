"""Build the strict binary, group-disjoint Cofacts classification benchmark."""

import csv
import gzip
import hashlib
import io
import json
import os
import random
import re
import statistics
import subprocess
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from download_cofacts import ROOT, REPO, REVISION, TABLES, verify

csv.field_size_limit(20_000_000)
LABELS = {"RUMOR": 1, "NOT_RUMOR": 0}
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002FA1F]")
URL = re.compile(r"(?:https?://|www\.)[a-z0-9!#$%&'()*+,./:;=?@_~\[\]-]+", re.I)
RATIOS = {"train": 0.7, "dev": 0.1, "test": 0.2}
SEED = 20261126


def rows(table):
    with zipfile.ZipFile(ROOT / f"data/raw/{table}.csv.zip") as z:
        with z.open(table + ".csv") as f:
            yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline=""))


def canonical_url(s):
    s = s.rstrip(".,;:'!?)\"]")
    if s.lower().startswith("www."):
        s = "https://" + s
    try:
        parts = urlsplit(s)
        host = (parts.hostname or "").lower().removeprefix("www.")
        path = parts.path.rstrip("/")
        query = [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k.lower() not in {"fbclid", "gclid", "igshid", "si", "utm"}
            and not k.lower().startswith("utm_")
        ]
        # A bare host or a short path without a useful query is too broad.
        if not host or (len(path.strip("/")) < 4 and not query):
            return ""
        return host + path + ("?" + urlencode(sorted(query)) if query else "")
    except ValueError:
        return ""


class Components:
    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.find(i), self.find(j)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def group_urls(text):
    return {v for m in URL.finditer(text) if (v := canonical_url(m.group()))}


def write_tsv_gz(path, fields, records):
    with gzip.GzipFile(filename=str(path), mode="wb", compresslevel=6, mtime=0) as stream:
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as utf:
            writer = csv.DictWriter(
                utf, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(records)


def assign_splits(documents, components):
    by_group = defaultdict(list)
    for i in range(len(documents)):
        by_group[components.find(i)].append(i)
    counts = Counter(doc["label"] for doc in documents)
    groups = list(by_group.values())
    random.Random(SEED).shuffle(groups)
    groups.sort(key=len, reverse=True)
    assigned = {name: Counter() for name in RATIOS}
    for group in groups:
        batch = Counter(documents[i]["label"] for i in group)

        # Minimize the change in the sum of squared deviations from each
        # target class count, weighted by the inverse target count.
        def change(name):
            change_sum = 0.0
            for label, n in batch.items():
                target = counts[label] * RATIOS[name]
                prior = assigned[name][label] - target
                change_sum += (2 * n * prior + n * n) / target
            return change_sum

        split = min(RATIOS, key=change)
        assigned[split].update(batch)
        gid = min(documents[i]["id"] for i in group)
        for i in group:
            documents[i].update(group=gid, split=split)
    return groups


def main():
    digest = {name: verify(ROOT / f"data/raw/{name}.csv.zip", name) for name in TABLES}
    events = Counter()
    labelsets = defaultdict(set)
    replies = defaultdict(set)
    link_types = Counter()
    for row in rows("article_replies"):
        link_types[row["status"] + "/" + row["replyType"]] += 1
        if row["status"] == "NORMAL":
            labelsets[row["articleId"]].add(row["replyType"])
            replies[row["articleId"]].add(row["replyId"])
    grouped_raw = defaultdict(list)
    eligible_consensus = Counter()
    all_visible_types = Counter()
    for row in rows("articles"):
        events["all_reports"] += 1
        if row["articleType"] != "TEXT" or row["status"] != "NORMAL":
            continue
        events["visible_text_reports"] += 1
        aid = row["id"]
        kinds = labelsets.get(aid, set())
        all_visible_types["+".join(sorted(kinds)) or "NO_VISIBLE_REPLY"] += 1
        if len(kinds) != 1 or not kinds.issubset(LABELS):
            continue
        label = LABELS[next(iter(kinds))]
        eligible_consensus[label] += 1
        text = row["text"].strip().replace("\x00", "")
        if not text:
            events["empty_text_after_binary"] += 1
            continue
        text_nfkc = unicodedata.normalize("NFKC", text)
        if len(HAN.findall(URL.sub(" ", text_nfkc))) < 8:
            events["under_eight_Han_after_binary"] += 1
            continue
        key = " ".join(text_nfkc.casefold().split())
        grouped_raw[key].append(
            dict(id=aid, text=text, label=label, created_at=row["createdAt"], replies=replies[aid])
        )
    docs = []
    for variants in grouped_raw.values():
        if len({r["label"] for r in variants}) > 1:
            events["conflicting_exact_copy_rows_removed"] += len(variants)
            continue
        row = min(variants, key=lambda d: (d["created_at"] or "Z", d["id"])).copy()
        row["replies"] = set().union(*(r["replies"] for r in variants))
        docs.append(row)
        events["redundant_exact_copies_removed"] += len(variants) - 1
    docs.sort(key=lambda d: d["id"])
    components = Components(len(docs))
    by_reply = defaultdict(list)
    by_url = defaultdict(list)
    for i, row in enumerate(docs):
        for rid in row["replies"]:
            by_reply[rid].append(i)
        for url in group_urls(unicodedata.normalize("NFKC", row["text"])):
            by_url[url].append(i)
    shared_replies = [v for v in by_reply.values() if len(v) > 1]
    shared_urls = [v for v in by_url.values() if 2 <= len(v) <= 20]
    for ids in shared_replies + shared_urls:
        for idx in ids[1:]:
            components.join(ids[0], idx)
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        normalized = temp / "normalized.txt"
        pairs = temp / "pairs.tsv"
        binary = temp / "neighbors"
        with normalized.open("w") as f:
            for row in docs:
                s = unicodedata.normalize("NFKC", row["text"]).casefold()
                f.write("".join(ch for ch in URL.sub(" ", s) if ch.isalnum()) + "\n")
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-Wno-deprecated-declarations",
                str(ROOT / "scripts/near_duplicates.cpp"),
                "-o",
                str(binary),
            ],
            check=True,
        )
        subprocess.run([str(binary), str(normalized), str(pairs)], check=True)
        with pairs.open() as stream:
            for line in stream:
                i, j = map(int, line.split())
                components.join(i, j)
                events["near_duplicate_pairs"] += 1
        groups = assign_splits(docs, components)

        def cross_edges(clusters):
            return sum(len({docs[i]["split"] for i in ids}) > 1 for ids in clusters)

        events["shared_reply_clusters_crossing_split"] = cross_edges(shared_replies)
        events["shared_url_clusters_crossing_split"] = cross_edges(shared_urls)
        with pairs.open() as stream:
            cross = 0
            for line in stream:
                i, j = map(int, line.split())
                cross += docs[i]["split"] != docs[j]["split"]
            events["near_duplicate_pairs_crossing_split"] = cross
    assert not any(
        events[k]
        for k in (
            "shared_reply_clusters_crossing_split",
            "shared_url_clusters_crossing_split",
            "near_duplicate_pairs_crossing_split",
        )
    )
    # Diagnostic: retain split sizes per class but permute row membership.
    # This quantifies exposure to a known family under ordinary row splitting.
    rng = random.Random(SEED)
    random_split = [""] * len(docs)
    for label in LABELS.values():
        ids = [i for i, row in enumerate(docs) if row["label"] == label]
        shuffled = [docs[i]["split"] for i in ids]
        rng.shuffle(shuffled)
        for i, split in zip(ids, shuffled):
            random_split[i] = split
    exposed = 0
    for group in groups:
        if any(random_split[i] != "test" for i in group):
            exposed += sum(random_split[i] == "test" for i in group)
    known_ages = [row["created_at"] for row in docs if row["created_at"]]
    lengths = sorted(len(d["text"]) for d in docs)
    split_counts = {}
    for split in RATIOS:
        subset = [d for d in docs if d["split"] == split]
        split_counts[split] = dict(
            n=len(subset),
            families=len({d["group"] for d in subset}),
            factual=sum(d["label"] == 0 for d in subset),
            misinformation=sum(d["label"] == 1 for d in subset),
        )
    manifest = dict(
        source=REPO,
        revision=REVISION,
        snapshot="2026-11-22",
        seed=SEED,
        split_ratios=RATIOS,
        license="CC BY-SA 4.0",
        sha256=digest,
        records=events,
        link_types=link_types,
        visible_text_by_active_reply_types=all_visible_types,
        visible_text_unanimous_binary_by_label=eligible_consensus,
        retained=len(docs),
        min_known_creation_date=min(known_ages),
        max_known_creation_date=max(known_ages),
        missing_creation_date=len(docs) - len(known_ages),
        median_text_characters=statistics.median(lengths),
        text_length_quartiles=statistics.quantiles(lengths, method="inclusive"),
        families=len(groups),
        largest_family=max(map(len, groups)),
        multi_message_families=sum(len(g) > 1 for g in groups),
        shared_replies=len(shared_replies),
        shared_urls=len(shared_urls),
        split_counts=split_counts,
        stratified_random_test_rows_with_family_in_train_or_dev=exposed,
        stratified_random_test_rows_total=random_split.count("test"),
    )
    outdir = ROOT / "data/processed"
    outdir.mkdir(parents=True, exist_ok=True)
    fields = ("id", "text", "label", "group", "split", "created_at", "source_url", "reply_urls")
    for row in docs:
        row["source_url"] = "https://cofacts.tw/article/" + row["id"]
        row["reply_urls"] = " ".join(
            "https://cofacts.tw/reply/" + r for r in sorted(row["replies"])
        )
    write_tsv_gz(outdir / "messages.tsv.gz", fields, docs)
    write_tsv_gz(outdir / "split_index.tsv.gz", [f for f in fields if f != "text"], docs)
    reference = ROOT / "data/reference/split_index.tsv.gz"
    if reference.is_file():
        with (
            gzip.open(reference, "rb") as expected,
            gzip.open(outdir / "split_index.tsv.gz", "rb") as actual,
        ):
            if (
                hashlib.file_digest(expected, "sha256").digest()
                != hashlib.file_digest(actual, "sha256").digest()
            ):
                raise SystemExit(
                    "The rebuilt split index differs from data/reference/split_index.tsv.gz."
                )
        print(f"Verified all {len(docs):,} records against the reference split index.", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
