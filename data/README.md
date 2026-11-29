# Cofacts data and benchmark splits

This benchmark contains 48,550 Chinese-language submissions to Cofacts in Taiwan. Each row links the text of a submission to a binary label derived from the visible editor replies. The source is the November 22, 2026 release of `Cofacts/line-msg-fact-check-tw`, revision `3617a191a9925c354e59336a641a9a7e22767be3`. [Official release](https://huggingface.co/datasets/Cofacts/line-msg-fact-check-tw/tree/3617a191a9925c354e59336a641a9a7e22767be3) · [Cofacts open-data project](https://github.com/cofacts/opendata)

## Attribution and reuse

This data by Cofacts message reporting chatbot and crowd-sourced fact-checking community is licensed under CC BY-SA 4.0. To provide more info, please visit Cofacts LINE bot https://line.me/ti/p/@cofacts

本編輯資料取自「Cofacts 真的假的」訊息回報機器人與查證協作社群，採 CC BY-SA 4.0 授權提供。若欲補充資訊請訪問 Cofacts LINE bot https://line.me/ti/p/@cofacts

The prepared data and published split index are adaptations released under CC BY-SA 4.0. The adaptations select text submissions, consolidate copies, derive binary labels, and add family identifiers and split assignments. When redistributing Cofacts-derived data, retain the community attribution and the original source URI for each fact-check, indicate changes, and share adaptations under the same terms. The `source_url` and `reply_urls` columns preserve the article and fact-check URIs. [Cofacts Data User Agreement](https://github.com/cofacts/opendata/blob/master/LEGAL.md) · [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/)

## Build the dataset

Accept the official dataset's access terms through your Hugging Face account and set the `HF_TOKEN` environment variable to a read token for that account. Run these commands from the repository root with Python 3.11 or newer, `requests`, and a C++17 compiler available as `c++`. Set `CXX` to an alternative compiler executable if necessary. [Dataset access](https://huggingface.co/datasets/Cofacts/line-msg-fact-check-tw)

```sh
python3 scripts/download_cofacts.py
python3 scripts/prepare_cofacts.py
```

The downloader verifies each archive against its pinned SHA-256 digest and reuses matching local files. To inspect the explanations for error cases, use `python3 scripts/download_cofacts.py --with-replies` and match each reply ID against the `id` column of `replies.csv.zip`. The model uses only the submitted message text as input.

| Path | Contents |
| --- | --- |
| `data/reference/split_index.tsv.gz` | Reference split, labels and source URIs for all retained articles. |
| `data/reference/llm_ratings.tsv` | Archived reader-pressure rating (0–3) for each of 640 sampled families. Join on `id` to the split index for the article and reply URIs. |
| `data/raw/articles.csv.zip` | Official article records, including the submitted text and submission date. |
| `data/raw/article_replies.csv.zip` | Official article–reply links, link visibility and editor-selected reply types. |
| `data/raw/replies.csv.zip` | Optional archive of written answers and their cited sources. |
| `data/processed/messages.tsv.gz` | Reconstructed corpus, including message bodies. |
| `data/processed/split_index.tsv.gz` | Recomputed index. The preparation script compares its decompressed content with the published reference. |
| `results/data_manifest.json` | File hashes, label counts, filtering audit, dates, grouping audit and split statistics. |

## Articles and labels

Of 299,886 source articles, 212,363 are visible (`NORMAL`) text submissions. Requiring at least one visible reply and agreement among **all** visible reply types yields 57,012 binary-label candidates. Exactly 42,489 had only `RUMOR` replies and 14,523 had only `NOT_RUMOR` replies. Opinion, out-of-scope, mixed and unanswered submissions fall outside these two groups. The resulting labels describe community judgments about the submitted message. They can contain errors and apply to a population selected by users who took the step of submitting a message. [Official schema and caveats](https://huggingface.co/datasets/Cofacts/line-msg-fact-check-tw/blob/3617a191a9925c354e59336a641a9a7e22767be3/README.md)

The text filter requires at least eight Han characters outside URLs. This removes 8,228 candidates and still permits mixed-language messages. For exact-copy matching, the preparation script applies Unicode NFKC normalization, folds case and collapses whitespace. It discards six rows from groups with conflicting labels and consolidates 228 redundant rows from same-label groups. Each group keeps its earliest dated copy, breaking date ties by article ID, and pools its reply URIs. The retained text preserves punctuation, line breaks and links after trimming and removing null characters. Known submission dates range from December 10, 2016 through November 21, 2026. Twenty-four messages have no submission date.

## Message families

Messages are joined if they meet any of three criteria.

1. They share a visible fact-check reply identifier.
2. They share a normalized URL occurring in two to twenty distinct retained messages. Normalization removes the scheme, an initial `www.`, fragments, a trailing slash and common tracking parameters. It lowercases the host and sorts the retained query parameters. A URL needs a path of length at least four after trimming outer slashes, or a retained query.
3. Their sets of character 5-grams have Jaccard similarity of at least 0.80. For this comparison the preparation script applies Unicode NFKC normalization and case folding, removes URLs and keeps only alphanumeric characters. The C++ matcher indexes infrequent 5-grams to find candidates, then checks the exact intersection and union sizes.

A family is a connected component of this graph. The splitter assigns whole families in decreasing order of size, breaking size ties with a seeded shuffle (`20261126`). Each assignment minimizes the increase in squared deviations from the target class counts, weighted by inverse target counts. The target row proportions are 70%, 10% and 20% for training, development and test. Paraphrases with different replies, links and wording can still fall in different families.

| Split | Messages | Families | RUMOR | NOT_RUMOR |
| --- | ---: | ---: | ---: | ---: |
| Training | 33,985 | 27,743 | 25,302 | 8,683 |
| Development | 4,855 | 3,964 | 3,615 | 1,240 |
| Test | 9,710 | 7,927 | 7,229 | 2,481 |
| Total | 48,550 | 39,634 | 36,146 | 12,404 |

All 2,766 qualifying near-duplicate pairs lie within a single split, as do all shared reply identifiers and qualifying URLs. A stratified row-level permutation of the same split sizes instead places 2,270 of 9,710 test messages in families represented in training or development.

## Prepared fields

The processed corpus has the fields below. The published and regenerated split indexes use the same fields with the `text` column omitted. The corpus is UTF-8, gzip-compressed, and tab-delimited. Use a TSV reader with CSV quoting support because message bodies can span multiple lines.

| Column | Meaning |
| --- | --- |
| `id` | Cofacts article ID of the retained message. |
| `text` | Message as observable on submission. |
| `label` | 1 for `RUMOR`, 0 for `NOT_RUMOR`. |
| `group` | Lexicographically smallest retained article ID in the family. |
| `split` | `train`, `dev` or `test`. |
| `created_at` | Original submission timestamp in UTC, empty when unavailable. |
| `source_url` | URL of the source article. |
| `reply_urls` | Space-separated URLs of the visible replies used for the article or its consolidated copies. |
