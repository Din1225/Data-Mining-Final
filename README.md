# Cofacts Message Triage

Score Chinese-language messages to decide which ones to fact-check first. The classifiers learn from messages submitted to Cofacts in Taiwan and the verdicts attached by community editors. Sort the scores from highest to lowest to build a review queue.

## Train the classifiers

Use Python 3.12 and a C++17 compiler available as `c++`. Accept the Cofacts dataset terms on Hugging Face and set `HF_TOKEN` to a read token for that account. Run the following commands from the repository root on macOS or Linux. [Dataset access](https://huggingface.co/datasets/Cofacts/line-msg-fact-check-tw)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_cofacts.py
python scripts/prepare_cofacts.py
python scripts/train_models.py
```

The downloader verifies the source archives against pinned checksums. Training saves the character and style classifiers together in `results/classifier.joblib`.

## Score messages

Pass one or more quoted messages to the scoring command. Each output row is a model, and the columns follow the order of the input messages.

```sh
python scripts/models.py '社區圖書館本週六上午開放借書。' '請立刻轉傳！這個領取補助的連結今晚就會關閉！'
```

Read row `A` for the character-based model. It assigns scores of `0.64275` and `0.90981` to these examples, so the message urging readers to forward a subsidy link comes first. Each score estimates the probability of the Cofacts `RUMOR` label. An editor still needs evidence to determine whether a claim is accurate.

| Output row | Inputs |
| --- | --- |
| `A` | Character sequences of length one to three |
| `B` | The two inputs most strongly correlated with the label during training, here the character score and affect-word density |
| `C` | Character score, message length, punctuation, affect words and forwarding requests |
| `majority`, `length`, `style` | Training prevalence, message length alone and the four style cues alone, respectively |

## Run the benchmarks

From the activated environment, choose a suite. The `core` and `all` commands handle the data download and training themselves. The encoder runs locally on CPU by default.

| Suite | Install | Run |
| --- | --- | --- |
| Character and style classifiers, statistical tests, temporal backtest, wording probes and archived language-model ratings | `python -m pip install -r requirements.txt` | `python scripts/reproduce.py core` |
| Add four Chinese encoder models to an existing core run | `python -m pip install -r requirements-encoder.txt` | `python scripts/reproduce.py encoder` |
| All ten classifier configurations from a fresh checkout | `python -m pip install -r requirements-encoder.txt` | `python scripts/reproduce.py all` |

The fixed split covers 48,550 messages. Messages linked by a shared fact-check reply, a qualifying URL or near-duplicate wording stay in the same family and split. The held-out test contains 9,710 messages. **Queue precision** measures the share labeled misinformation among the highest-scoring fifth, a review budget of 1,942 messages. **Macro-F1** gives the two classes equal weight when evaluating the full test set. [Labels and split construction](data/README.md)

| Model | Test macro-F1 | Queue precision |
| --- | ---: | ---: |
| Style cues alone | 51.07% | 74.09% |
| Character score alone | 77.16% | 98.66% |
| Character score and four style cues | 77.23% | 98.71% |
| Frozen encoder and character score | 76.67% | 98.92% |

At this review budget, the character model retrieved 1,916 positive cases. Explicit style cues added one case. The encoder combined with the character score retrieved 1,921. The encoder uses up to 128 tokens per message. [BGE checkpoint](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)

A full run checks 105 values against the reference metrics. To verify existing outputs, run `python scripts/verify_results.py --with-encoder`. Matching source archives and model weights are reused on subsequent runs. [Reference metrics](benchmarks/reference_metrics.tsv)

| Where to look | Contents |
| --- | --- |
| `results/report_tables.md`, `results/figures/` | Benchmark summary, largest errors with links to Cofacts, feature effects and review-queue curves |
| `results/data_manifest.json`, `results/predictions.tsv.gz` | Data provenance, family counts, per-message labels and model scores |
| `results/model_summary.json`, `results/fold_metrics.tsv`, `results/bge_robustness.json` | Held-out metrics and validation across five family-disjoint folds |
| `results/significance.json`, `results/effects.tsv`, `results/slices.tsv` | Paired comparisons, conditional feature effects and subgroup metrics |
| `results/temporal.json`, `results/cue_diagnostic.json`, `results/probes.tsv` | Performance on new 2026 families and score changes when wording is edited |

## Main experiments and ablation

The [`main_experiments/`](main_experiments/README.md) folder compares the classifiers above with a linear SVM, naive Bayes, gradient boosting on SVD components and ensembles of them, widens the hyperparameter search and removes one input group at a time. Every method uses the same family-disjoint folds, metrics and cutoff, and the test partition was scored once. The character score with four style cues beats gradient boosting by 2.44 macro-F1 points (95% family-bootstrap interval 1.67 to 3.21); stacking raises AUC by about one point but not macro-F1.

After `python scripts/reproduce.py core`, run `bash main_experiments/code/run_all.sh` (about two hours on CPU). Code is in `main_experiments/code/`, tables in [`main_experiments/tables.md`](main_experiments/tables.md) and per-message dev and test predictions in `main_experiments/predictions/`.

## Language-model results

The language-model scorer rates how strongly a message urges the reader to act, buy or forward it, on a scale from 0 to 3. The archived files can be viewed directly on GitHub. They contain 256 development ratings, 384 test ratings and paired test predictions with and without the pressure score. At a review budget of 77 test messages, the control retrieved 76 positive cases and the model with the extra score retrieved 77. [640 ratings](data/reference/llm_ratings.tsv) · [384 paired test predictions](benchmarks/llm_predictions.tsv) · [Evaluation summary](benchmarks/llm_comparison.json)

### Regenerate the ratings locally

The benchmark commands use the archived ratings automatically. To score the messages again, complete the core run and obtain the Llama 3.1 8B Instruct Q4_K_M weights. The reference GGUF has SHA-256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`. [GGUF distribution](https://ollama.com/library/llama3.1:8b-instruct-q4_K_M/blobs/667b0c1932bc) · [Model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

```sh
ollama pull llama3.1:8b-instruct-q4_K_M
ollama show --modelfile llama3.1:8b-instruct-q4_K_M
```

Set `MODEL_GGUF` to the local file shown on the `FROM` line. In one terminal, start the llama.cpp server. The scorer was tested with commit `f5e6915c2`. [llama.cpp](https://github.com/ggml-org/llama.cpp)

```sh
llama-server -m "$MODEL_GGUF" --host 127.0.0.1 --port 8080 -c 4096 -np 4 --no-ui
```

In a second terminal with the Python environment active, generate the ratings and evaluate them.

```sh
python scripts/llm_style.py --port 8080
python scripts/llm_comparison.py --ratings results/llm_ratings.tsv
```

The scorer resumes from completed rows in `results/llm_ratings.tsv`. A full local rerun matched 639 of the 640 archived ratings and produced the same queue counts. To restore the comparison using the archived scores, run `python scripts/llm_comparison.py`.

## Data sources

The Cofacts index preserves the source article and fact-check reply links for each labeled message. The wording probes use Chinese paraphrases of claims about NVIDIA’s Taipei headquarters and a Threads post about ballot boxes. Each probe links to dated evidence from the Taiwan FactCheck Center. [Cofacts data and attribution](data/README.md) · [Wording probes](data/probes/claims.tsv)

This data by Cofacts message reporting chatbot and crowd-sourced fact-checking community is licensed under CC BY-SA 4.0. To provide more info, please visit Cofacts LINE bot https://line.me/ti/p/@cofacts
