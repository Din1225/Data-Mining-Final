# Main experiments and ablation

All scores are percentages. CV = mean ± sample standard deviation over the partner's five family-disjoint folds of the training partition (identical folds for every method). Test = one evaluation on 9,710 test messages (7,927 families) after every choice was fixed. Classification cutoff = training misinformation rate; queue precision = precision in the highest-scoring fifth (goal ≥ 90%). Bold = best in column.

## Main results

Test macro-F1 intervals: 95% family bootstrap (2,000 resamples of whole families).

| Method | Role | CV macro-F1 | CV AUC | CV queue precision | Test macro-F1 [95% CI] | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always misinformation | trivial baseline | 42.68 ± 0.00 | 50.00 ± 0.00 | 74.45 ± 0.01 | 42.68 [42.10, 43.28] | 50.00 | 74.45 |
| Length only | simple baseline | 46.03 ± 0.41 | 50.79 ± 0.97 | 74.51 ± 1.30 | 44.43 [41.89, 46.48] | 48.97 | 73.88 |
| Four style cues | simple baseline | 49.67 ± 2.11 | 52.08 ± 1.10 | 74.94 ± 1.81 | 51.07 [49.76, 52.36] | 51.35 | 74.09 |
| Gradient boosting on character n-grams (SVD) | strong baseline | 74.67 ± 0.48 | 87.90 ± 0.27 | 99.13 ± 0.32 | 74.79 [73.80, 75.82] | 88.37 | 98.97 |
| Naive Bayes, character n-grams | text model | 73.39 ± 0.92 | 85.42 ± 0.51 | 96.57 ± 0.48 | 73.66 [72.58, 74.78] | 86.20 | 97.32 |
| Linear SVM, character n-grams | text model | 76.94 ± 0.90 | 88.25 ± 0.24 | 98.53 ± 0.27 | 77.24 [76.21, 78.25] | 88.61 | 98.56 |
| Logistic regression, character n-grams (Set A) | text model | 76.68 ± 0.96 | 88.42 ± 0.28 | 98.99 ± 0.23 | 77.16 [76.12, 78.16] | 88.78 | 98.66 |
| Logistic regression, wider hyperparameter grid | text model | 76.51 ± 0.58 | 88.34 ± 0.16 | 98.97 ± 0.24 | 77.21 [76.16, 78.22] | 88.80 | 98.76 |
| Ours: character score + four style cues (Set C) | ours | 76.68 ± 0.86 | 88.41 ± 0.28 | 99.03 ± 0.30 | 77.23 [76.18, 78.21] | 88.78 | 98.71 |
| Mean of four text models | ensemble | 76.70 ± 0.76 | 89.13 ± 0.25 | **99.31 ± 0.25** | 77.12 [76.08, 78.14] | 89.56 | **99.33** |
| Stacking of four text scores | ensemble | 77.02 ± 0.84 | 89.19 ± 0.25 | 99.21 ± 0.32 | 77.02 [75.97, 78.06] | 89.77 | 99.28 |
| Stacking of four text scores + style cues | ensemble | **77.04 ± 0.90** | **89.23 ± 0.23** | 99.24 ± 0.33 | **77.29 [76.26, 78.30]** | **89.82** | 99.18 |

## Significance of the planned comparisons

CV: mean paired difference over the five folds (folds where the first system is better; paired t-test). Test: difference with a 95% family-bootstrap interval; an interval that excludes zero marks a reliable difference.

| Comparison | CV Δ macro-F1 | Test Δ macro-F1 [95% CI] | CV Δ AUC | Test Δ AUC [95% CI] | CV Δ queue precision | Test Δ queue precision [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| Ours vs strong baseline | +2.01 (5/5, p = 0.003) | +2.44 [+1.67, +3.21] | +0.52 (5/5, p = 0.000) | +0.41 [-0.03, +0.86] | -0.10 (2/5, p = 0.338) | -0.26 [-0.72, +0.25] |
| Do style cues help? (Set C vs Set A) | -0.00 (2/5, p = 0.987) | +0.07 [-0.07, +0.21] | -0.00 (2/5, p = 0.674) | -0.00 [-0.03, +0.02] | +0.04 (3/5, p = 0.305) | +0.05 [-0.15, +0.20] |
| Best CV ensemble vs ours | +0.34 (4/5, p = 0.069) | -0.20 [-0.70, +0.28] | +0.77 (5/5, p = 0.000) | +0.99 [+0.77, +1.21] | +0.18 (4/5, p = 0.061) | +0.57 [+0.15, +0.94] |
| Linear SVM vs logistic regression | +0.26 (5/5, p = 0.017) | +0.08 [-0.24, +0.42] | -0.17 (0/5, p = 0.007) | -0.17 [-0.27, -0.06] | -0.46 (0/5, p = 0.001) | -0.10 [-0.45, +0.11] |
| Wider hyperparameter grid vs partner's grid | -0.18 (3/5, p = 0.445) | +0.05 [-0.08, +0.19] | -0.08 (4/5, p = 0.455) | +0.02 [-0.00, +0.04] | -0.01 (1/5, p = 0.621) | +0.10 [-0.10, +0.20] |

## Test confusion matrices and review queue

Counts at the classification cutoff (positive = misinformation). The review queue is the 1,942 highest-scoring test messages; ties count by expected value.

| Method | TN | FP | FN | TP | Misinfo precision | Misinfo recall | Factual precision | Factual recall | Misinfo in review queue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Always misinformation | 0 | 2,481 | 0 | 7,229 | 74.45 | 100.00 | 0.00 | 0.00 | 1,446 / 1,942 |
| Length only | 1,382 | 1,099 | 4,128 | 3,101 | 73.83 | 42.90 | 25.08 | 55.70 | 1,435 / 1,942 |
| Four style cues | 1,025 | 1,456 | 2,664 | 4,565 | 75.82 | 63.15 | 27.79 | 41.31 | 1,439 / 1,942 |
| Gradient boosting on character n-grams (SVD) | 2,061 | 420 | 1,719 | 5,510 | 92.92 | 76.22 | 54.52 | 83.07 | 1,922 / 1,942 |
| Naive Bayes, character n-grams | 1,956 | 525 | 1,683 | 5,546 | 91.35 | 76.72 | 53.75 | 78.84 | 1,890 / 1,942 |
| Linear SVM, character n-grams | 1,992 | 489 | 1,371 | 5,858 | 92.30 | 81.03 | 59.23 | 80.29 | 1,914 / 1,942 |
| Logistic regression, character n-grams (Set A) | 2,017 | 464 | 1,415 | 5,814 | 92.61 | 80.43 | 58.77 | 81.30 | 1,916 / 1,942 |
| Logistic regression, wider hyperparameter grid | 2,025 | 456 | 1,421 | 5,808 | 92.72 | 80.34 | 58.76 | 81.62 | 1,918 / 1,942 |
| Ours: character score + four style cues (Set C) | 2,017 | 464 | 1,408 | 5,821 | 92.62 | 80.52 | 58.89 | 81.30 | 1,917 / 1,942 |
| Mean of four text models | 2,047 | 434 | 1,461 | 5,768 | 93.00 | 79.79 | 58.35 | 82.51 | 1,929 / 1,942 |
| Stacking of four text scores | 2,082 | 399 | 1,521 | 5,708 | 93.47 | 78.96 | 57.79 | 83.92 | 1,928 / 1,942 |
| Stacking of four text scores + style cues | 2,088 | 393 | 1,503 | 5,726 | 93.58 | 79.21 | 58.15 | 84.16 | 1,926 / 1,942 |

## Ablation: feature sets (same model, folds and tuning; only the inputs change)

Set A = text score only; Set B = the k inputs most correlated (|Spearman|) with the label, chosen inside each training fold; Set C = ours (text score + length, punctuation, affect words, forwarding cue). Head = standardised logistic regression unless stated.

![Ablation](figures/ablation_delta.png)

Figure: difference from Set C in CV macro-F1, per text model. Bars are 95% t-intervals of the five paired fold differences; filled dots exclude zero.

### Logistic regression (partner's grid)

| Feature set | CV macro-F1 | CV AUC | CV Δ macro-F1 vs Set C (paired t) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- |
| Set A: text score only | 76.68 ± 0.96 | 88.42 ± 0.28 | +0.00 (p = 0.987) | 77.16 | 88.78 | 98.66 |
| Set B, k = 1 | 76.68 ± 0.96 | 88.42 ± 0.28 | +0.00 (p = 0.987) | 77.16 | 88.78 | 98.66 |
| Set B, k = 2 | 76.68 ± 0.94 | 88.41 ± 0.28 | +0.00 (p = 0.990) | 77.10 | 88.78 | 98.66 |
| Set B, k = 3 | 76.69 ± 0.93 | 88.41 ± 0.28 | +0.01 (p = 0.796) | 77.09 | 88.79 | 98.66 |
| Set B, k = 4 | 76.70 ± 0.91 | 88.42 ± 0.28 | +0.02 (p = 0.583) | 77.05 | 88.78 | 98.66 |
| Set C: text score + four style cues | 76.68 ± 0.86 | 88.41 ± 0.28 | — | **77.23** | 88.78 | **98.71** |
| Set C, gradient-boosting head | 76.63 ± 1.20 | **88.48 ± 0.27** | -0.05 (p = 0.817) | 77.16 | **88.87** | **98.71** |
| Set C without length | 76.67 ± 0.93 | 88.41 ± 0.28 | -0.01 (p = 0.773) | 77.05 | 88.78 | 98.66 |
| Set C without punctuation | **76.74 ± 0.89** | 88.41 ± 0.28 | +0.05 (p = 0.331) | 77.18 | 88.77 | 98.66 |
| Set C without affect words | 76.69 ± 0.87 | 88.41 ± 0.27 | +0.01 (p = 0.763) | 77.20 | 88.78 | **98.71** |
| Set C without forwarding cue | 76.70 ± 0.85 | 88.41 ± 0.27 | +0.02 (p = 0.394) | **77.23** | 88.78 | **98.71** |

Set B (k = 2) inputs chosen on each training fold: text, affect / text, affect / text, affect / text, affect / text, affect; final model: text, affect.

### Logistic regression (wider grid)

| Feature set | CV macro-F1 | CV AUC | CV Δ macro-F1 vs Set C (paired t) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- |
| Set A: text score only | 76.51 ± 0.58 | 88.34 ± 0.16 | +0.04 (p = 0.490) | 77.21 | 88.80 | **98.76** |
| Set B, k = 1 | 76.51 ± 0.58 | 88.34 ± 0.16 | +0.04 (p = 0.490) | 77.21 | 88.80 | **98.76** |
| Set B, k = 2 | **76.53 ± 0.59** | 88.34 ± 0.16 | +0.06 (p = 0.306) | 77.19 | 88.80 | 98.71 |
| Set B, k = 3 | 76.48 ± 0.58 | 88.34 ± 0.16 | +0.01 (p = 0.718) | 77.20 | 88.81 | **98.76** |
| Set B, k = 4 | 76.48 ± 0.62 | 88.34 ± 0.15 | +0.01 (p = 0.433) | **77.21** | 88.80 | **98.76** |
| Set C: text score + four style cues | 76.46 ± 0.64 | 88.34 ± 0.15 | — | 77.17 | 88.80 | **98.76** |
| Set C, gradient-boosting head | 76.35 ± 0.71 | **88.43 ± 0.13** | -0.11 (p = 0.532) | 77.07 | **88.85** | 98.71 |
| Set C without length | 76.49 ± 0.60 | 88.34 ± 0.16 | +0.03 (p = 0.388) | **77.21** | 88.80 | **98.76** |
| Set C without punctuation | 76.52 ± 0.60 | 88.34 ± 0.16 | +0.05 (p = 0.233) | 77.13 | 88.79 | **98.76** |
| Set C without affect words | 76.44 ± 0.64 | 88.34 ± 0.15 | -0.02 (p = 0.039) | 77.17 | 88.80 | **98.76** |
| Set C without forwarding cue | 76.45 ± 0.62 | 88.34 ± 0.15 | -0.01 (p = 0.349) | 77.17 | 88.80 | **98.76** |

Set B (k = 2) inputs chosen on each training fold: text, affect / text, affect / text, affect / text, affect / text, affect; final model: text, affect.

### Linear SVM

| Feature set | CV macro-F1 | CV AUC | CV Δ macro-F1 vs Set C (paired t) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- |
| Set A: text score only | 76.94 ± 0.90 | 88.25 ± 0.24 | -0.01 (p = 0.904) | 77.24 | 88.61 | 98.56 |
| Set B, k = 1 | 76.94 ± 0.90 | 88.25 ± 0.24 | -0.01 (p = 0.904) | 77.24 | 88.61 | 98.56 |
| Set B, k = 2 | 76.93 ± 0.90 | 88.25 ± 0.25 | -0.01 (p = 0.772) | 77.24 | 88.61 | 98.56 |
| Set B, k = 3 | 76.93 ± 0.90 | 88.25 ± 0.25 | -0.02 (p = 0.522) | **77.31** | 88.63 | 98.61 |
| Set B, k = 4 | 76.91 ± 0.93 | 88.26 ± 0.24 | -0.04 (p = 0.246) | 77.29 | 88.62 | 98.61 |
| Set C: text score + four style cues | 76.95 ± 0.88 | 88.25 ± 0.24 | — | 77.26 | 88.61 | **98.71** |
| Set C, gradient-boosting head | 76.75 ± 0.90 | **88.29 ± 0.25** | -0.20 (p = 0.406) | 76.76 | **88.67** | 98.66 |
| Set C without length | 76.94 ± 0.91 | 88.25 ± 0.25 | -0.00 (p = 0.936) | 77.29 | 88.62 | 98.61 |
| Set C without punctuation | **76.98 ± 0.86** | 88.24 ± 0.25 | +0.03 (p = 0.599) | 77.23 | 88.59 | 98.61 |
| Set C without affect words | 76.96 ± 0.89 | 88.25 ± 0.24 | +0.01 (p = 0.191) | 77.29 | 88.61 | **98.71** |
| Set C without forwarding cue | 76.94 ± 0.89 | 88.25 ± 0.24 | -0.01 (p = 0.537) | 77.24 | 88.62 | **98.71** |

Set B (k = 2) inputs chosen on each training fold: text, affect / text, affect / text, affect / text, affect / text, affect; final model: text, affect.

### Naive Bayes

| Feature set | CV macro-F1 | CV AUC | CV Δ macro-F1 vs Set C (paired t) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- |
| Set A: text score only | 73.39 ± 0.92 | 85.42 ± 0.51 | -1.10 (p = 0.000) | 73.66 | 86.20 | 97.32 |
| Set B, k = 1 | 73.39 ± 0.92 | 85.42 ± 0.51 | -1.10 (p = 0.000) | 73.66 | 86.20 | 97.32 |
| Set B, k = 2 | 73.38 ± 0.92 | 85.42 ± 0.51 | -1.10 (p = 0.000) | 73.67 | 86.20 | 97.32 |
| Set B, k = 3 | 73.40 ± 0.93 | 85.41 ± 0.52 | -1.08 (p = 0.000) | 73.72 | 86.20 | 97.32 |
| Set B, k = 4 | 73.84 ± 0.77 | 85.89 ± 0.29 | -0.65 (p = 0.070) | 73.66 | 86.16 | 97.32 |
| Set C: text score + four style cues | 74.49 ± 0.93 | 86.36 ± 0.47 | — | 75.37 | 87.23 | 98.40 |
| Set C, gradient-boosting head | 74.32 ± 0.95 | **86.90 ± 0.52** | -0.16 (p = 0.111) | 75.00 | **87.71** | **98.61** |
| Set C without length | 73.39 ± 0.96 | 85.46 ± 0.52 | -1.10 (p = 0.000) | 73.66 | 86.16 | 97.32 |
| Set C without punctuation | **74.57 ± 1.00** | 86.36 ± 0.48 | +0.08 (p = 0.271) | **75.49** | 87.21 | 98.46 |
| Set C without affect words | 74.49 ± 0.92 | 86.36 ± 0.46 | +0.00 (p = 0.790) | 75.35 | 87.23 | 98.46 |
| Set C without forwarding cue | 74.49 ± 0.92 | 86.36 ± 0.47 | -0.00 (p = 0.892) | 75.38 | 87.25 | 98.46 |

Set B (k = 2) inputs chosen on each training fold: text, affect / text, affect / text, affect / text, affect / text, affect; final model: text, affect.

### Gradient boosting on SVD

| Feature set | CV macro-F1 | CV AUC | CV Δ macro-F1 vs Set C (paired t) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- |
| Set A: text score only | **74.67 ± 0.48** | 87.90 ± 0.27 | +0.17 (p = 0.140) | 74.79 | 88.37 | 98.97 |
| Set B, k = 1 | **74.67 ± 0.48** | 87.90 ± 0.27 | +0.17 (p = 0.140) | 74.79 | 88.37 | 98.97 |
| Set B, k = 2 | 74.64 ± 0.47 | 87.89 ± 0.27 | +0.14 (p = 0.131) | 74.82 | 88.37 | 98.97 |
| Set B, k = 3 | 74.55 ± 0.54 | 87.90 ± 0.26 | +0.05 (p = 0.217) | **74.91** | 88.39 | 98.97 |
| Set B, k = 4 | 74.54 ± 0.52 | 87.90 ± 0.26 | +0.03 (p = 0.258) | 74.84 | 88.38 | 98.92 |
| Set C: text score + four style cues | 74.50 ± 0.54 | 87.89 ± 0.26 | — | 74.88 | 88.38 | 98.97 |
| Set C, gradient-boosting head | 74.11 ± 1.82 | **87.91 ± 0.28** | -0.40 (p = 0.588) | 74.29 | 88.36 | 98.97 |
| Set C without length | 74.53 ± 0.52 | 87.89 ± 0.26 | +0.03 (p = 0.314) | 74.84 | 88.38 | 98.92 |
| Set C without punctuation | 74.64 ± 0.48 | 87.89 ± 0.27 | +0.14 (p = 0.106) | 74.78 | 88.36 | **99.02** |
| Set C without affect words | 74.51 ± 0.55 | 87.89 ± 0.25 | +0.01 (p = 0.636) | 74.85 | 88.38 | 98.97 |
| Set C without forwarding cue | 74.50 ± 0.52 | 87.89 ± 0.26 | -0.00 (p = 0.911) | 74.91 | **88.40** | **99.02** |

Set B (k = 2) inputs chosen on each training fold: text, affect / text, affect / text, affect / text, affect / text, affect; final model: text, affect.

## Test slices

Same slices as the partner's analysis; the length split uses the training median.

| Slice | n | Misinfo rate | Ours macro-F1 | Set A macro-F1 | GBM macro-F1 | Stacking macro-F1 | Ours queue precision | Set A queue precision | GBM queue precision | Stacking queue precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shorter than training median | 5,019 | 74.44 | 75.94 | 75.71 | 73.90 | 75.38 | 98.31 | 98.31 | 98.41 | 98.80 |
| Longer than training median | 4,691 | 74.46 | 78.60 | 78.71 | 75.74 | 78.81 | 99.15 | 99.15 | 99.57 | 99.57 |
| Has !/? punctuation | 4,959 | 73.44 | 76.16 | 76.22 | 74.01 | 76.43 | 98.49 | 98.39 | 98.49 | 99.19 |
| No !/? punctuation | 4,751 | 75.50 | 78.36 | 78.14 | 75.60 | 77.64 | 98.95 | 98.84 | 99.16 | 99.58 |
| Has affect words | 779 | 79.59 | 73.68 | 74.35 | 69.95 | 75.12 | 100.00 | 100.00 | 100.00 | 100.00 |
| No affect words | 8,931 | 74.00 | 77.48 | 77.34 | 75.15 | 77.13 | 98.60 | 98.55 | 98.94 | 99.22 |
| Has forwarding cue | 619 | 81.10 | 72.93 | 72.65 | 70.33 | 72.73 | 99.19 | 99.19 | 98.39 | 99.19 |
| No forwarding cue | 9,091 | 74.00 | 77.46 | 77.40 | 75.04 | 77.25 | 98.68 | 98.68 | 99.01 | 99.29 |

## Cost

Search = nested-CV tuning of the final model (wall-clock, run in parallel on a shared server). Training and prediction = one fit of the selected setting on one thread, 33,985 training and 9,710 test messages, from cleaned text to score (the out-of-fold scores that a second-layer head is fitted on come out of the search). Set C adds the style cues; ensembles add up their members. Text cleaning shared by all methods takes 0.046 ms per message and is not included. Every one-thread refit reproduces the reported scores exactly except gradient boosting, whose SVD and trees depend on the floating-point summation order: on one thread its test scores have rank correlation 0.969 with the reported two-thread model (test AUC 88.11 vs 88.37); on two threads they are identical.

| Method | Settings searched | Search time (min) | Training time (s) | Prediction (ms / message) | Test macro-F1 | Test AUC | Test queue precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Bayes, character n-grams | 60 | 0.6 | 5.6 | 0.157 | 73.66 | 86.20 | 97.32 |
| Linear SVM, character n-grams | 30 | 3.1 | 10.4 | 0.242 | 77.24 | 88.61 | 98.56 |
| Logistic regression, character n-grams (Set A) | 4 | 0.5 | 12.4 | 0.253 | 77.16 | 88.78 | 98.66 |
| Logistic regression, wider hyperparameter grid | 84 | 10.2 | 13.7 | 0.250 | 77.21 | 88.80 | 98.76 |
| Gradient boosting on character n-grams (SVD) | 54 | 81.6 | 379.5 | 0.534 | 74.79 | 88.37 | 98.97 |
| Ours: character score + four style cues (Set C) | 4 | 0.5 | 13.4 | 0.282 | 77.23 | 88.78 | 98.71 |
| Stacking of four text scores | 228 | 95.4 | 409.2 | 1.183 | 77.02 | 89.77 | 99.28 |
| Stacking of four text scores + style cues | 228 | 95.4 | 410.2 | 1.211 | 77.29 | 89.82 | 99.18 |

## Hyperparameter search (nested CV on the training partition only)

Each outer fold and the final model repeat the search with three inner family-disjoint folds. Every setting and score: hyperparameter_grid.tsv; choice per fold: hyperparameters.tsv.

| Model | Search range | Settings | Inner-CV criterion | Selected (final model) | Outer folds choosing the same |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (partner's grid) | ngram: 1–3; input: tfidf, nb_tfidf; c: 1.0, 8.0; class_weight: None | 4 | prior_f1 | ngram=1–3, input=tfidf, c=8.0, class_weight=None | 5/5 |
| Logistic regression (wider grid) | ngram: 1–2, 1–3, 1–4; input: tfidf, nb_tfidf; c: 0.5, 1, 2, 4, 8, 16, 32; class_weight: None, balanced | 84 | auc | ngram=1–3, input=tfidf, c=8, class_weight=balanced | 4/5 |
| Linear SVM | ngram: 1–2, 1–3, 1–4; input: tfidf, nb_tfidf; c: 0.03, 0.1, 0.3, 1, 3 | 30 | auc | ngram=1–3, input=tfidf, c=0.3 | 0/5 |
| Naive Bayes | ngram: 1–2, 1–3, 1–4; input: counts, tfidf; type: multinomial, complement; alpha: 0.01, 0.03, 0.1, 0.3, 1.0 | 60 | auc | ngram=1–2, input=tfidf, type=multinomial, alpha=0.03 | 5/5 |
| Gradient boosting on SVD | ngram: 1–3; input: tfidf; svd: 100, 300, 500; learning_rate: 0.05, 0.1; max_leaf_nodes: 15, 31, 63; max_iter: 200, 500, 1000 | 54 | auc | ngram=1–3, input=tfidf, svd=500, learning_rate=0.1, max_leaf_nodes=63, max_iter=1000 | 1/5 |
