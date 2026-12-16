# Reranking Ask Ubuntu Search Results with Pairwise Question Classification

Can a classifier move a related Ask Ubuntu question into the first three search results more often than BM25? For each evaluation query, we keep the same 20 candidates and rank them by the classifier's score. The labels measure question similarity. They do not establish whether an answer solves the user's problem.

## Progress

**Model training, dev tuning, frozen test evaluation and query-level case analysis are complete.** Random Forest improved dev Hit@3 from 76.19% to 79.89%, but no classifier surpassed BM25 on test.

- [x] Verify the source files, question IDs and official query splits.
- [x] Clean and sample training pairs. Check candidate and score alignment on dev and test.
- [x] Run a preliminary BM25 check on dev.
- [x] Build and validate four text features for each split.
- [x] Implement a shared ranking evaluator and verify all 4,000 dev rankings against the raw data.
- [x] Tune Linear SVM, k-NN, Decision Tree and Random Forest on dev.
- [x] Freeze settings, evaluate on test and inspect examples where rankings improved or worsened.
- [x] Implement and verify a plotting script for the experimental results.
- [ ] Write the 2–4 page report with results, limitations, references and AI usage disclosure.

## Reproduce preprocessing

Use Python 3.11. Download the [Ask Ubuntu dataset](https://github.com/taolei87/askubuntu) and place these four files in `data/raw/`. Keep the corpus compressed.

```text
data/raw/
├── text_tokenized.txt.gz
├── train_random.txt
├── dev.txt
└── test.txt
```

Run from the repository root.

```sh
python -m pip install pandas==2.2.3
python preprocess.py
```

[preprocess.py](preprocess.py) writes the following files to `data/processed/`.

| Output | Contents |
| --- | --- |
| `questions.csv` | 167,765 unique question IDs with titles and bodies. Read with `keep_default_na=False` to preserve two empty bodies. |
| `train_pairs.csv` | One row per pair with `query_id`, `candidate_id` and `label`. |
| `dev_pairs.csv`, `test_pairs.csv` | The same columns plus the original `candidate_position` and `bm25_score`. |
| `statistics.json` | Sampling settings, cleaning counts and split statistics. |

The optional [preprocessing notebook](notebooks/01_preprocessing.ipynb) reruns the script, checks a labeled example and pivots each evaluation split into aligned 200 × 20 matrices for candidate IDs, labels and scores.

## Dataset

| Split | Queries | Pairs | Positive | Negative | Queries without positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12,724 | 116,563 | 22,853 | 93,710 | 0 |
| Dev | 200 | 4,000 | 1,177 | 2,823 | 11 |
| Test | 200 | 4,000 | 1,078 | 2,922 | 14 |

Training positives come from duplicate-question links. We remove duplicate negatives, self-pairs and conflicts, then sample without replacement within each query using seed 42. We keep all positives and sample up to five negatives per positive. For 61 queries the pool is too small, so the overall ratio is about 4.10 negatives per positive.

Dev and test retain every original candidate. Their negatives come from search results and may be harder to distinguish than random training negatives.

## Build feature matrices

After preprocessing, run these commands from the repository root.

```sh
python -m pip install numpy==2.2.6 scikit-learn==1.7.2
python features.py
```

[features.py](features.py) lowercases and splits on whitespace, preserving punctuation, version strings and single-character tokens as supplied. Separate L2-normalized TF-IDF vectorizers were fitted on the 62,601 unique training questions. The title vocabulary contains 23,066 tokens and the body vocabulary contains 228,791. Sparse row products compute cosine only for requested pairs. Empty or out-of-vocabulary vectors yield zero cosine.

Each `data/processed/{split}_features.csv` has seven columns. The two IDs and label match the corresponding pairs CSV in row order. Only the four columns listed below enter the model. Jaccard and length use all tokens, including unseen words.

```python
import pandas as pd

train = pd.read_csv("data/processed/train_features.csv")
columns = ["title_cosine", "body_cosine", "title_jaccard", "title_length_diff"]
X_train = train[columns].to_numpy()
y_train = train.label.to_numpy()
print(X_train.shape, y_train.shape)  # (116563, 4) (116563,)
```

### Verify the CSV files

Run these PowerShell commands from the project root after both scripts finish.

```powershell
Get-Content data/processed/train_features.csv -TotalCount 3
python -c "import pandas as pd; from features import DATA, FEATURES; [print(p.name, f.shape, int(f[FEATURES].isna().sum().sum())) for p in sorted(DATA.glob('*_features.csv')) for f in [pd.read_csv(p)]]"
```

Expect a header and two sample rows, followed by these shapes and missing feature counts.

```text
dev_features.csv (4000, 7) 0
test_features.csv (4000, 7) 0
train_features.csv (116563, 7) 0
```

The [feature notebook](notebooks/02_feature_engineering.ipynb) checks alignment and ranges, summarizes training features by label and reshapes dev from 4,000 × 4 to 200 × 20 × 4. Test has the same dimensions.

## Run and verify the dev baseline

After preprocessing, run `python evaluation.py` from the repository root. BM25 uses the scores in `dev_pairs.csv` and needs no feature extraction. Expected output includes:

```text
Dev BM25 | 200 queries | 11 excluded
Hit@3 = 144/189 (76.19%)
MRR = 0.659864
```

[evaluation.py](evaluation.py) exports all 4,000 candidates to `results/dev_bm25_rankings.csv` and all 200 query summaries to `results/dev_bm25_queries.csv`. The 11 queries with no positives have blank rank and metric fields. The shared function `evaluate(pairs, scores)` accepts one finite score per pair in input order and returns rankings, query summaries and aggregate metrics.

Check a borderline miss in PowerShell.

```powershell
Import-Csv results/dev_bm25_rankings.csv | Where-Object query_id -eq 485183 | Select-Object -First 4 | Format-Table
```

The first four labels are 0, 0, 0, 1. Candidate 410134 ranks fourth, so this query contributes 0 to Hit@3 and 0.25 to MRR.

## Experiment design

1. Train each classifier on the same training pairs using the four text features only. BM25 scores, question IDs and labels are not input features.
2. Tune each classifier on dev by maximizing Hit@3, breaking ties with MRR. Equal candidate scores are ordered by ascending numeric candidate ID.
3. Freeze each classifier's selected settings and fitted model. Evaluate the saved models on the official test candidates without refitting or further tuning.
4. Compare each method with BM25 on the same split and count queries that gain or lose a top-three hit.

**Hit@3** is the fraction of evaluated queries with a relevant question in the top three. **MRR** averages the reciprocal rank of the first relevant question. Excluding queries with no relevant candidates leaves 189 dev and 186 test queries for every method.

## Train and tune classifiers

Install the remaining dependencies after building feature matrices.

```sh
python -m pip install joblib matplotlib
python train.py
```

[train.py](train.py) trains and evaluates 48 parameter combinations across four classifiers. Linear SVM and k-NN use a StandardScaler fitted on training features only, while the tree-based models use the original feature values. Linear SVM ranks candidates using its decision function; the other classifiers use the predicted probability of the positive class. The random seed is 42 for SVM and the tree-based models.

To run individual classifiers instead:

```sh
python train.py --model svm
python train.py --model knn
python train.py --model decision_tree
python train.py --model random_forest
```

| Model | Hyperparameter search |
| --- | --- |
| Linear SVM | `C`: 0.01, 0.1, 1, 10; `class_weight`: None, balanced |
| k-NN | `n_neighbors`: 3, 5, 10, 20, 50; `weights`: uniform, distance |
| Decision Tree | `max_depth`: 3, 5, 10, None; `min_samples_leaf`: 1, 5, 20 |
| Random Forest | `n_estimators`: 50, 100, 200; `max_depth`: 5, 10, None; `min_samples_leaf`: 1, 5 |

### Selected hyperparameters

| Model | Best settings on dev |
| --- | --- |
| Linear SVM | `C=0.01`, `class_weight=None` |
| k-NN | `n_neighbors=50`, `weights="uniform"` |
| Decision Tree | `max_depth=5`, `min_samples_leaf=1` |
| Random Forest | `n_estimators=50`, `max_depth=10`, `min_samples_leaf=1` |

The best fitted model for each classifier is saved as `trained_models/{model}.joblib`. The dev comparison table is saved to `results/dev_model_summary.csv`; per-model parameter trials, best settings, per-query summaries and rankings are also exported.

## Final test evaluation

Run the following after all four classifiers have been trained.

```sh
python test_models.py
```

[test_models.py](test_models.py) loads the four saved classifiers and scores the unchanged test candidates. It also evaluates BM25 on the same test pairs and exports the comparison table to `results/test_model_summary.csv`. The test script does not fit models or select hyperparameters.

## Experimental results

The following results are from the completed experiments. Hit counts are calculated over 189 valid dev queries and 186 valid test queries.

### Dev results

| Method | Hits | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 144/189 | 76.19% | 0.659864 |
| Linear SVM | 143/189 | 75.66% | **0.688202** |
| k-NN | 141/189 | 74.60% | 0.626851 |
| Decision Tree | 140/189 | 74.07% | 0.668237 |
| Random Forest | 151/189 | **79.89%** | 0.660419 |

### Test results

| Method | Hits | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 146/186 | **78.49%** | **0.680278** |
| Linear SVM | 145/186 | 77.96% | 0.666051 |
| k-NN | 145/186 | 77.96% | 0.616312 |
| Decision Tree | 129/186 | 69.35% | 0.585765 |
| Random Forest | 142/186 | 76.34% | 0.646574 |

Random Forest was selected as the strongest classifier on dev by Hit@3 (79.89%, a gain of 3.70 percentage points over BM25). Linear SVM achieved the highest dev MRR (0.688202). On test, BM25 achieved the best Hit@3 and MRR. Linear SVM and k-NN were closest to its Hit@3, each falling short by one successful query. Linear SVM had the higher test MRR of the two, but this observation does not change the model selection made on dev.

## Query-level case analysis

```sh
python analysis.py
```

[analysis.py](analysis.py) compares each model's test rankings against BM25. An improved query changes from a top-three miss to a hit; a worsened query changes from a hit to a miss. Unchanged means the hit status is unchanged, not necessarily the exact rank. Queries without relevant candidates are excluded.

| Model | Improved | Worsened | Unchanged | Net hits | Hit@3 change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear SVM | 23 | 24 | 139 | -1 | -0.54 |
| k-NN | 23 | 24 | 139 | -1 | -0.54 |
| Decision Tree | 20 | 37 | 129 | -17 | -9.14 |
| Random Forest | 24 | 28 | 134 | -4 | -2.15 |

While no classifier improved overall test Hit@3, every classifier improved at least 20 individual queries. Random Forest improved 24 but worsened 28, leaving a net loss of four hits. Decision Tree had the largest net loss.

### Improvement example

Query 25746: "/etc/x11/xorg.conf doesn't exist?"

The relevant candidate 166968 ("/etc/x11/xorg.conf file is not available") moved from rank 8 under BM25 to rank 1 under all four classifiers. Its title cosine similarity was approximately 0.558, compared with 0.015 for the original BM25 top-ranked candidate. The relevant candidate also had a title length difference of 0. This illustrates a case where title similarity may help reranking.

### Worsening example

Query 20015: "Firefox application associations not working"

The relevant candidate 79592 ("firefox: open downloaded files with system default application") fell from rank 2 under BM25 to rank 4 under Linear SVM and k-NN. An unrelated candidate about editing file type associations had a higher title cosine similarity (0.498 versus 0.283 for the relevant candidate). Similar vocabulary without the same specific issue may explain this error; the feature scores alone do not establish which feature caused the prediction.

The script exports the aggregate hit changes, per-query comparisons, and up to three examples of each outcome per model. Example selection is deterministic by query ID.

## Visualize results

```sh
python plot_results.py
```

[plot_results.py](plot_results.py) reads the dev, test and case summary CSV files and exports three 300 DPI PNG figures to `results/figures/`:

- `hit_at_3.png`: Dev and test Hit@3 comparison.
- `mrr.png`: Dev and test MRR comparison.
- `query_changes.png`: Improved vs. worsened test queries.

## Reproduce the complete experiment

After downloading the raw data and installing the dependencies, run these scripts from the repository root in order.

```sh
python preprocess.py
python features.py
python evaluation.py
python train.py
python test_models.py
python analysis.py
python plot_results.py
```

### Generated outputs

| Path | Contents |
| --- | --- |
| `results/dev_model_summary.csv` | Dev metrics and selected parameters |
| `results/dev_{model}_tuning.csv` | All dev parameter trials |
| `results/dev_{model}_best.json` | Selected parameters and metrics |
| `trained_models/{model}.joblib` | Four fitted classifiers, including preprocessing pipelines where applicable |
| `results/test_model_summary.csv` | Final test metrics for BM25 and the four classifiers |
| `results/{split}_{method}_rankings.csv` | Per-candidate scores, labels and ranks |
| `results/{split}_{method}_queries.csv` | Per-query evaluation metrics |
| `results/test_case_summary.csv` | Improved, worsened and unchanged hit counts |
| `results/test_query_comparison.csv` | Query-level rank and metric changes |
| `results/test_case_examples.csv` | Example queries, candidate titles, scores, ranks and features |
| `results/figures/` | Three result visualizations |

## Limitations and conclusion

- Training negatives are randomly sampled, while dev and test negatives come from BM25 search results. The latter may be harder to distinguish, creating a possible train/evaluation mismatch.
- The four lexical features capture title/body similarity and title length, but they do not directly represent semantic meaning or whether the answers solve the same problem.
- The experiment reranks only the 20 supplied candidates. Queries without a relevant candidate cannot be improved by reranking alone and are excluded from the aggregate metrics.
- The dev-to-test differences may reflect split differences or model selection on dev; these results alone do not establish overfitting or a statistically significant difference.

Random Forest improved dev Hit@3, but the gains did not generalize to an overall improvement over BM25 on test. The query-level analysis shows that learned reranking can help some queries while harming others. Under the current four-feature setup, BM25 remains the strongest overall test method. Future work could investigate harder training negatives, richer semantic features or combining BM25 with learned relevance scores, evaluated using a fresh held-out test set.

## Dataset reference

- [Ask Ubuntu dataset](https://github.com/taolei87/askubuntu) (official corpus and query splits used in this project).

The final 2–4 page report will include the results, limitations, references and AI usage disclosure.
