# Reranking Ask Ubuntu Search Results with Pairwise Question Classification

Can a classifier move a related Ask Ubuntu question into the first three search results more often than BM25? For each evaluation query, we keep the same 20 candidates and rank them by the classifier's score. The labels measure question similarity. They do not establish whether an answer solves the user's problem.

## Progress

**The dev BM25 baseline is verified.** Next, train and tune four classifiers using the same evaluation rules.

- [x] Verify the source files, question IDs and official query splits.
- [x] Clean and sample training pairs. Check candidate and score alignment on dev and test.
- [x] Run a preliminary BM25 check on dev.
- [x] Build and validate four text features for each split.
- [x] Implement a shared ranking evaluator and verify all 4,000 dev rankings against the raw data.
- [ ] Tune Linear SVM, k-NN, Decision Tree and Random Forest on dev.
- [ ] Freeze settings, evaluate on test and inspect examples where rankings improved or worsened.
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

## Experiment plan

1. Use the verified dev BM25 results as the reference for model selection.
2. Score the same candidates with each classifier. Select settings by dev Hit@3, using MRR to break ties. Break equal ranking scores by ascending numeric candidate ID.
3. Compare the frozen models with BM25 on test. Count queries that gain or lose a top-three hit and examine examples of both outcomes when available.

**Hit@3** is the fraction of evaluated queries with a relevant question in the top three. **MRR** averages the reciprocal rank of the first relevant question. Excluding queries with no relevant candidates leaves 189 dev and 186 test queries for every method.
