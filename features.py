"""Build aligned feature matrices from the outputs of preprocess.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent / "data" / "processed"
IDS = ["query_id", "candidate_id"]
FEATURES = ["title_cosine", "body_cosine", "title_jaccard", "title_length_diff"]


def pair_cosines(matrix, left, right, batch_size=4096):
    # L2-normalized rows turn cosine into a dot product. Empty rows give zero.
    scores = np.empty(len(left))
    for start in range(0, len(left), batch_size):
        batch = slice(start, start + batch_size)
        products = matrix[left[batch]].multiply(matrix[right[batch]])
        scores[batch] = products.sum(axis=1).A1
    return scores.clip(0, 1)


def build_features(questions, pairs):
    train_ids = np.unique(pairs["train"][IDS].to_numpy())
    used = np.unique(np.concatenate([p[IDS].to_numpy() for p in pairs.values()]))
    docs = questions.loc[used]
    positions = {
        split: tuple(docs.index.get_indexer(frame[col]) for col in IDS)
        for split, frame in pairs.items()
    }
    result = {key: np.empty((len(frame), len(FEATURES))) for key, frame in pairs.items()}
    print(f"Unique training questions: {len(train_ids)}")
    for column, field in enumerate(["title", "body"]):
        vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, norm="l2")
        vectorizer.fit(docs.loc[train_ids, field])
        matrix = vectorizer.transform(docs[field])
        print(f"{field} vocabulary: {matrix.shape[1]}")
        for split, (left, right) in positions.items():
            result[split][:, column] = pair_cosines(matrix, left, right)
        del matrix

    tokens = docs.title.str.lower().str.split()
    lengths = tokens.str.len().to_numpy()
    sets = [set(words) for words in tokens]
    for split, (left, right) in positions.items():
        x = result[split]
        for row, (i, j) in enumerate(zip(left, right)):
            a, b = sets[i], sets[j]
            x[row, 2] = len(a & b) / (len(a | b) or 1)
        x[:, 3] = np.abs(lengths[left] - lengths[right])
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values in {split}")
    return result


def main():
    questions = pd.read_csv(DATA / "questions.csv", index_col="question_id", keep_default_na=False)
    pairs = {s: pd.read_csv(DATA / f"{s}_pairs.csv") for s in ("train", "dev", "test")}
    for split, x in build_features(questions, pairs).items():
        frame = pairs[split][IDS].copy()
        frame[FEATURES] = x
        frame["title_length_diff"] = frame.title_length_diff.astype(int)
        frame["label"] = pairs[split].label
        path = DATA / f"{split}_features.csv"
        frame.to_csv(path, index=False)
        print(path.name, frame.shape, "X", x.shape)
        print(frame.head(2).to_string(index=False))


if __name__ == "__main__":
    main()
