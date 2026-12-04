"""Train the Arabic review classifier from the versioned OCA and Ar-MuSA film corpora."""

import argparse
import csv
import hashlib
import pickle
import re
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion

from arabic_sentiment import clean_arabic_review


BASE_DIR = Path(__file__).resolve().parent
OCA_COMMIT = "91d96548790f055e067ec90a0c80003bacf9120c"
OCA_URL = f"https://codeload.github.com/sinai-uja/OCA/zip/{OCA_COMMIT}"
OCA_SHA256 = "2cdc8424b0f1b1bc7cacc1b8e11d7ed9b50b8e9c84d2d3f1463a64d7cb9a183b"
FOLDS = 4
_LABELS = {"Neg": 0, "Pos": 1}
_SOURCE_SUFFIX = re.compile(r"(?:pos|neg)?\d*$", re.IGNORECASE)
_HEADER_DELIMITER = re.compile(r"[:：]")
_RATING = re.compile(r"(?:(?:ال)?تقي{1,2}م(?:\s+العام)?|تقييمي\s+الشخصي)\s*[:：]?\s*"
                     r"\d{1,2}(?:[.,٫]\d+)?(?:\s*[/\\]\s*\d{1,2})?")
_METADATA_HEADERS = {
    "اسم الفيلم", "اسم الفلم", "اسم الكاتب", "كتب", "اخراج", "خراج", "بطولة",
    "التقييم", "التقييم العام", "تقييمي الشخصي", "تقييم", "التقيم العام",
    "سنة الانتاج", "النوع", "المخرج", "ادوار اولي", "ادوار رييسية",
}

ARMUSA_COMMIT = "5226fcf892e87a64d1ee70eb90c63a9599cd253e"
ARMUSA_URL = f"https://huggingface.co/datasets/Skhaled/Ar-MUSA/resolve/{ARMUSA_COMMIT}"
_ARMUSA_BATCHES = {
    "1a": "1b820aeb893be96dd8ad3ef890d02370282e47852a7ae54a136ab6ba64ad35b4",
    "2a": "2661f87ecd1655b1464ec0b8fb717838f04a6c98b74b8599038e02e6552aa494",
    "2b": "d05653cab1af0b668ab0c7d4eaf56f4feb42b01d08581dac30849c3357d6aaac",
    "3a": "4d53772daa0804289e8516e1e1002e769a3843241fd2fd2e415601bd59357f60",
    "3c": "625976143c428a36096cf69a504b2bd2fe44f9dbea08dadbb8a0c7f5beb81018",
    "4a": "83a2a5a1f926506aec62ab43ab70e8b76d9187cb2605dd47eff80496ac96b101",
    "5b": "2773b9d2cc7b4930c9db4bf61eed9b828a5a9a5d9878996548fdff5b465ad2f8",
    "5c": "c0a6c5ff77587cf9d7bb67a6a05ffc6a622089842eaf1f0f778578d76dd9200e",
}
_ARMUSA_LABELS = {"0": 1, "1": 0}
_ARMUSA_GROUPS = {"1a": "1-4", "4a": "1-4"}


def checked_download(path: Path, url: str, sha256: str) -> Path:
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=40) as response:
            data = response.read()

    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Training data does not match the pinned source: {path}")
    if not path.is_file():
        write_atomic(path, data)
    return path


def write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def review_body(document: str) -> str:
    lines = []
    for line in document.splitlines():
        parts = _HEADER_DELIMITER.split(line, maxsplit=1)
        if len(parts) == 2 and clean_arabic_review(parts[0]) in _METADATA_HEADERS:
            if len(line) < 180:
                continue
            if rating := _RATING.search(line, 0, 180):
                line = line[rating.end():]
        lines.append(_RATING.sub(" ", line))
    return clean_arabic_review(" ".join(lines))


def load_oca(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    known = {}
    conflicting = set()
    raw_reviews = 0
    with ZipFile(checked_download(path, OCA_URL, OCA_SHA256)) as archive:
        for member in sorted(archive.namelist()):
            review_file = PurePosixPath(member)
            label_dir = review_file.parent.name
            if label_dir not in _LABELS or review_file.suffix.lower() != ".txt":
                continue
            raw_reviews += 1
            text = review_body(archive.read(member).decode("utf-8-sig"))
            if not text:
                continue
            source = _SOURCE_SUFFIX.sub("", review_file.stem).casefold()
            label = _LABELS[label_dir]
            previous = known.setdefault(text, (label, source))
            if previous[0] != label:
                conflicting.add(text)

    rows = [(text, label, source) for text, (label, source) in known.items() if text not in conflicting]
    text, labels, sources = map(np.asarray, zip(*rows, strict=True))
    features = TfidfVectorizer(analyzer="char", ngram_range=(5, 6), min_df=2).fit_transform(text)
    duplicate_pairs = np.argwhere(np.triu(cosine_similarity(features) >= .97, k=1))
    keep = np.ones(len(text), dtype=bool)
    for first, second in duplicate_pairs:
        keep[second] = False
        if labels[first] != labels[second]:
            keep[first] = False
    return text[keep], labels[keep], sources[keep], raw_reviews


def load_armusa(directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    known = {}
    duplicates = set()
    for batch, sha256 in _ARMUSA_BATCHES.items():
        filename = f"updated_annotation_{batch}.csv"
        url = f"{ARMUSA_URL}/Annotation{batch}/{filename}"
        path = checked_download(directory / filename, url, sha256)
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                label = _ARMUSA_LABELS.get(row["Transcript Sentiment [0|1|2]"].strip())
                text = clean_arabic_review(row["Transcript"])
                if label is None or not text:
                    continue
                # These two batches have adjacent recording IDs in the published data.
                group = "armusa:" + _ARMUSA_GROUPS.get(batch, batch[0])
                if (previous := known.setdefault(text, (label, group))) != (label, group):
                    duplicates.add(text)

    rows = [(text, label, source) for text, (label, source) in known.items() if text not in duplicates]
    texts, labels, sources = zip(*rows, strict=True)
    return np.asarray(texts), np.asarray(labels), np.asarray(sources)


def fit_model(texts, labels, weights):
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 max_features=50000, sublinear_tf=True)),
    ])
    classifier = LogisticRegression(C=4, max_iter=1000, class_weight="balanced", random_state=42)
    classifier.fit(vectorizer.fit_transform(texts), labels, sample_weight=weights)
    return vectorizer, classifier


def train(oca_path: Path, armusa_dir: Path) -> tuple[tuple, dict]:
    oca_texts, oca_labels, oca_sites, raw_reviews = load_oca(oca_path)
    armusa_texts, armusa_labels, armusa_groups = load_armusa(armusa_dir)
    different = ~np.isin(armusa_texts, oca_texts)
    armusa_texts, armusa_labels, armusa_groups = (values[different]
                                                 for values in (armusa_texts, armusa_labels, armusa_groups))
    texts = np.concatenate([oca_texts, armusa_texts])
    labels = np.concatenate([oca_labels, armusa_labels])
    groups = np.concatenate([np.char.add("oca:", oca_sites), armusa_groups])
    is_oca = np.arange(len(texts)) < len(oca_texts)
    weights = np.where(is_oca, 3., 1.)
    strata = labels + 2 * is_oca
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    predictions = np.empty_like(labels)
    for train_indices, test_indices in splitter.split(texts, strata, groups):
        vectorizer, classifier = fit_model(texts[train_indices], labels[train_indices], weights[train_indices])
        predictions[test_indices] = classifier.predict(vectorizer.transform(texts[test_indices]))

    metrics = {
        "source_commits": {"OCA": OCA_COMMIT, "Ar-MuSA": ARMUSA_COMMIT},
        "oca_raw_reviews": raw_reviews,
        "oca_reviews": len(oca_texts),
        "oca_sites": len(set(oca_sites)),
        "armusa_transcripts": len(armusa_texts),
        "armusa_batch_groups": len(set(armusa_groups)),
        "train_samples": len(texts),
        "test_samples": len(predictions),
        "folds": FOLDS,
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "f1_score": round(float(f1_score(labels, predictions)), 4),
        "oca_accuracy": round(float(accuracy_score(oca_labels, predictions[is_oca])), 4),
        "armusa_accuracy": round(float(accuracy_score(armusa_labels, predictions[~is_oca])), 4),
    }
    return fit_model(texts, labels, weights), metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=BASE_DIR / "data" / "oca_movie_reviews.zip")
    parser.add_argument("--transcripts", type=Path, default=BASE_DIR / "data" / "armusa_reviews")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "models" / "arabic_sentiment.pkl")
    args = parser.parse_args()
    model, metrics = train(args.archive, args.transcripts)
    write_atomic(args.output, pickle.dumps({"model": model, "metrics": metrics}))
    print(f"{metrics['oca_reviews']} written OCA reviews and {metrics['armusa_transcripts']} Ar-MuSA transcripts.")
    print(f"Grouped evaluation ({metrics['folds']} folds): "
          f"accuracy {metrics['accuracy']:.2%}, F1 {metrics['f1_score']:.2%}.")
    print(f"OCA accuracy {metrics['oca_accuracy']:.2%}, Ar-MuSA accuracy {metrics['armusa_accuracy']:.2%}.")
    print(f"Saved Arabic classifier: {args.output}")


if __name__ == "__main__":
    main()
