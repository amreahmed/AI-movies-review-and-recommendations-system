import ast
import re
import unicodedata
from collections.abc import Iterable
from math import sqrt

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

DESC_WEIGHT = 0.55
GENRE_WEIGHT = 0.45
_OVERVIEW_WORD = re.compile(r"[^\W\d_]{2,}")
_OVERVIEW_STOP_WORDS = ENGLISH_STOP_WORDS.union(
    {"الى", "ان", "او", "بعد", "حتى", "عن", "على", "عندما", "في", "قبل", "كان", "مع", "من", "هذا", "هذه", "هو", "هي"}
)


def _overview_words(overview: str) -> set[str]:
    normalized = unicodedata.normalize("NFKD", overview.casefold())
    text = "".join(
        char for char in normalized if char != "ـ" and unicodedata.category(char) not in {"Mn", "Mc", "Me", "Cf"}
    )
    return set(_OVERVIEW_WORD.findall(text)) - _OVERVIEW_STOP_WORDS


def _binary_cosine(left: set, right: set) -> float:
    return len(left & right) / sqrt(len(left) * len(right)) if left and right else 0.0


def live_content_similarity(
    seed_overview: str, candidate_overview: str, seed_genres: Iterable[int], candidate_genres: Iterable[int],
    *, seed_keywords: Iterable[int] = (), candidate_keywords: Iterable[int] = (),
    same_story: bool = False, shared_roles: int = 0, same_collection: bool = False,
) -> float:
    """Combine content overlap with stronger, explicitly corroborated story links."""
    words = _binary_cosine(_overview_words(seed_overview), _overview_words(candidate_overview))
    genres = _binary_cosine(set(seed_genres), set(candidate_genres))
    content = DESC_WEIGHT * words + GENRE_WEIGHT * genres
    themes = _binary_cosine(set(seed_keywords), set(candidate_keywords))
    match = max(content, .40 * content + .60 * themes)
    if same_story:
        story_weight = .70 + .20 * min(shared_roles / 6, 1.0)
        match += story_weight * (1.0 - match)
    if same_collection:
        match = max(match, .90 + .10 * content)
    return match


def clean_review(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_list_field(raw_value) -> list[str]:
    if not raw_value or pd.isna(raw_value):
        return []
    if isinstance(raw_value, list):
        return [str(item) for item in raw_value]
    text = str(raw_value).strip()
    if not text.startswith("["):
        return [part.strip() for part in text.split(",") if part.strip()]
    parsed = ast.literal_eval(text)
    items: list[str] = []
    for entry in parsed:
        if isinstance(entry, dict) and "name" in entry:
            items.append(str(entry["name"]))
        elif entry:
            items.append(str(entry))
    return items


def build_description_text(df: pd.DataFrame) -> pd.Series:
    title_col = df["title"].fillna("").astype(str)
    director_col = df["director"].fillna("").astype(str).str.replace(" ", "_", regex=False)
    overview_col = df["overview"].fillna("").astype(str)
    tagline_col = df["tagline"].fillna("").astype(str)
    keywords_col = df["keywords"].apply(lambda raw: " ".join(parse_list_field(raw)))
    combined = title_col + " " + director_col + " " + overview_col + " " + tagline_col + " " + keywords_col
    return combined.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def build_genre_tokens(genres_series: pd.Series) -> pd.Series:
    return genres_series.apply(
        lambda items: " ".join(item.replace(" ", "_") for item in items)
    )


def combine_weighted_matrices(desc_matrix, genre_matrix):
    weighted = hstack([np.sqrt(DESC_WEIGHT) * desc_matrix, np.sqrt(GENRE_WEIGHT) * genre_matrix])
    return normalize(weighted, norm="l2").tocsr()


def predict_sentiment(review_text: str, vectorizer, model, *, require_features: bool = False,
                      cleaner=clean_review) -> tuple[str, float]:
    cleaned = cleaner(review_text)
    if not cleaned:
        raise ValueError("Write a short review in a supported language before analyzing.")

    features = vectorizer.transform([cleaned])
    if require_features and not features.nnz:
        raise ValueError("The sentiment model did not recognize any review text.")
    pred_label = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    sentiment = "positive" if pred_label == 1 else "negative"
    confidence = float(probabilities[pred_label])
    return sentiment, confidence


def search_movie_titles(
    query: str,
    movies_df: pd.DataFrame,
    limit: int = 120,
    exclude_title: str | None = None,
) -> list[str]:
    subset = movies_df if exclude_title is None else movies_df[movies_df["title_display"] != exclude_title]
    cleaned = (query or "").strip()
    if not cleaned:
        return subset["title_display"].head(limit).tolist()

    mask = subset["title_display"].str.contains(cleaned, case=False, regex=False, na=False)
    matches = subset[mask]
    if matches.empty:
        return []

    starts = matches["title_display"].str.lower().str.startswith(cleaned.lower())
    ordered = pd.concat([matches[starts], matches[~starts]])
    return ordered["title_display"].head(limit).tolist()


def get_recommendations(
    title_display: str,
    movies_df: pd.DataFrame,
    combined_matrix,
    genre_matrix,
    top_n: int = 5,
    *,
    movie_id: int | None = None,
) -> pd.DataFrame:
    column, key = ("movie_id", movie_id) if movie_id is not None else ("title_display", title_display)
    matches = np.flatnonzero(movies_df[column].eq(key).to_numpy())
    if not len(matches):
        raise ValueError(f"Movie not found: {key}")

    idx = matches[0]
    sims = cosine_similarity(combined_matrix[idx], combined_matrix).flatten()
    genre_sims = cosine_similarity(genre_matrix[idx], genre_matrix).flatten()

    candidate_count = min(len(sims), top_n + 20)
    top_candidates = np.argpartition(sims, -candidate_count)[-candidate_count:]
    ranked = sorted(
        [int(i) for i in top_candidates if i != idx],
        key=lambda i: float(sims[i]),
        reverse=True,
    )[:top_n]

    cols = [
        "title_display", "year", "runtime", "certification",
        "director", "genres_display", "overview", "poster_url",
    ]
    if movie_id is not None:
        cols.insert(0, "movie_id")
    results = movies_df.iloc[ranked][cols].copy()
    results["similarity"] = [float(sims[i]) for i in ranked]
    results["genre_match"] = [float(genre_sims[i]) for i in ranked]
    return results.reset_index(drop=True)
