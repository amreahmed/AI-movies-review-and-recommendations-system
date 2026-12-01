import ast
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

DESC_WEIGHT = 0.55
GENRE_WEIGHT = 0.45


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


def predict_sentiment(review_text: str, vectorizer, model) -> tuple[str, float]:
    cleaned = clean_review(review_text)
    if not cleaned:
        raise ValueError("Please write a short review in English before analyzing.")

    features = vectorizer.transform([cleaned])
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
) -> pd.DataFrame:
    matches = movies_df.index[movies_df["title_display"] == title_display].tolist()
    if not matches:
        raise ValueError(f"Movie not found: {title_display}")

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
    results = movies_df.iloc[ranked][cols].copy()
    results["similarity"] = [float(sims[i]) for i in ranked]
    results["genre_match"] = [float(genre_sims[i]) for i in ranked]
    return results.reset_index(drop=True)
