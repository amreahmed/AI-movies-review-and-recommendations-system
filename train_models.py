import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from recommender import (
    build_description_text,
    build_genre_tokens,
    clean_review,
    combine_weighted_matrices,
    get_recommendations,
    parse_list_field,
    predict_sentiment,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def train_sentiment_model(imdb_path: Path) -> tuple[TfidfVectorizer, LogisticRegression, dict]:
    df = pd.read_csv(imdb_path)
    total_raw = len(df)
    df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)
    df["clean_review"] = df["review"].apply(clean_review)
    y = (df["sentiment"] == "positive").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = LogisticRegression(max_iter=1000, C=1.5, random_state=42)
    classifier.fit(X_train_vec, y_train)

    y_pred = classifier.predict(X_test_vec)

    metrics = {
        "raw_reviews": int(total_raw),
        "unique_reviews": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
    }

    print("=== Sentiment Classifier Evaluation (Held-out 20% Test Set) ===")
    print(f"Unique reviews: {metrics['unique_reviews']:,} (Train: {metrics['train_samples']:,}, Test: {metrics['test_samples']:,})")
    print(f"Accuracy : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"F1-Score : {metrics['f1_score']:.4f} ({metrics['f1_score'] * 100:.2f}%)")

    return vectorizer, classifier, metrics


def build_recommender(movies_path: Path) -> tuple[pd.DataFrame, object, object]:
    df = pd.read_csv(movies_path, low_memory=False)
    df["overview"] = df["overview"].fillna("").astype(str)
    df["director"] = df["director"].fillna("").astype(str)
    df["poster_url"] = df["poster_url"].fillna("").astype(str)
    df["certification"] = df["certification"].fillna("").astype(str)
    df["year"] = df["release_date"].fillna("").astype(str).str[:4]
    df["runtime"] = pd.to_numeric(df["runtime"], errors="coerce").fillna(0).astype(int)

    genres_list = df["genres"].apply(parse_list_field)
    df["genres_display"] = genres_list.apply(lambda items: ", ".join(items) if items else "General")

    desc_text = build_description_text(df)
    genre_tokens = build_genre_tokens(genres_list)

    desc_vec = TfidfVectorizer(stop_words="english", max_features=35000, min_df=2, sublinear_tf=True)
    desc_matrix = desc_vec.fit_transform(desc_text)

    genre_vec = TfidfVectorizer(lowercase=True)
    genre_matrix = genre_vec.fit_transform(genre_tokens)

    combined_matrix = combine_weighted_matrices(desc_matrix, genre_matrix)

    clean_cols = [
        "movie_id", "title_display", "year", "runtime",
        "certification", "director", "genres_display", "overview", "poster_url",
    ]
    clean_movies = df[clean_cols].copy()
    print(f"\n=== Movie Recommender Built: {len(clean_movies):,} movies | TF-IDF shape={combined_matrix.shape} ===")
    return clean_movies, combined_matrix, genre_matrix


def run_sample_checks(
    sent_vec: TfidfVectorizer,
    sent_model: LogisticRegression,
    movies_df: pd.DataFrame,
    combined_matrix: object,
    genre_matrix: object,
) -> dict:
    sample_reviews = [
        "An incredible film with great acting, strong emotions, and a brilliant ending!",
        "The movie was boring, slow, and a complete waste of two hours.",
        "This movie was not good at all.",
        "Visual effects were nice, I really enjoyed every minute of it.",
    ]
    sentiment_examples = []
    print("\n=== Sample Sentiment Checks ===")
    for text in sample_reviews:
        label, conf = predict_sentiment(text, sent_vec, sent_model)
        sentiment_examples.append({"review": text, "predicted": label, "confidence": round(conf, 4)})
        print(f"  [{label.upper()} {conf:.1%}] {text}")

    sample_titles = [
        "Avatar",
        "Spider-Man (2002)",
        "The Dark Knight",
        "Dune: Part Two",
        "Inside Out 2 (2024)",
        "Oppenheimer",
    ]
    recommendation_examples = {}
    print("\n=== Sample Recommendation Cases (Top 5) ===")
    for title in sample_titles:
        recs = get_recommendations(title, movies_df, combined_matrix, genre_matrix, top_n=5)
        recommendation_examples[title] = [
            {
                "title": row["title_display"],
                "year": row["year"],
                "genres": row["genres_display"],
                "cosine_similarity": round(float(row["similarity"]), 4),
                "genre_match": round(float(row["genre_match"]), 4),
            }
            for _, row in recs.iterrows()
        ]
        summary = ", ".join(
            f"{r['title']} ({r['cosine_similarity']:.0%})" for r in recommendation_examples[title]
        )
        print(f"  {title} -> {summary}")

    return {
        "sentiment_examples": sentiment_examples,
        "recommendation_examples": recommendation_examples,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    imdb_path = BASE_DIR / "IMDB Dataset.csv"
    movies_path = BASE_DIR / "tmdb_90k_movies.csv"

    sent_vec, sent_model, metrics = train_sentiment_model(imdb_path)
    movies_df, combined_matrix, genre_matrix = build_recommender(movies_path)
    examples = run_sample_checks(sent_vec, sent_model, movies_df, combined_matrix, genre_matrix)

    evaluation_summary = {
        "sentiment_metrics": metrics,
        "movie_count": int(len(movies_df)),
        "recent_movies_2024_plus": int((pd.to_numeric(movies_df["year"], errors="coerce") >= 2024).sum()),
        **examples,
    }

    with open(MODELS_DIR / "sentiment_vectorizer.pkl", "wb") as f:
        pickle.dump(sent_vec, f)
    with open(MODELS_DIR / "sentiment_model.pkl", "wb") as f:
        pickle.dump(sent_model, f)
    with open(MODELS_DIR / "movies_clean.pkl", "wb") as f:
        pickle.dump(movies_df, f)
    with open(MODELS_DIR / "movies_tfidf_matrix.pkl", "wb") as f:
        pickle.dump(combined_matrix, f)
    with open(MODELS_DIR / "movies_genre_matrix.pkl", "wb") as f:
        pickle.dump(genre_matrix, f)
    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    print(f"\nSaved all models and evaluation summary to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
