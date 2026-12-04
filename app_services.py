"""Connect the Streamlit app to the live catalog and its existing local models."""

import json
import pickle
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date
from functools import cached_property
from math import ceil, isfinite
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from arabic_sentiment import clean_arabic_review, review_language
from catalog import CatalogError, Movie, MovieFilters, MoviePage, TMDBCatalog, release_range
from recommender import clean_review, get_recommendations, parse_list_field, predict_sentiment
from title_search import TitleIndex

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MOVIE_SNAPSHOT = BASE_DIR / "tmdb_90k_movies.csv"
PAGE_SIZE = 20
PERSONAL_SEED_LIMIT = 5
PERSONAL_RESULT_LIMIT = 10
_PERSONAL_GENRE_WEIGHT = 0.20
_UNRELEASED_STATUSES = {"In Production", "Planned", "Post Production", "Rumored"}

load_dotenv(BASE_DIR / ".env")

# TMDB movie genre identifiers shared by Discover and the original snapshot.
GENRES = {
    28: ("Action", "أكشن"), 12: ("Adventure", "مغامرة"), 16: ("Animation", "رسوم متحركة"),
    35: ("Comedy", "كوميديا"), 80: ("Crime", "جريمة"), 99: ("Documentary", "وثائقي"),
    18: ("Drama", "دراما"), 10751: ("Family", "عائلي"), 14: ("Fantasy", "خيال"),
    36: ("History", "تاريخ"), 27: ("Horror", "رعب"), 10402: ("Music", "موسيقى"),
    9648: ("Mystery", "غموض"), 10749: ("Romance", "رومانسية"),
    878: ("Science Fiction", "خيال علمي"), 10770: ("TV Movie", "فيلم تلفزيوني"),
    53: ("Thriller", "إثارة"), 10752: ("War", "حرب"), 37: ("Western", "غرب أمريكي"),
}
GENRE_IDS = {labels[0]: genre_id for genre_id, labels in GENRES.items()}
LOCAL_SORTS = {
    "popularity.desc": ("popularity", False),
    "primary_release_date.desc": ("release_date", False),
    "primary_release_date.asc": ("release_date", True),
    "title.asc": ("title_sort", True),
    "title.desc": ("title_sort", False),
}
LEGACY_COLS = (
    "movie_id", "title", "title_display", "overview", "genres", "release_date", "runtime",
    "popularity", "poster_url", "certification", "director",
)


@dataclass(frozen=True)
class PersonalRecommendation:
    movie: Movie
    seed: Movie
    matched_genre_id: int | None
    score: float
    source: str


class LegacyCatalog:
    def __init__(self, snapshot: Path):
        rows = pd.read_csv(snapshot, usecols=LEGACY_COLS, keep_default_na=False, low_memory=False)
        rows.set_index("movie_id", inplace=True)
        if not rows.index.is_unique:
            raise ValueError("The movie snapshot contains duplicate movie IDs.")
        rows["popularity"] = pd.to_numeric(rows["popularity"], errors="coerce")
        rows["runtime"] = pd.to_numeric(rows["runtime"], errors="coerce").fillna(0).astype(int)
        rows["title_sort"] = rows["title"].str.casefold()
        genre_sets = {
            text: tuple(GENRE_IDS[name] for name in parse_list_field(text) if name in GENRE_IDS)
            for text in rows["genres"].unique()
        }
        rows["genre_ids"] = rows["genres"].map(genre_sets)
        self.rows = rows
        self.count = len(rows)

    @cached_property
    def index(self) -> TitleIndex:
        entries = ((int(movie_id), (title, display)) for movie_id, title, display in
                   self.rows[["title", "title_display"]].itertuples(index=True, name=None))
        return TitleIndex(entries)

    def genres(self, locale: str = "en-US") -> dict[int, str]:
        language_index = 1 if locale.startswith("ar") else 0
        return {i: labels[language_index] for i, labels in GENRES.items()}

    def certifications(self, country: str) -> tuple[str, ...]:
        return ()

    def _movie(self, movie_id: int, row: pd.Series, locale: str) -> Movie:
        names = self.genres(locale)
        release_date = row["release_date"]
        return Movie(
            id=int(movie_id), title=row["title_display"], title_en=row["title"],
            original_title=row["title"], overview=row["overview"],
            poster_url=row["poster_url"].replace("/w500/", "/w342/"),
            release_date=release_date if isinstance(release_date, str) else "",
            runtime=int(row["runtime"]) or None,
            popularity=None if pd.isna(row["popularity"]) else float(row["popularity"]),
            genre_ids=row["genre_ids"], genres=tuple(names[i] for i in row["genre_ids"]),
            certifications=(("", row["certification"]),) if row["certification"] else (),
            director=row["director"], aliases=tuple(dict.fromkeys((row["title"], row["title_display"]))),
        )

    def details(self, movie_id: int, locale: str = "en-US") -> Movie | None:
        if movie_id not in self.rows.index:
            return None
        return self._movie(movie_id, self.rows.loc[movie_id], locale)

    def suggest_titles(self, query: str) -> Iterable[str]:
        matches = self.index.search(query, limit=4)
        if not matches:
            return ()
        threshold = max(0.82, matches[0][1] - 0.08)
        return tuple(dict.fromkeys(self.rows.at[movie_id, "title"]
                                   for movie_id, score in matches if score >= threshold))[:2]

    def browse(
        self, query: str, filters: MovieFilters, page: int = 1, locale: str = "en-US"
    ) -> MoviePage:
        if (filters.country or filters.min_rating is not None or filters.certification
                or filters.spoken_language or filters.original_language):
            raise CatalogError("invalid_filters", "These filters require the live movie catalog.")
        start, end = release_range(filters)
        rows = self.rows
        if filters.genre_ids:
            genres = set(filters.genre_ids)
            rows = rows[rows["genre_ids"].map(genres.issubset)]
        if filters.min_popularity is not None:
            rows = rows[rows["popularity"].ge(filters.min_popularity)]
        if start:
            rows = rows[rows["release_date"].ge(start)]
        if end:
            rows = rows[rows["release_date"].ne("") & rows["release_date"].le(end)]
        page = max(1, page)
        if query.strip():
            allowed_ids = None if len(rows) == self.count else set(rows.index)
            matches = self.index.search(query, limit=self.count, allowed_ids=allowed_ids)
            ids = [movie_id for movie_id, _ in matches]
            rows = rows.loc[ids].assign(relevance=[score for _, score in matches])
        if query.strip() and filters.sort_by == "relevance":
            rows = rows.sort_values(["relevance", "popularity", "movie_id"], ascending=[False, False, True])
        else:
            sort_col, asc = LOCAL_SORTS.get(filters.sort_by, ("popularity", False))
            if sort_col == "release_date":
                rows = rows.assign(release_date=rows["release_date"].replace("", None))
            rows = rows.sort_values([sort_col, "movie_id"], ascending=[asc, True], na_position="last")
        total_pages = ceil(len(rows) / PAGE_SIZE)
        page_rows = rows.iloc[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
        movies = tuple(self._movie(movie_id, row, locale) for movie_id, row in page_rows.iterrows())
        return MoviePage(movies=movies, page=page, has_next=page < total_pages, total_pages=total_pages)

    def recommendations(
        self, movie_id: int, locale: str = "en-US", *, limit: int = 5
    ) -> tuple[Movie, ...]:
        artifacts = _recommendation_artifacts()
        if movie_id not in self.rows.index or artifacts is None:
            return ()
        movies, matrix, genres = artifacts
        try:
            recommendations = get_recommendations("", movies, matrix, genres, top_n=limit, movie_id=movie_id)
        except ValueError:
            return ()
        return tuple(
            replace(movie, similarity=row.similarity, genre_match=row.genre_match)
            for row in recommendations.itertuples(index=False)
            if (movie := self.details(row.movie_id, locale)) is not None
        )


@st.cache_resource
def load_legacy() -> LegacyCatalog | None:
    return LegacyCatalog(MOVIE_SNAPSHOT) if MOVIE_SNAPSHOT.is_file() else None


@st.cache_resource
def load_live(_legacy: LegacyCatalog | None) -> TMDBCatalog | None:
    return TMDBCatalog.from_env(suggest_titles=_legacy.suggest_titles if _legacy else None)


def _load_pickles(*names: str) -> tuple | None:
    paths = tuple(MODELS_DIR / name for name in names)
    if not all(path.is_file() for path in paths):
        return None
    values = []
    for path in paths:
        with path.open("rb") as handle:
            values.append(pickle.load(handle))
    return tuple(values)


@st.cache_resource
def _recommendation_artifacts() -> tuple | None:
    return _load_pickles("movies_clean.pkl", "movies_tfidf_matrix.pkl", "movies_genre_matrix.pkl")


@st.cache_resource
def _arabic_sentiment() -> dict:
    artifacts = _load_pickles("arabic_sentiment.pkl")
    return artifacts[0] if artifacts else {}


@st.cache_resource
def load_sentiment(language: str = "en") -> tuple | None:
    if language == "ar":
        return _arabic_sentiment().get("model")
    return _load_pickles("sentiment_vectorizer.pkl", "sentiment_model.pkl")


@st.cache_data
def evaluation_summary() -> dict:
    path = MODELS_DIR / "evaluation_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    summary["arabic_sentiment_metrics"] = _arabic_sentiment().get("metrics")
    return summary


def analyze_review(text: str) -> tuple[str, float]:
    language = review_language(text)
    assets = load_sentiment(language)
    if assets is None:
        raise LookupError(f"The {language} sentiment model is unavailable.")
    cleaner = clean_arabic_review if language == "ar" else clean_review
    return predict_sentiment(text, *assets, require_features=True, cleaner=cleaner)


def recommend(
    movie: Movie, live: TMDBCatalog | None, legacy: LegacyCatalog | None, locale: str = "en-US",
    *, limit: int = 5,
) -> tuple[tuple[Movie, ...], str]:
    if live:
        try:
            results = live.recommendations(movie.id, locale)
        except CatalogError:
            if not legacy or movie.id not in legacy.rows.index:
                raise
        else:
            if results:
                return tuple(results)[:limit], "tmdb"
    results = legacy.recommendations(movie.id, locale, limit=limit) if legacy else ()
    if movie.prefers_arabic_recommendations:
        results = tuple(candidate for candidate in results if candidate.original_language == "ar")
    return results, "legacy" if results else "none"


def recommend_personal(
    seeds: Iterable[Movie], genre_ids: Iterable[int], live: TMDBCatalog | None,
    legacy: LegacyCatalog | None, locale: str = "en-US",
) -> tuple[PersonalRecommendation, ...]:
    """Rank candidates by their strongest film match and coverage of selected genres."""
    seeds_by_id: dict[int, Movie] = {}
    for seed in seeds:
        seeds_by_id.setdefault(seed.id, seed)
        if len(seeds_by_id) > PERSONAL_SEED_LIMIT:
            break
    if not 1 <= len(seeds_by_id) <= PERSONAL_SEED_LIMIT:
        raise ValueError(f"Choose between 1 and {PERSONAL_SEED_LIMIT} films.")

    strongest: dict[int, tuple[float, Movie, Movie, str]] = {}
    errors: list[CatalogError] = []
    today = date.today().isoformat()
    for seed in seeds_by_id.values():
        try:
            candidates, source = recommend(seed, live, legacy, locale, limit=PERSONAL_RESULT_LIMIT)
        except CatalogError as exc:
            errors.append(exc)
            continue

        for movie in candidates:
            if movie.release_date > today or movie.release_status in _UNRELEASED_STATUSES:
                continue
            similarity = movie.similarity
            if movie.id in seeds_by_id or similarity is None or not isfinite(similarity) or similarity <= 0:
                continue
            similarity = min(similarity, 1.0)
            previous = strongest.get(movie.id)
            if previous is None or similarity > previous[0]:
                strongest[movie.id] = (similarity, movie, seed, source)

    if len(errors) == len(seeds_by_id):
        raise errors[0]

    preferred_genres = tuple(dict.fromkeys(genre_ids))
    ranked = []
    for similarity, movie, seed, source in strongest.values():
        matched = tuple(genre_id for genre_id in preferred_genres if genre_id in movie.genre_ids)
        score = similarity
        if preferred_genres:
            coverage = len(matched) / len(preferred_genres)
            score = (1.0 - _PERSONAL_GENRE_WEIGHT) * similarity + _PERSONAL_GENRE_WEIGHT * coverage
        ranked.append(PersonalRecommendation(
            movie=movie, seed=seed, matched_genre_id=matched[0] if matched else None,
            score=score, source=source,
        ))

    ranked.sort(key=lambda result: result.score, reverse=True)
    return tuple(ranked[:PERSONAL_RESULT_LIMIT])
