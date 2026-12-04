"""Live TMDB movie catalog and the shared catalog data models."""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from typing import Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from recommender import live_content_similarity
from title_search import hamza_query_variants, has_arabic, query_variants, title_score


TMDB_API = "https://api.themoviedb.org/3"
TMDB_IMAGE = "https://image.tmdb.org/t/p"
TMDB_PAGE_LIMIT = 500
SEARCH_PAGE_SIZE = 20
SEARCH_COMPLETE_PAGE_BUDGET = 4
RECOMMENDATION_LIMIT = 6
RECOMMENDATION_DETAIL_LIMIT = 14
_STORY_SOURCE_JOBS = {"Novel", "Book", "Short Story"}
_STORY_WORD = re.compile(r"[^\W\d_]+")
SORT_FIELDS = {
    "popularity": "popularity",
    "vote_average": "rating",
    "vote_count": "vote_count",
    "primary_release_date": "release_date",
    "title": "title",
    "original_title": "original_title",
}


@dataclass(frozen=True)
class Movie:
    id: int
    title: str
    original_title: str = ""
    title_ar: str = ""
    title_en: str = ""
    overview: str = ""
    overview_ar: str = ""
    overview_en: str = ""
    poster_url: str = ""
    backdrop_url: str = ""
    release_date: str = ""
    runtime: int | None = None
    rating: float | None = None
    vote_count: int = 0
    popularity: float | None = None
    genre_ids: tuple[int, ...] = ()
    genres: tuple[str, ...] = ()
    origin_countries: tuple[str, ...] = ()
    spoken_languages: tuple[str, ...] = ()
    original_language: str = ""
    certifications: tuple[tuple[str, str], ...] = ()
    director: str = ""
    aliases: tuple[str, ...] = ()
    similarity: float | None = None
    genre_match: float | None = None
    collection_id: int | None = None
    release_status: str = ""
    keywords: tuple[tuple[int, str], ...] = ()
    character_names: tuple[str, ...] = ()
    story_author_ids: tuple[int, ...] = ()

    @property
    def prefers_arabic_recommendations(self) -> bool:
        return self.original_language == "ar" or "EG" in self.origin_countries


@dataclass(frozen=True)
class MovieFilters:
    genre_ids: tuple[int, ...] = ()
    country: str | None = ""
    year_from: int | None = None
    year_to: int | None = None
    min_rating: float | None = None
    certification: str | None = ""
    certification_country: str | None = ""
    spoken_language: str | None = ""
    original_language: str | None = ""
    min_popularity: float | None = None
    date_from: str | None = ""
    date_to: str | None = ""
    sort_by: str = "relevance"


@dataclass(frozen=True)
class MoviePage:
    movies: tuple[Movie, ...]
    page: int = 1
    has_next: bool = False
    total_pages: int = 0
    notice: str = ""


class CatalogError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def release_range(filters: MovieFilters) -> tuple[str, str]:
    try:
        starts = [date.fromisoformat(filters.date_from)] if filters.date_from else []
        ends = [date.fromisoformat(filters.date_to)] if filters.date_to else []
        if filters.year_from is not None:
            starts.append(date(filters.year_from, 1, 1))
        if filters.year_to is not None:
            ends.append(date(filters.year_to, 12, 31))
    except (TypeError, ValueError, OverflowError):
        raise CatalogError("invalid_filters", "Choose valid release dates and years.") from None
    start = max(starts).isoformat() if starts else ""
    end = min(ends).isoformat() if ends else ""
    if start and end and start > end:
        raise CatalogError("invalid_filters", "The release date ranges do not overlap.")
    return start, end


def _translation(payload: dict, language: str, countries: tuple[str, ...], field: str) -> str:
    translations = (payload.get("translations") or {}).get("translations") or []
    choices = [
        (row.get("iso_3166_1"), (row.get("data") or {}).get(field))
        for row in translations
        if row.get("iso_639_1") == language
    ]
    for country in countries:
        for region, value in choices:
            if country == region and value and value.strip():
                return value.strip()
    return next((value.strip() for _, value in choices if value and value.strip()), "")


def _ordered_unique(values: Iterable) -> tuple:
    return tuple(dict.fromkeys(value for value in values if value))


def _movie(payload: dict, locale: str, genre_names: dict[int, str]) -> Movie:
    locale_lang, _, locale_country = locale.partition("-")
    original_title = payload.get("original_title") or ""
    title = payload.get("title") or original_title or str(payload["id"])
    overview = payload.get("overview") or ""
    original_language = payload.get("original_language") or ""
    preferred_ar = _ordered_unique((locale_country.upper() if locale_lang == "ar" else "", "EG", "SA"))
    preferred_en = _ordered_unique((locale_country.upper() if locale_lang == "en" else "", "US", "GB"))
    title_ar = _translation(payload, "ar", preferred_ar, "title")
    title_en = _translation(payload, "en", preferred_en, "title")
    overview_ar = _translation(payload, "ar", preferred_ar, "overview")
    overview_en = _translation(payload, "en", preferred_en, "overview")
    if not title_ar:
        title_ar = next((value for value in (title, original_title) if has_arabic(value)), "")
    if not title_en:
        if locale_lang == "en" and not has_arabic(title):
            title_en = title
        elif original_language == "en":
            title_en = original_title
    if not overview_ar and has_arabic(overview):
        overview_ar = overview
    if not overview_en and (locale_lang == "en" or original_language == "en") and not has_arabic(overview):
        overview_en = overview

    if locale_lang == "ar":
        title, overview = title_ar or title_en or title, overview_ar or overview_en or overview
    elif locale_lang == "en":
        title, overview = title_en or title, overview_en or overview

    genres = payload.get("genres") or []
    genre_ids = tuple(payload.get("genre_ids") or [genre["id"] for genre in genres])
    translated_genres = {genre["id"]: genre.get("name") for genre in genres}
    countries = payload.get("origin_country") or [
        row.get("iso_3166_1") for row in (payload.get("production_countries") or [])
    ]
    certifications = (
        (country["iso_3166_1"], release["certification"].strip())
        for country in ((payload.get("release_dates") or {}).get("results") or [])
        for release in (country.get("release_dates") or [])
        if country.get("iso_3166_1") and (release.get("certification") or "").strip()
    )
    credits = payload.get("credits") or {}
    director = next((
        member.get("name") or "" for member in (credits.get("crew") or [])
        if member.get("job") == "Director"
    ), "")
    keywords = tuple(
        (row["id"], row["name"])
        for row in ((payload.get("keywords") or {}).get("keywords") or [])
        if isinstance(row.get("id"), int) and row.get("name")
    )
    characters = (
        " ".join(_STORY_WORD.findall(role.partition("(")[0].casefold()))
        for member in (credits.get("cast") or [])[:20]
        for role in (member.get("character") or "").split(" / ")
    )
    alternative_titles = (payload.get("alternative_titles") or {}).get("titles") or []
    translated_titles = (
        (row.get("data") or {}).get("title")
        for row in ((payload.get("translations") or {}).get("translations") or [])
    )
    vote_count = payload.get("vote_count") or 0
    poster = payload.get("poster_path")
    backdrop = payload.get("backdrop_path")
    collection = payload.get("belongs_to_collection")
    collection_id = collection.get("id") if isinstance(collection, dict) else None
    return Movie(
        id=int(payload["id"]),
        title=title,
        original_title=original_title,
        title_ar=title_ar,
        title_en=title_en,
        overview=overview,
        overview_ar=overview_ar,
        overview_en=overview_en,
        poster_url=f"{TMDB_IMAGE}/w500{poster}" if poster else "",
        backdrop_url=f"{TMDB_IMAGE}/w1280{backdrop}" if backdrop else "",
        release_date=payload.get("release_date") or "",
        runtime=payload.get("runtime") or None,
        rating=payload.get("vote_average") if vote_count else None,
        vote_count=vote_count,
        popularity=payload.get("popularity"),
        genre_ids=genre_ids,
        genres=_ordered_unique(translated_genres.get(key) or genre_names.get(key) for key in genre_ids),
        origin_countries=_ordered_unique(countries),
        spoken_languages=_ordered_unique(row.get("iso_639_1") for row in (payload.get("spoken_languages") or [])),
        original_language=original_language,
        certifications=_ordered_unique(certifications),
        director=director,
        aliases=_ordered_unique((
            title, original_title, title_ar, title_en,
            *(row.get("title") for row in alternative_titles), *translated_titles,
        )),
        collection_id=collection_id if isinstance(collection_id, int) else None,
        release_status=payload.get("status") or "",
        keywords=keywords,
        character_names=_ordered_unique(name for name in characters if " " in name),
        story_author_ids=_ordered_unique(
            member.get("id") for member in (credits.get("crew") or [])
            if member.get("job") in _STORY_SOURCE_JOBS and isinstance(member.get("id"), int)
        ),
    )


def _matching_overviews(seed: Movie, candidate: Movie) -> tuple[str, str]:
    for source, related in ((seed.overview_en, candidate.overview_en), (seed.overview_ar, candidate.overview_ar)):
        if source and related:
            return source, related
    if has_arabic(seed.overview) == has_arabic(candidate.overview):
        return seed.overview, candidate.overview
    return "", ""


def _story_keywords(seed: Movie) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Find tags that name a character and a pair that actually appears in the plot."""
    names = set(seed.character_names)
    surnames = {name.rsplit(" ", 1)[-1] for name in names if len(name.rsplit(" ", 1)[-1]) >= 5}
    plot = " " + " ".join(_STORY_WORD.findall((seed.overview_en or seed.overview).casefold())) + " "
    characters, topics = [], []
    for keyword_id, label in seed.keywords:
        label = " ".join(_STORY_WORD.findall(label.casefold()))
        if label in names or label in surnames:
            characters.append(keyword_id)
        elif len(label) >= 4 and f" {label} " in plot:
            topics.append((len(label), keyword_id))
    topics.sort(reverse=True)
    return tuple(characters[:2]), tuple(keyword_id for _, keyword_id in topics[:2]) if len(topics) >= 2 else ()


def _minimum(value: float | None, threshold: float | None) -> bool:
    return threshold is None or (value is not None and value >= threshold)


def _summary_matches(movie: Movie, filters: MovieFilters, start: str, end: str) -> bool:
    return (
        set(filters.genre_ids).issubset(movie.genre_ids)
        and (not filters.original_language or movie.original_language == filters.original_language.lower())
        and _minimum(movie.rating, filters.min_rating)
        and _minimum(movie.popularity, filters.min_popularity)
        and (not start or movie.release_date >= start)
        and (not end or "" < movie.release_date <= end)
    )


def _detail_matches(movie: Movie, filters: MovieFilters) -> bool:
    return (
        (not filters.country or filters.country.upper() in movie.origin_countries)
        and (not filters.spoken_language or filters.spoken_language.lower() in movie.spoken_languages)
        and (not filters.certification or (
            (filters.certification_country or "").upper(), filters.certification
        ) in movie.certifications)
    )


def _sort_search(ranked: list[tuple[Movie, float]], sort_by: str) -> tuple[Movie, ...]:
    ranked.sort(key=lambda entry: (entry[1], entry[0].popularity or 0), reverse=True)
    movies = [movie for movie, _ in ranked]
    if sort_by == "relevance":
        return tuple(movies)
    field, direction = sort_by.split(".")
    attr = SORT_FIELDS[field]
    known, missing = [], []
    for movie in movies:
        value = getattr(movie, attr)
        if value is None or value == "":
            missing.append(movie)
        else:
            known.append((value.casefold() if isinstance(value, str) else value, movie))
    known.sort(key=lambda entry: entry[0], reverse=direction == "desc")
    return tuple(movie for _, movie in known) + tuple(missing)


def _valid_response(path: str, payload) -> bool:
    if path in {"/configuration/countries", "/configuration/languages"}:
        code = "iso_3166_1" if path.endswith("countries") else "iso_639_1"
        return isinstance(payload, list) and all(
            isinstance(row, dict) and code in row and "english_name" in row for row in payload
        )
    if not isinstance(payload, dict) or payload.get("success") is False:
        return False
    if path == "/genre/movie/list":
        genres = payload.get("genres")
        return isinstance(genres, list) and all(
            isinstance(row, dict) and "id" in row and "name" in row for row in genres
        )
    if path == "/certification/movie/list":
        return isinstance(payload.get("certifications"), dict)
    paginated = path in {"/discover/movie", "/search/movie"}
    collection = path.startswith("/collection/")
    if collection or paginated or path.endswith(("/recommendations", "/similar")):
        if collection and not isinstance(payload.get("id"), int):
            return False
        movies = payload.get("parts" if collection else "results")
        pages = payload.get("total_pages")
        if paginated and (not isinstance(pages, int) or pages < 0):
            return False
        return isinstance(movies, list) and all(
            isinstance(row, dict) and isinstance(row.get("id"), int) for row in movies
        )
    return isinstance(payload.get("id"), int)


class TMDBCatalog:
    def __init__(
        self,
        *,
        read_access_token: str = "",
        api_key: str = "",
        suggest_titles: Callable[[str], Iterable[str]] | None = None,
        base_url: str = TMDB_API,
        timeout: float = 6,
    ):
        self._token = read_access_token.strip()
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._suggest_titles = suggest_titles
        self._timeout = timeout
        self._cached_request = lru_cache(maxsize=1024)(self._request)

    @classmethod
    def from_env(
        cls, *, suggest_titles: Callable[[str], Iterable[str]] | None = None
    ) -> "TMDBCatalog | None":
        token = os.environ.get("TMDB_READ_ACCESS_TOKEN", "").strip()
        key = os.environ.get("TMDB_API_KEY", "").strip()
        if not token and not key:
            return None
        return cls(read_access_token=token, api_key=key, suggest_titles=suggest_titles)

    def _get(self, path: str, **params):
        return self._cached_request(path, tuple(sorted(params.items())), int(time.monotonic() // 300))

    def _request(self, path: str, parameters: tuple, _cache_window: int):
        headers = {"Accept": "application/json"}
        params = dict(parameters)
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        elif self._api_key:
            params["api_key"] = self._api_key
        suffix = f"?{urlencode(params)}" if params else ""
        request = Request(f"{self._base_url}{path}{suffix}", headers=headers)
        try:
            with urlopen(request, timeout=self._timeout) as response:
                payload = json.load(response)
        except HTTPError as exc:
            exc.close()
            errors = {
                400: ("invalid_filters", "TMDB rejected the request parameters."),
                401: ("auth", "TMDB could not authenticate the catalog credentials."),
                403: ("auth", "TMDB denied access to the catalog."),
                404: ("not_found", "TMDB could not find the requested movie."),
                422: ("invalid_filters", "TMDB rejected the request parameters."),
                429: ("rate_limit", "TMDB is receiving too many requests. Try again shortly."),
            }
            raise CatalogError(*errors.get(exc.code, ("unavailable", "TMDB is temporarily unavailable."))) from None
        except (URLError, OSError):
            raise CatalogError("network", "The connection to TMDB did not complete.") from None
        except ValueError:
            raise CatalogError("unavailable", "TMDB returned an unreadable response.") from None
        if not _valid_response(path, payload):
            raise CatalogError("unavailable", "TMDB returned an unexpected response.")
        return payload

    def genres(self, locale: str = "en-US") -> dict[int, str]:
        return {row["id"]: row["name"] for row in self._get("/genre/movie/list", language=locale)["genres"]}

    def countries(self, locale: str = "en-US") -> dict[str, str]:
        return {
            row["iso_3166_1"]: (
                row.get("native_name") or row["english_name"]
            ) if locale.startswith("ar") else row["english_name"]
            for row in self._get("/configuration/countries", language=locale)
        }

    def languages(self, locale: str = "en-US") -> dict[str, str]:
        return {
            row["iso_639_1"]: (row.get("name") or row["english_name"]) if locale.startswith("ar") else row["english_name"]
            for row in self._get("/configuration/languages")
        }

    def certifications(self, country: str | None) -> tuple[str, ...]:
        if not country:
            return ()
        rows = self._get("/certification/movie/list")["certifications"].get(country.upper(), [])
        return tuple(row["certification"] for row in sorted(rows, key=lambda row: row["order"]))

    def details(self, movie_id: int, locale: str = "en-US") -> Movie:
        payload = self._get(
            f"/movie/{int(movie_id)}",
            language=locale,
            append_to_response="translations,alternative_titles,release_dates,credits,keywords",
        )
        return _movie(payload, locale, {})

    def _validate_filters(self, filters: MovieFilters, page: int) -> tuple[str, str]:
        if page < 1:
            raise CatalogError("invalid_filters", "Page numbers start at 1.")
        if filters.sort_by != "relevance" and filters.sort_by not in {
            f"{field}.{direction}" for field in SORT_FIELDS for direction in ("asc", "desc")
        }:
            raise CatalogError("invalid_filters", "Choose a supported sort order.")
        if filters.min_rating is not None and not 0 <= filters.min_rating <= 10:
            raise CatalogError("invalid_filters", "Rating must be between 0 and 10.")
        if filters.min_popularity is not None and not (math.isfinite(filters.min_popularity) and filters.min_popularity >= 0):
            raise CatalogError("invalid_filters", "Popularity must be a nonnegative number.")
        start, end = release_range(filters)
        if filters.certification and (
            not filters.certification_country
            or filters.certification not in self.certifications(filters.certification_country)
        ):
            raise CatalogError("invalid_filters", "Choose a certification offered for the selected country.")
        return start, end

    def _result_pages(self, path: str, params: dict, page: int, width: int) -> tuple[list[dict], int]:
        first = (page - 1) * width + 1
        total_pages = TMDB_PAGE_LIMIT if first > TMDB_PAGE_LIMIT else 0
        rows = []
        for source_page in range(first, min(first + width, TMDB_PAGE_LIMIT + 1)):
            payload = self._get(path, **params, page=source_page)
            rows.extend(payload["results"])
            total_pages = min(payload["total_pages"], TMDB_PAGE_LIMIT)
            if source_page >= total_pages:
                break
        return rows, math.ceil(total_pages / width)

    def _movie_details(self, movie_ids: Iterable[int], locale: str, *, allow_partial: bool = False) -> dict[int, Movie]:
        ids = tuple(movie_ids)
        if not ids:
            return {}

        def load(movie_id: int):
            try:
                return self.details(movie_id, locale)
            except CatalogError as exc:
                if exc.code != "not_found" and not allow_partial:
                    raise
                return None

        with ThreadPoolExecutor(max_workers=min(len(ids), 8)) as executor:
            return {movie.id: movie for movie in executor.map(load, ids) if movie is not None}

    def browse(
        self, query: str, filters: MovieFilters, page: int = 1, locale: str = "en-US"
    ) -> MoviePage:
        start, end = self._validate_filters(filters, page)
        if query.strip():
            return self._search(query.strip(), filters, page, locale, start, end)
        return self._discover(filters, page, locale, start, end)

    def _discover(self, filters: MovieFilters, page: int, locale: str, start: str, end: str) -> MoviePage:
        params = {
            "include_adult": "false",
            "language": locale,
            "sort_by": "popularity.desc" if filters.sort_by == "relevance" else filters.sort_by,
            "with_genres": ",".join(map(str, filters.genre_ids)),
            "with_origin_country": (filters.country or "").upper(),
            "with_original_language": (filters.original_language or "").lower(),
            "primary_release_date.gte": start,
            "primary_release_date.lte": end,
            "vote_average.gte": filters.min_rating,
        }
        if filters.min_rating is not None:
            params["vote_count.gte"] = 1
        if filters.certification:
            region = filters.certification_country.upper()
            params.update(certification=filters.certification, certification_country=region, region=region)
        params = {key: value for key, value in params.items() if value != "" and value is not None}

        # Spoken language consumes one detail request per candidate. Popularity alone can scan two result pages.
        width = 2 if filters.min_popularity is not None and not filters.spoken_language else 1
        rows, total_pages = self._result_pages("/discover/movie", params, page, width)
        genre_names = self.genres(locale) if rows else {}
        movies = [_movie(row, locale, genre_names) for row in rows]
        movies = [movie for movie in movies if _minimum(movie.popularity, filters.min_popularity)]
        if filters.spoken_language:
            details = self._movie_details((movie.id for movie in movies if not movie.spoken_languages), locale)
            movies = [details.get(movie.id, movie) for movie in movies]
            movies = [movie for movie in movies if filters.spoken_language.lower() in movie.spoken_languages]
        has_next = page < total_pages
        notice = "partial_results" if has_next and (filters.spoken_language or filters.min_popularity is not None) else ""
        return MoviePage(tuple({movie.id: movie for movie in movies}.values()), page, has_next, total_pages, notice)

    def _search(self, query: str, filters: MovieFilters, page: int, locale: str, start: str, end: str) -> MoviePage:
        suggestions = self._suggest_titles(query) if self._suggest_titles else ()
        variants = query_variants(query, suggestions)[:4]
        requires_details = bool(filters.country or filters.spoken_language or filters.certification)
        summary_filters = bool(filters.genre_ids or filters.original_language or start or end or
                               filters.min_rating is not None or filters.min_popularity is not None)
        params = {"include_adult": "false", "language": locale}
        first_pages = {
            variant: self._get("/search/movie", **params, query=variant, page=1)
            for variant in variants
        }

        def has_title_match(rows: Iterable[dict]) -> bool:
            return any(
                title_score(query, (row.get("title") or "", row.get("original_title") or "")) >= 0.94
                for row in rows
            )

        restored = tuple(variant for variant in hamza_query_variants(query) if variant not in first_pages)
        if restored and not any(has_title_match(payload["results"]) for payload in first_pages.values()):
            for variant in restored:
                payload = self._get("/search/movie", **params, query=variant, page=1)
                if payload["results"] or payload["total_pages"] > 1:
                    first_pages[variant] = payload
                if has_title_match(payload["results"]):
                    break

        provider_pages = {
            variant: min(TMDB_PAGE_LIMIT, payload["total_pages"]) for variant, payload in first_pages.items()
        }
        complete = sum(provider_pages.values()) <= SEARCH_COMPLETE_PAGE_BUDGET
        width = 2 if summary_filters and not requires_details else 1
        largest = max(provider_pages.values(), default=0)
        total_pages = math.ceil(largest / width)
        first = 1 if complete else (page - 1) * width + 1
        candidates = {}
        for variant in first_pages:
            last = provider_pages[variant] if complete else min(provider_pages[variant], first + width - 1)
            for source_page in range(first, last + 1):
                payload = first_pages[variant] if source_page == 1 else self._get(
                    "/search/movie", **params, query=variant, page=source_page,
                )
                for rank, row in enumerate(payload["results"]):
                    previous = candidates.get(row["id"])
                    if previous is None or rank < previous[0]:
                        candidates[row["id"]] = (rank, row)

        genre_names = self.genres(locale) if candidates else {}
        source_ranked = sorted(candidates.values(), key=lambda entry: entry[0])
        movies = [_movie(row, locale, genre_names) for _, row in source_ranked]
        eligible = [movie for movie in movies if _summary_matches(movie, filters, start, end)]

        def score(movie: Movie) -> float:
            return max(title_score(query, movie.aliases), *(
                0.95 * title_score(variant, movie.aliases) for variant in variants if variant != query
            ), 0.0)

        ranked = [(movie, score(movie)) for movie in eligible]
        # TMDB can match alternative titles that are absent from the result summaries.
        alias_budget = 20 if complete else 8
        alias_checks = [movie.id for movie, rank in ranked if rank == 0][:alias_budget]
        checks = set(alias_checks)
        if requires_details:
            checks.update(movie.id for movie, rank in ranked if rank > 0)
        details = self._movie_details(checks, locale)
        ranked = [
            (details.get(movie.id, movie), max(rank, score(details[movie.id])) if movie.id in details else rank)
            for movie, rank in ranked
        ]
        matched = [
            (movie, rank) for movie, rank in ranked
            if rank > 0 and (not requires_details or _detail_matches(movie, filters))
        ]
        best = max((rank for _, rank in matched), default=0.0)
        cutoff = best - (0.075 if best >= 0.95 else 0.04)
        results = _sort_search([(movie, rank) for movie, rank in matched if rank >= cutoff], filters.sort_by)
        if complete:
            total_pages = math.ceil(len(results) / SEARCH_PAGE_SIZE)
            offset = (page - 1) * SEARCH_PAGE_SIZE
            results = results[offset:offset + SEARCH_PAGE_SIZE]
        has_next = page < total_pages
        return MoviePage(results, page, has_next, total_pages, "" if complete else "partial_results")

    def recommendations(self, movie_id: int, locale: str = "en-US") -> tuple[Movie, ...]:
        movie_id = int(movie_id)
        seed = self.details(movie_id, locale)
        arabic = seed.prefers_arabic_recommendations
        candidates: dict[int, dict] = {}
        errors: list[CatalogError] = []

        def fetch_rows(path: str, field: str = "results", **params) -> list[dict]:
            try:
                return self._get(path, language=locale, **params)[field]
            except CatalogError as exc:
                errors.append(exc)
                return []

        def collect(rows: Iterable[dict], *, official_parts: bool = False) -> list[int]:
            ids = []
            for row in rows:
                if row["id"] == movie_id or (arabic and not official_parts and row.get("original_language") != "ar"):
                    continue
                candidates.setdefault(row["id"], row)
                ids.append(row["id"])
            return ids

        official_ids = set()
        undated_parts = []
        if seed.collection_id is not None:
            parts = sorted(
                fetch_rows(f"/collection/{seed.collection_id}", "parts"),
                key=lambda part: (not part.get("release_date"), part.get("release_date") or ""),
            )
            official_ids = set(collect(parts, official_parts=True))
            undated_parts = [part["id"] for part in parts if part["id"] in official_ids and not part.get("release_date")]

        if len(candidates) < RECOMMENDATION_LIMIT:
            collect(fetch_rows(f"/movie/{movie_id}/recommendations", page=1))

        character_keywords, plot_keywords = _story_keywords(seed)
        keyword_filters = [(keyword_id,) for keyword_id in character_keywords]
        if plot_keywords:
            keyword_filters.append(plot_keywords)
        focus = []
        language_filter = {"with_original_language": "ar"} if arabic else {}
        for keyword_ids in keyword_filters:
            focused = fetch_rows(
                "/discover/movie", page=1, include_adult="false", sort_by="popularity.desc",
                with_keywords=",".join(map(str, keyword_ids)), **language_filter,
            )
            focus.extend(collect(focused)[:6])

        if len(candidates) < RECOMMENDATION_LIMIT and (seed.genre_ids or arabic):
            params = {"include_adult": "false", "page": 1, "sort_by": "popularity.desc"}
            if seed.genre_ids:
                params["with_genres"] = "|".join(map(str, seed.genre_ids))
            if seed.origin_countries:
                params["with_origin_country"] = "EG" if "EG" in seed.origin_countries else seed.origin_countries[0]
            if arabic or seed.original_language:
                params["with_original_language"] = "ar" if arabic else seed.original_language
            collect(fetch_rows("/discover/movie", **params))
            if arabic and len(candidates) < RECOMMENDATION_LIMIT and "with_origin_country" in params:
                params.pop("with_origin_country")
                collect(fetch_rows("/discover/movie", **params))
        if len(candidates) < RECOMMENDATION_LIMIT:
            collect(fetch_rows(f"/movie/{movie_id}/similar", page=1))

        if not candidates:
            if errors:
                raise errors[0]
            return ()
        try:
            genre_names = self.genres(locale)
        except CatalogError:
            genre_names = {}

        seed_keywords = {keyword_id for keyword_id, _ in seed.keywords}
        seed_authors = set(seed.story_author_ids)
        seed_roles = set(seed.character_names)

        def match(movie: Movie) -> Movie:
            source_overview, related_overview = _matching_overviews(seed, movie)
            keywords = {keyword_id for keyword_id, _ in movie.keywords}
            shares_character = not keywords.isdisjoint(character_keywords)
            shared_roles = len(seed_roles.intersection(movie.character_names))
            shares_author = not seed_authors.isdisjoint(movie.story_author_ids)
            story_signals = sum((shares_character, shares_author, shared_roles >= 2))
            similarity = live_content_similarity(
                source_overview, related_overview, seed.genre_ids, movie.genre_ids,
                seed_keywords=seed_keywords, candidate_keywords=keywords,
                same_story=story_signals >= 2, shared_roles=shared_roles,
                same_collection=movie.id in official_ids,
            )
            return replace(movie, similarity=similarity)

        scored = [match(_movie(row, locale, genre_names)) for row in candidates.values()]
        to_enrich = undated_parts + focus
        if seed_keywords or seed_authors:
            to_enrich += [movie.id for movie in sorted(scored, key=lambda movie: movie.similarity, reverse=True)]
        details = self._movie_details(tuple(dict.fromkeys(to_enrich))[:RECOMMENDATION_DETAIL_LIMIT], locale, allow_partial=True)
        scored = [match(details[movie.id]) if movie.id in details else movie for movie in scored]
        scored.sort(key=lambda movie: movie.similarity, reverse=True)
        return tuple(scored[:RECOMMENDATION_LIMIT])
