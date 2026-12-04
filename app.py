"""Streamlit entry point for film discovery, reviews, and recommendations."""

from datetime import date
from functools import partial
from html import escape

import streamlit as st

from app_services import analyze_review, evaluation_summary, load_legacy, load_live, load_sentiment, recommend
from catalog import CatalogError, MovieFilters
from personal_ui import personal_step, render_personal
from title_search import has_arabic
from ui_components import (
    bidi, catalog_loading, heading, install_styles, render_cards, render_credits, render_details, render_hero,
    render_masthead,
)
from ui_text import COPY, translate


DISCOVER_DEFAULTS = {
    "catalog_query": "",
    "catalog_sort": "relevance",
    "filter_genres": [],
    "filter_country": None,
    "filter_year_from": None,
    "filter_year_to": None,
    "filter_min_rating": None,
    "filter_cert_country": "US",
    "filter_certification": None,
    "filter_spoken_language": None,
    "filter_original_language": None,
    "filter_popularity": None,
    "filter_date_from": None,
    "filter_date_to": None,
}
LOCAL_FILTERS = {
    "filter_genres", "filter_year_from", "filter_year_to",
    "filter_popularity", "filter_date_from", "filter_date_to",
}
SORTS = ("popularity.desc", "primary_release_date.desc", "title.asc")
LIVE_ERRORS = {"auth", "rate_limit", "network", "unavailable"}


def allowed_query_value(key, options, default):
    choice = st.query_params.get(key, default)
    return choice if choice in options else default


def save_preferences():
    st.query_params.lang = st.session_state.site_lang
    st.query_params.theme = st.session_state.site_theme


def preferences():
    if "site_lang" not in st.session_state:
        st.session_state.site_lang = allowed_query_value("lang", ("en", "ar"), "en")
    if "site_theme" not in st.session_state:
        st.session_state.site_theme = allowed_query_value("theme", ("dark", "light"), "dark")
    if "browse_settings" not in st.session_state:
        st.session_state.browse_settings = DISCOVER_DEFAULTS.copy()
    return st.session_state.site_lang, st.session_state.site_theme


def retry_live():
    st.session_state.pop("catalog_issue", None)
    st.session_state.catalog_page = 1


def catalog_message(error, t):
    key = f"catalog_{error.code}"
    return t(key if key in COPY else "catalog_unavailable")


def current_movie(movie_id, seed=None, *, review=False):
    st.session_state.movie_id = movie_id
    st.session_state.movie_seed = seed
    st.session_state.movie_origin = st.session_state.get("site_nav", "discover")
    st.session_state.review_open = review
    st.session_state.review_input = ""
    st.session_state.pop("review_result", None)
    st.session_state.pop("fallback_query", None)
    st.session_state.pop("fallback_movie", None)
    st.session_state.pop("fallback_selection", None)
    st.session_state.pop("recommend_open", None)


def change_filter(key):
    settings = st.session_state.browse_settings
    settings[key] = st.session_state[key]
    if key == "filter_cert_country":
        settings["filter_certification"] = None
        st.session_state["filter_certification"] = None
    st.session_state.catalog_page = 1


def restore_widget(key):
    if key not in st.session_state:
        st.session_state[key] = st.session_state.browse_settings[key]
    return {"key": key, "on_change": change_filter, "args": (key,)}


def reset_filters(country=None):
    settings = DISCOVER_DEFAULTS.copy()
    if country:
        settings["catalog_query"] = ""
        settings["filter_country"] = country
    else:
        settings["catalog_query"] = st.session_state.browse_settings["catalog_query"]
    st.session_state.browse_settings = settings
    st.session_state.catalog_page = 1
    for key, value in settings.items():
        st.session_state[key] = value


def choose_option(t, label, key, values, *, optional=True):
    options = ([None] if optional else []) + list(values)
    restore = restore_widget(key)
    if st.session_state[key] not in options:
        st.session_state[key] = options[0]
        st.session_state.browse_settings[key] = options[0]
    return st.selectbox(
        t(label), options, format_func=lambda value: t("any") if value is None else values[value], **restore,
    )


def counted_filters(local):
    settings = st.session_state.browse_settings
    return sum(
        settings[key] != default
        for key, default in DISCOVER_DEFAULTS.items()
        if key.startswith("filter_") and key != "filter_cert_country" and (not local or key in LOCAL_FILTERS)
    )


def request_options(operation, fallback, warnings):
    try:
        return operation() or fallback
    except CatalogError:
        warnings.append(True)
        return fallback


def render_filters(catalog, legacy, local, locale, t):
    n = counted_filters(local)
    warning = []
    with st.expander(t("filters_count", count=n) if n else t("filters"), key="catalog_filters", icon=":material/tune:"):
        fallback_genres = legacy.genres(locale) if legacy is not None else {}
        genres = request_options(lambda: catalog.genres(locale), fallback_genres, warning)
        genre_widget = restore_widget("filter_genres")
        selected = [value for value in st.session_state.filter_genres if value in genres]
        if selected != st.session_state.filter_genres:
            st.session_state.filter_genres = selected
            st.session_state.browse_settings["filter_genres"] = selected
        st.multiselect(t("genres"), genres, format_func=genres.get, placeholder=t("any"), **genre_widget)
        with st.container(key="year-filters"):
            year_start, year_end, popularity = st.columns(3)
            year_start.number_input(t("year_from"), min_value=1870, max_value=2200, value=None,
                                    step=1, **restore_widget("filter_year_from"))
            year_end.number_input(t("year_to"), min_value=1870, max_value=2200, value=None,
                                  step=1, **restore_widget("filter_year_to"))
            popularity.number_input(t("min_popularity"), min_value=0.0, value=None, step=1.0,
                                    help=t("popularity_help"), **restore_widget("filter_popularity"))
        start, end = st.columns(2)
        start.date_input(t("date_from"), value=None, min_value=date(1870, 1, 1), max_value=date(2200, 12, 31),
                         format="YYYY-MM-DD", **restore_widget("filter_date_from"))
        end.date_input(t("date_to"), value=None, min_value=date(1870, 1, 1), max_value=date(2200, 12, 31),
                       format="YYYY-MM-DD", **restore_widget("filter_date_to"))
        if not local:
            english = locale == "en-US"
            countries = request_options(lambda: catalog.countries(locale), {"US": "United States" if english else "الولايات المتحدة",
                                         "EG": "Egypt" if english else "مصر"}, warning)
            countries = dict(sorted(countries.items(), key=lambda item: item[1].casefold()))
            languages = request_options(lambda: catalog.languages(locale), {"en": "English" if english else "الإنجليزية",
                                         "ar": "Arabic" if english else "العربية"}, warning)
            languages = dict(sorted(languages.items(), key=lambda item: item[1].casefold()))
            country_column, rating_column = st.columns(2)
            with country_column:
                choose_option(t, "country", "filter_country", countries)
            rating_column.number_input(t("min_rating"), min_value=0.0, max_value=10.0, value=None,
                                       step=0.5, **restore_widget("filter_min_rating"))
            spoken, original = st.columns(2)
            with spoken:
                choose_option(t, "spoken_language", "filter_spoken_language", languages)
            with original:
                choose_option(t, "original_language", "filter_original_language", languages)
            certificate_country, certificate = st.columns(2)
            with certificate_country:
                country = choose_option(t, "cert_country", "filter_cert_country", countries, optional=False)
            names = request_options(lambda: catalog.certifications(country), (), warning)
            with certificate:
                choose_option(t, "certification", "filter_certification", dict(zip(names, names)))
        else:
            st.caption(t("local_filters"))
        if warning:
            st.caption(t("options_unavailable"))
        st.button(t("clear"), key="clear_filters", on_click=reset_filters)


def build_filters(local):
    settings = st.session_state.browse_settings
    year_from, year_to = settings["filter_year_from"], settings["filter_year_to"]
    date_from, date_to = settings["filter_date_from"], settings["filter_date_to"]
    start = max(date_from or date.min, date(year_from, 1, 1) if year_from else date.min)
    end = min(date_to or date.max, date(year_to, 12, 31) if year_to else date.max)
    if start > end:
        raise ValueError("Invalid release range")
    return MovieFilters(
        genre_ids=tuple(settings["filter_genres"]), country="" if local else settings["filter_country"] or "",
        year_from=year_from, year_to=year_to,
        min_rating=None if local else settings["filter_min_rating"],
        certification="" if local else settings["filter_certification"] or "",
        certification_country=settings["filter_cert_country"],
        spoken_language="" if local else settings["filter_spoken_language"] or "",
        original_language="" if local else settings["filter_original_language"] or "",
        min_popularity=settings["filter_popularity"],
        date_from=date_from.isoformat() if date_from else "", date_to=date_to.isoformat() if date_to else "",
        sort_by=settings["catalog_sort"],
    )


def turn_page(page):
    st.session_state.catalog_page = page


def render_discovery(catalog, live, legacy, locale, t):
    if catalog is None:
        heading(t("discover_heading"), level=1)
        st.error(t("catalog_unavailable"))
        return

    local = catalog is legacy
    issue = st.session_state.get("catalog_issue")
    if issue:
        st.warning(t(issue))
        st.button(t("retry_live"), key="catalog_live_retry", on_click=retry_live)
    settings = st.session_state.browse_settings
    query = settings["catalog_query"].strip()
    page = st.session_state.get("catalog_page", 1)
    default_landing = page == 1 and not query and not counted_filters(local) and settings["catalog_sort"] == "relevance"
    result = None
    feature = None
    if default_landing:
        result = browse(catalog, legacy, local, query, page, locale, t, landing=True)
        if result and result.movies:
            feature = next((movie for movie in result.movies if movie.backdrop_url), result.movies[0])
            render_hero(feature, t, current_movie)

    with st.container(key="discover-section"):
        top, source = st.columns([1.8, 1], vertical_alignment="center")
        with top:
            heading(t("discover_heading"), level=2 if feature else 1, css_class="section-title discover-heading")
        label = t("local_source", count=legacy.count) if local else t("live_source")
        source.html(f'<p class="catalog-source"><span aria-hidden="true"></span>{escape(label)}</p>')

    with st.container(key="discover-controls"):
        search, sorts, egypt = st.columns([2.4, 1.25, 1], vertical_alignment="bottom")
        search.text_input(t("search"), placeholder=t("search_placeholder"), icon=":material/search:",
                          **restore_widget("catalog_query"))
        sort_options = ("relevance",) + SORTS if query else (
            ("relevance",) + SORTS[1:] if settings["catalog_sort"] == "relevance" else SORTS
        )
        if not local:
            sort_options += ("vote_average.desc",)
        with sorts:
            choose_option(t, "sort", "catalog_sort", {
                key: t("popularity.desc" if key == "relevance" and not query else key)
                for key in sort_options
            }, optional=False)
        egypt.button(
            t("egypt"), key="catalog_egypt", width="stretch", disabled=local, icon=":material/local_movies:",
            help=t("egypt_unavailable") if local else None, on_click=reset_filters, args=("EG",),
        )
        render_filters(catalog, legacy, local, locale, t)
    if query:
        heading(t("search_results"), css_class="section-title results-heading")
    if not default_landing:
        result = browse(catalog, legacy, local, query, page, locale, t)
    if result is None:
        return

    if result.notice == "partial_results":
        st.caption(t("partial_next" if result.has_next else "partial"))
    if result.movies:
        render_cards(result.movies, t, "catalog", current_movie)
    else:
        st.info(t("no_films"))
    if result.has_next or page > 1:
        with st.container(key="catalog-pagination"):
            previous, info, following = st.columns([1, 1, 1], vertical_alignment="center")
            previous.button(t("previous"), key="catalog_prev", width="stretch", disabled=page <= 1,
                            on_click=turn_page, args=(page - 1,))
            info.html(f'<p class="page-number">{escape(t("page", number=page))}</p>')
            following.button(t("next"), key="catalog_next", width="stretch", disabled=not result.has_next,
                             on_click=turn_page, args=(page + 1,))


def browse(catalog, legacy, local, query, page, locale, t, *, landing=False):
    try:
        filters = build_filters(local)
    except ValueError:
        st.warning(t("range_error"))
        return None
    try:
        with catalog_loading(t("browse_spinner"), "hero" if landing else "grid"):
            return catalog.browse(query, filters, page=page, locale=locale)
    except CatalogError as error:
        if not local and legacy is not None and error.code in LIVE_ERRORS:
            key = f"catalog_{error.code}"
            st.session_state.catalog_issue = key if key in COPY else "catalog_unavailable"
            st.session_state.catalog_page = 1
            st.rerun()
        st.error(catalog_message(error, t))
        return None


def localized_names(catalog, locale, movie):
    warnings = []
    countries = request_options(lambda: catalog.countries(locale), {}, warnings) if movie.origin_countries else {}
    languages = request_options(lambda: catalog.languages(locale), {}, warnings) if movie.spoken_languages or movie.original_language else {}
    return countries, languages


def render_movie_details(movie, catalog, locale, t):
    missing_translation = locale.startswith("ar") and movie.overview and not movie.overview_ar and not has_arabic(movie.overview)
    translation_notice = f'<p class="translation-note">{escape(t("translation_missing"))}</p>' if missing_translation else ""
    original = (
        f'<p class="original-title">{escape(t("alternate_title"))} {bidi(movie.original_title)}</p>'
        if movie.original_title and movie.original_title != movie.title else ""
    )
    countries, languages = localized_names(catalog, locale, movie)
    certifications = [(countries.get(region, region), value) for region, value in movie.certifications]
    rating = (
        f'{movie.rating:.1f}/10 ({t("vote_count", number=movie.vote_count)})' if movie.rating is not None else ""
    )
    fields = (
        ("release_date", movie.release_date),
        ("runtime", t("minutes", number=movie.runtime) if movie.runtime else ""),
        ("rating", rating),
        ("director", movie.director),
        ("country", ", ".join(countries.get(code, code) for code in movie.origin_countries)),
        ("original_language", languages.get(movie.original_language, movie.original_language)),
        ("spoken_language", ", ".join(languages.get(code, code) for code in movie.spoken_languages)),
        ("popularity", f"{movie.popularity:.1f}" if movie.popularity is not None else ""),
    )
    facts = "".join(
        f'<div><dt>{escape(t(key))}</dt><dd>{bidi(value or t("metadata_missing"))}</dd></div>'
        for key, value in fields
    )
    render_details(movie, t, facts, original, translation_notice, certifications)


def get_movie(catalog, legacy, movie_id, locale, t):
    try:
        with catalog_loading(t("details_spinner"), "detail"):
            movie = catalog.details(movie_id, locale=locale)
        if movie is None:
            st.info(t("catalog_not_found"))
        return movie
    except CatalogError as error:
        if catalog is not legacy and legacy is not None:
            try:
                movie = legacy.details(movie_id, locale=locale)
                if movie:
                    st.warning(catalog_message(error, t))
                    st.caption(t("details_fallback"))
                    return movie
            except CatalogError:
                pass
        movie = st.session_state.get("movie_seed")
        st.warning(catalog_message(error, t))
        if movie:
            st.caption(t("details_fallback"))
        return movie


def render_recommendations(movie, live, legacy, locale, t):
    heading(t("similar"))
    try:
        with catalog_loading(t("recommend_spinner")):
            movies, source = recommend(movie, live, legacy, locale)
    except CatalogError as error:
        st.warning(catalog_message(error, t))
        return
    if not movies:
        st.info(t("recs_empty"))
        return
    if source in {"tmdb", "legacy"}:
        st.caption(t(f"recs_{source}"))
    render_cards(movies[:5], t, "recommendation", current_movie)


def clear_fallback():
    st.session_state.pop("fallback_selection", None)


def clear_review_result():
    st.session_state.pop("review_result", None)
    clear_fallback()


def set_review_example(text):
    st.session_state.review_input = text
    clear_review_result()


def choose_fallback_movie(movie, catalog, live, legacy, locale, t):
    query = st.text_input(t("other_search"), key="fallback_query", placeholder=t("search_placeholder"), on_change=clear_fallback)
    try:
        page = catalog.browse(query, MovieFilters(), page=1, locale=locale)
    except CatalogError as error:
        st.warning(catalog_message(error, t))
        if legacy is None or catalog is legacy:
            return
        try:
            page = legacy.browse(query, MovieFilters(), page=1, locale=locale)
        except CatalogError as fallback_error:
            st.warning(catalog_message(fallback_error, t))
            return
    options = {candidate.id: candidate for candidate in page.movies if candidate.id != movie.id}
    if not options:
        st.info(t("other_empty"))
        return
    selected = st.selectbox(
        t("other_film"), options, key="fallback_movie", on_change=clear_fallback,
        format_func=lambda movie_id: f'{options[movie_id].title} ({options[movie_id].release_date[:4]})'
        if options[movie_id].release_date else options[movie_id].title,
    )
    if st.button(t("recommend"), key="fallback_recommend", type="primary"):
        st.session_state.fallback_selection = selected
    if st.session_state.get("fallback_selection") == selected:
        render_recommendations(options[selected], live, legacy, locale, t)


def render_review(movie, catalog, live, legacy, locale, t):
    heading(t("review_heading"))
    analysis_available = any(load_sentiment(language) is not None for language in ("en", "ar"))
    st.caption(t("review_help" if analysis_available else "review_help_model_missing"))
    if analysis_available:
        with st.expander(t("review_examples")):
            positive, negative = st.columns(2)
            positive.button(t("positive_example"), key="review_example_positive", on_click=set_review_example,
                            args=(t("positive_example_text"),))
            negative.button(t("negative_example"), key="review_example_negative", on_click=set_review_example,
                            args=(t("negative_example_text"),))
    review = st.text_area(
        t("review_field"), key="review_input", max_chars=4000, placeholder=t("review_placeholder"),
        on_change=clear_review_result,
    )
    if st.button(t("analyze"), key="analyze_review", type="primary", disabled=not analysis_available):
        clear_review_result()
        if not review.strip():
            st.warning(t("review_empty"))
        else:
            try:
                st.session_state.review_result = analyze_review(review)
            except LookupError:
                st.warning(t("review_language_missing"))
            except ValueError:
                st.warning(t("review_unsupported"))
    result = st.session_state.get("review_result")
    if result is None:
        return
    sentiment, confidence = result
    details = f'<p>{escape(t("confidence", number=confidence))}</p>' if confidence is not None else ""
    if sentiment == "negative":
        details += f'<p>{escape(t("choose_other"))}</p>'
    st.html(
        f'<div class="review-verdict verdict-{sentiment}">'
        f'<h3>{escape(t(f"verdict_{sentiment}"))}</h3>{details}</div>'
    )
    if sentiment == "positive":
        render_recommendations(movie, live, legacy, locale, t)
    else:
        choose_fallback_movie(movie, catalog, live, legacy, locale, t)


def render_detail(catalog, live, legacy, movie_id, locale, t, *, back_label="back"):
    st.button(t(back_label), key="details_back", type="tertiary", on_click=current_movie, args=(None,))
    if catalog is None:
        st.error(t("catalog_unavailable"))
        return
    movie = get_movie(catalog, legacy, movie_id, locale, t)
    if movie is None:
        return
    render_movie_details(movie, catalog, locale, t)
    review_open = st.session_state.get("review_open", False)
    recommend_open = st.session_state.get("recommend_open", False)
    with st.container(key="film-detail-actions"):
        similar, review = st.columns([1, 1.5])
        similar.button(
            t("similar"), key="details_similar", type="primary" if not review_open else "secondary",
            on_click=st.session_state.update, kwargs={"recommend_open": True, "review_open": False},
        )
        review.button(
            t("review_cta"), key="details_review", type="primary" if review_open else "secondary",
            on_click=st.session_state.update, kwargs={"review_open": True, "recommend_open": False},
        )
    if review_open:
        with st.container(key="film-review"):
            render_review(movie, catalog, live, legacy, locale, t)
    elif recommend_open:
        render_recommendations(movie, live, legacy, locale, t)


def render_evaluation(t):
    summary = evaluation_summary()
    with st.container(key="film-evaluation"):
        st.html(
            f'<header class="evaluation-intro"><h1>{escape(t("eval_heading"))}</h1></header>'
        )
        for title, description, key in (
            ("eval_arabic", "eval_description_arabic", "arabic_sentiment_metrics"),
            ("eval_english", "eval_description", "sentiment_metrics"),
        ):
            heading(t(title))
            metrics = summary.get(key)
            if not metrics:
                st.info(t("eval_missing"))
                continue
            st.caption(t(description, train=metrics["train_samples"], test=metrics["test_samples"],
                         folds=metrics.get("folds")))
            accuracy, f1 = st.columns(2)
            with accuracy:
                render_metric(t("accuracy"), metrics["accuracy"])
            with f1:
                render_metric(t("f1"), metrics["f1_score"])


def render_metric(label, value):
    st.metric(label, f"{value:.2%}")
    st.html(f'<meter class="evaluation-meter" aria-hidden="true" min="0" max="1" value="{value}"></meter>')


def main():
    language, theme = preferences()
    t = partial(translate, language=language)
    locale = "ar-EG" if language == "ar" else "en-US"
    st.set_page_config(page_title=t("brand"), layout="wide")
    navigation = st.session_state.get("site_nav", "discover")
    movie_origin = st.session_state.get("movie_origin", "discover")
    movie_id = st.session_state.get("movie_id") if movie_origin == navigation else None
    screen = navigation
    if navigation == "discover":
        screen = f"film-{movie_id}" if movie_id else f'discover-{st.session_state.get("catalog_page", 1)}'
    elif navigation == "for_you":
        screen = f"personal-detail-{movie_id}" if movie_id else f"personal-{personal_step()}"
    install_styles(language, theme, screen)
    render_masthead(t, save_preferences, home_language=language, home_theme=theme)
    if navigation == "evaluation":
        render_evaluation(t)
    else:
        legacy = load_legacy()
        live = None if st.session_state.get("catalog_issue") else load_live(legacy)
        catalog = live or legacy
        if movie_id:
            back_label = "personal_back_results" if navigation == "for_you" else "back"
            render_detail(catalog, live, legacy, movie_id, locale, t, back_label=back_label)
        elif navigation == "for_you":
            render_personal(t, locale, live, legacy, current_movie, catalog_message)
        else:
            render_discovery(catalog, live, legacy, locale, t)
    if not (movie_id and st.session_state.get("review_open")):
        render_credits(t)


if __name__ == "__main__":
    main()
