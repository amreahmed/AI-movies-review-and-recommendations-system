"""The film, genre, and result screens for personal recommendations."""

from dataclasses import replace
from datetime import date
from html import escape

import streamlit as st

from app_services import GENRES, PERSONAL_SEED_LIMIT, recommend_personal
from catalog import CatalogError, MovieFilters
from ui_components import bidi, catalog_loading, release_markup, render_cards, render_poster


STEPS = ("films", "genres", "results")


def personal_step():
    if not st.session_state.get("personal_movies"):
        return "films"
    return st.session_state.get("personal_step", "films")


def _go_to(step):
    st.session_state.personal_step = step


def _restart():
    for key in ("personal_movies", "personal_genre_ids", "personal_search_text",
                "personal_search_page", "personal_result_bundle"):
        st.session_state.pop(key, None)
    _go_to("films")


def _remove_movie(movie_id):
    st.session_state.personal_movies.pop(movie_id, None)
    if not st.session_state.personal_movies:
        _go_to("films")


def _toggle_movie(movie):
    chosen = st.session_state.personal_movies
    if movie.id in chosen:
        _remove_movie(movie.id)
    elif len(chosen) < PERSONAL_SEED_LIMIT:
        chosen[movie.id] = movie


def _save_query():
    st.session_state.personal_search_text = st.session_state.personal_query
    st.session_state.personal_search_page = 1


def _page_by(offset):
    st.session_state.personal_search_page += offset


def _save_genres():
    st.session_state.personal_genre_ids = tuple(st.session_state.personal_genre_picker)


def _title(movie, locale):
    localized = movie.title_ar if locale.startswith("ar") else movie.title_en
    return localized or movie.title


def _genre_names(locale):
    index = int(locale.startswith("ar"))
    return {genre_id: labels[index] for genre_id, labels in GENRES.items()}


def _header(step, t):
    current = STEPS.index(step)
    steps = []
    for index, name in enumerate(STEPS):
        active = ' aria-current="step"' if index == current else ""
        stage = "complete" if index < current else "current" if index == current else "upcoming"
        steps.append(
            f'<li class="{stage}"{active}><span>{index + 1}</span>{escape(t(f"personal_step_{name}"))}</li>'
        )
    summary = t(f"personal_{step}_help") if step != "results" else ""
    description = f'<p>{escape(summary)}</p>' if summary else ""
    st.html(
        f'<header class="personal-intro"><ol class="personal-progress">{"".join(steps)}</ol>'
        f'<h1 id="personal-heading-{step}" class="personal-heading" tabindex="-1">'
        f'{escape(t(f"personal_{step}_heading"))}</h1>{description}</header>'
    )


def _search_page(live, legacy, query, page, locale, t):
    filters = MovieFilters() if query else MovieFilters(date_to=date.today().isoformat(), sort_by="popularity.desc")
    if live:
        try:
            return live.browse(query, filters, page, locale)
        except CatalogError:
            if not legacy:
                raise
            st.caption(t("personal_local_search"))
    return legacy.browse(query, filters, page, locale) if legacy else None


def _selected_films(t, locale, chosen):
    count = t("personal_film_count", count=len(chosen), limit=PERSONAL_SEED_LIMIT)
    st.html(f'<p class="personal-count" role="status">{escape(count)}</p>')
    if chosen:
        with st.container(key="personal-selected", horizontal=True, gap="small"):
            for movie in chosen.values():
                title = _title(movie, locale)
                st.button(f"{title} ×", key=f"personal_remove_{movie.id}", wrap=True,
                          help=t("personal_remove", title=title), on_click=_remove_movie, args=(movie.id,))


def _film_choices(movies, t, chosen):
    full = len(chosen) >= PERSONAL_SEED_LIMIT
    with st.container(key="personal-poster-grid"):
        for movie in movies:
            selected = movie.id in chosen
            state_class = " is-picked" if selected else ""
            indicator = "✓" if selected else "+"
            with st.container(key=f"personal-choice-card-{movie.id}"):
                st.html(
                    f'<article class="personal-film{state_class}"><div class="personal-film-art">{render_poster(movie, t)}'
                    f'<span class="personal-film-marker" aria-hidden="true">{indicator}</span></div>'
                    f'<h2>{bidi(movie.title)}</h2><div class="personal-film-meta">{release_markup(movie, t)}</div></article>'
                )
                label = t("personal_remove" if selected else "personal_add", title=movie.title)
                st.button(label, key=f"personal_toggle_{movie.id}", width="stretch", on_click=_toggle_movie,
                          args=(movie,), disabled=full and not selected)


def _films(t, locale, chosen, live, legacy, catalog_message):
    _selected_films(t, locale, chosen)
    if len(chosen) >= PERSONAL_SEED_LIMIT:
        st.caption(t("personal_film_limit"))
    with st.container(key="personal-search-bar"):
        search, action = st.columns([4, 1], vertical_alignment="bottom")
        if "personal_query" not in st.session_state:
            st.session_state.personal_query = st.session_state.get("personal_search_text", "")
        query = search.text_input(
            t("personal_film_search"), key="personal_query", placeholder=t("search_placeholder"),
            icon=":material/search:", on_change=_save_query,
        ).strip()
        action.button(t("personal_continue"), key="personal_next", type="primary", width="stretch",
                      disabled=not chosen, on_click=_go_to, args=("genres",))

    page_number = st.session_state.setdefault("personal_search_page", 1)
    try:
        page = _search_page(live, legacy, query, page_number, locale, t)
    except CatalogError as error:
        st.warning(catalog_message(error, t))
        return
    if page is None:
        st.info(t("catalog_unavailable"))
        return
    if page.movies:
        _film_choices(page.movies if query else page.movies[:6], t, chosen)
    else:
        st.info(t("personal_no_films"))
    if query and (page.has_next or page_number > 1):
        with st.container(key="personal-search-pages", horizontal=True, gap="small"):
            st.button(t("previous"), key="personal_previous_page", disabled=page_number == 1,
                      on_click=_page_by, args=(-1,))
            st.button(t("next"), key="personal_next_page", disabled=not page.has_next,
                      on_click=_page_by, args=(1,))


def _genres(t, locale, chosen):
    _selected_films(t, locale, chosen)
    genre_names = _genre_names(locale)
    if "personal_genre_picker" not in st.session_state:
        st.session_state.personal_genre_picker = list(st.session_state.get("personal_genre_ids", ()))
    st.pills(
        t("genres"), sorted(genre_names, key=lambda genre_id: genre_names[genre_id].casefold()),
        format_func=genre_names.get, selection_mode="multi", label_visibility="collapsed",
        wrap=True, width="stretch", key="personal_genre_picker", on_change=_save_genres,
    )
    with st.container(key="personal-stage-actions", horizontal=True, gap="small"):
        st.button(t("personal_back"), key="personal_back_films", on_click=_go_to, args=("films",))
        st.button(t("personal_reveal"), key="personal_show_results", type="primary",
                  on_click=_go_to, args=("results",))


def _results(t, locale, chosen, genres, live, legacy, open_movie, catalog_message):
    genre_names = _genre_names(locale)
    titles = ", ".join(_title(movie, locale) for movie in chosen.values())
    summary = f'<p>{bidi(t("personal_summary_films", titles=titles))}</p>'
    if genres:
        names = ", ".join(genre_names[genre_id] for genre_id in genres)
        summary += f'<p>{bidi(t("personal_summary_genres", genres=names))}</p>'
    st.html(f'<div class="personal-summary">{summary}</div>')
    with st.container(key="personal-stage-actions", horizontal=True, gap="small"):
        st.button(t("personal_edit"), key="personal_edit", on_click=_go_to, args=("genres",))
        st.button(t("personal_restart"), key="personal_restart", type="tertiary", on_click=_restart)

    cache_key = (tuple(chosen), genres, locale, bool(live))
    bundle = st.session_state.get("personal_result_bundle")
    if bundle is None or bundle[0] != cache_key:
        try:
            with catalog_loading(t("personal_loading")):
                picks = recommend_personal(chosen.values(), genres, live, legacy, locale)
        except CatalogError as error:
            st.warning(catalog_message(error, t))
            st.button(t("personal_retry"), key="personal_retry")
            return
        st.session_state.personal_result_bundle = (cache_key, picks)
    else:
        picks = bundle[1]

    if not picks:
        st.info(t("personal_empty"))
        return
    movies, notes = [], {}
    for pick in picks:
        movie = replace(pick.movie, similarity=pick.score, genre_match=None)
        movies.append(movie)
        title = _title(pick.seed, locale)
        genre = genre_names.get(pick.matched_genre_id)
        notes[movie.id] = t("personal_reason_genre", title=title, genre=genre) if genre else t("personal_reason", title=title)
    render_cards(movies, t, "personal-result", open_movie, notes=notes, score_caption="personal_score")


def render_personal(t, locale, live, legacy, open_movie, catalog_message):
    chosen = st.session_state.setdefault("personal_movies", {})
    step = personal_step()
    with st.container(key=f"personal-wizard-{step}"):
        _header(step, t)
        if step == "films":
            _films(t, locale, chosen, live, legacy, catalog_message)
        elif step == "genres":
            _genres(t, locale, chosen)
        else:
            genres = st.session_state.get("personal_genre_ids", ())
            _results(t, locale, chosen, genres, live, legacy, open_movie, catalog_message)
