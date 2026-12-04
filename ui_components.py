"""Shared presentation for the film catalogue's Streamlit pages."""

from contextlib import contextmanager
from html import escape
from pathlib import Path
from urllib.parse import urlencode, urlparse

import streamlit as st


STYLES = Path(__file__).with_name("ui_styles.css")
INTERFACE = Path(__file__).with_name("ui_preferences.js")
TMDB_LOGO = (
    "https://www.themoviedb.org/assets/v4/logos/v2/"
    "blue_short-8e7b30f73a4020692ccca9c88bafe5dcb6f8a62a4c6bc55cd9ba82bb2cd95f6c.svg"
)


def bidi(value):
    return f'<bdi dir="auto">{escape(str(value))}</bdi>'


def heading(label, *, level=2, css_class="section-title"):
    st.html(f'<h{level} class="{css_class}">{escape(label)}</h{level}>')


def install_styles(language, theme, screen):
    st.html(
        f'<style>{STYLES.read_text(encoding="utf-8")}</style>'
        f'<div id="film-interface" data-lang="{language}" data-theme="{theme}" '
        f'data-screen="{escape(screen, quote=True)}" hidden></div>'
        f'<script>{INTERFACE.read_text(encoding="utf-8")}</script>',
        unsafe_allow_javascript=True,
    )


def render_masthead(t, save_preferences, *, home_language, home_theme):
    home = escape("?" + urlencode({"lang": home_language, "theme": home_theme}), quote=True)
    with st.container(key="film-masthead"):
        brand, navigation, language, theme = st.columns([1.35, 2.55, .8, .8], vertical_alignment="center")
        brand.html(
            f'<a class="site-brand" href="{home}"><span class="brand-mark" aria-hidden="true"></span>'
            f'<span>{escape(t("brand"))}</span></a>'
        )
        navigation.radio(
            t("navigation"), ("discover", "for_you", "evaluation"), format_func=t, key="site_nav",
            horizontal=True, label_visibility="collapsed", width="stretch",
        )
        language.selectbox(
            t("language"), ("en", "ar"), format_func={"en": "English", "ar": "العربية"}.get,
            key="site_lang", on_change=save_preferences, label_visibility="collapsed",
        )
        theme.selectbox(
            t("appearance"), ("dark", "light"), format_func=t,
            key="site_theme", on_change=save_preferences, label_visibility="collapsed",
        )


def render_credits(t):
    st.html(
        f'<details class="site-credits"><summary>{escape(t("about"))}</summary>'
        '<div class="site-credit"><a href="https://www.themoviedb.org/" target="_blank" rel="noopener noreferrer">'
        f'<img src="{TMDB_LOGO}" alt="TMDB" width="74" loading="lazy"></a>'
        f'<p>{escape(t("attribution"))}</p></div></details>'
    )


def image_url(value):
    raw = str(value or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme == "https" and parsed.netloc == "image.tmdb.org" and parsed.path.startswith("/t/p/"):
        return escape(raw, quote=True)
    return ""


def render_poster(movie, t, *, eager=False):
    image = image_url(movie.poster_url)
    load = 'loading="eager"' if eager else 'loading="lazy"'
    poster = f'<img src="{image}" alt="" {load} decoding="async" width="342" height="513">' if image else ""
    hidden = ' aria-hidden="true"' if image else ""
    return (
        '<div class="poster-frame">'
        f'<span class="poster-placeholder"{hidden}>{escape(t("poster_missing"))}</span>{poster}</div>'
    )


def rating_markup(movie):
    if movie.rating is None:
        return ""
    return f'<span class="film-rating"><span aria-hidden="true">★</span> <bdi>{movie.rating:.1f}</bdi></span>'


def similarity_markup(movie, t, caption="similarity"):
    if movie.similarity is None:
        return ""
    return (
        '<span class="film-similarity">'
        f'<span aria-hidden="true">{escape(t("similarity_short"))}</span>'
        f'<bdi aria-hidden="true" dir="ltr">{movie.similarity:.0%}</bdi>'
        f'<span class="screen-reader">{bidi(t(caption, number=movie.similarity))}</span></span>'
    )


def release_markup(movie, t):
    if movie.release_status == "In Production":
        return f'<span class="release-status">{escape(t("in_production"))}</span>'
    year = movie.release_date[:4]
    return bidi(year) if year and not movie.title.endswith(f" ({year})") else ""


def genres_markup(movie, limit=None):
    genres = movie.genres if limit is None else movie.genres[:limit]
    return "".join(f'<span class="film-genre">{bidi(item)}</span>' for item in genres)


def render_hero(movie, t, open_movie):
    image = image_url(movie.backdrop_url)
    portrait = not image
    image = image or image_url(movie.poster_url)
    image_class = "hero-poster" if portrait else "hero-backdrop"
    backdrop = f'<img class="{image_class}" src="{image}" alt="" fetchpriority="high">' if image else ""
    overview = movie.overview or t("overview_missing")
    if len(overview) > 230:
        overview = overview[:230].rsplit(" ", 1)[0] + "…"
    with st.container(key="film-hero"):
        st.html(
            f'<div class="hero-art">{backdrop}</div><div class="hero-copy">'
            f'<p class="hero-label">{escape(t("featured"))}</p>'
            f'<h1>{bidi(movie.title)}</h1>'
            f'<div class="hero-meta">{release_markup(movie, t)}{rating_markup(movie)}'
            f'{genres_markup(movie, 2)}</div>'
            f'<p class="hero-synopsis" dir="auto">{bidi(overview)}</p></div>'
        )
        st.button(t("open_feature"), key="feature_open", type="primary", on_click=open_movie, args=(movie.id, movie))


def render_cards(movies, t, key, open_movie, *, notes=None, score_caption="similarity"):
    with st.container(key=f"{key}-poster-grid"):
        for movie in movies:
            with st.container(key=f"{key}-card-{movie.id}"):
                genre = bidi(movie.genres[0]) if movie.genres else ""
                genre_match = ""
                if movie.genre_match is not None:
                    genre_match = f'<div class="card-scores">{bidi(t("genre_match", number=movie.genre_match))}</div>'
                note = notes.get(movie.id) if notes else None
                reason = f'<p class="personal-reason">{bidi(note)}</p>' if note else ""
                st.html(
                    f'<article class="film-card"><div class="card-art">{render_poster(movie, t)}'
                    f'{rating_markup(movie)}{similarity_markup(movie, t, score_caption)}'
                    '<span class="card-arrow" aria-hidden="true"></span></div>'
                    f'<div class="card-copy"><h3>{bidi(movie.title)}</h3>'
                    f'<div class="card-meta">{release_markup(movie, t)}{genre}</div>'
                    f'{genre_match}{reason}</div></article>'
                )
                st.button(
                    t("open_named_film", title=movie.title), key=f"{key}_open_{movie.id}", width="stretch",
                    on_click=open_movie, args=(movie.id, movie),
                )


def render_details(movie, t, facts, original, translation_notice, certifications):
    image = image_url(movie.backdrop_url)
    backdrop = f'<img src="{image}" alt="" fetchpriority="high">' if image else ""
    age_ratings = ""
    if certifications:
        entries = "".join(f'<li>{bidi(country)} <strong>{bidi(value)}</strong></li>' for country, value in certifications)
        age_ratings = (
            f'<details class="film-certifications"><summary>{escape(t("certification"))}</summary>'
            f'<ul>{entries}</ul></details>'
        )
    st.html(
        f'<section class="film-details"><div class="details-backdrop">{backdrop}</div>'
        '<div class="detail-intro">'
        f'{render_poster(movie, t, eager=True)}<div class="detail-copy">'
        f'<h1>{bidi(movie.title)}</h1>{original}'
        f'<div class="detail-meta">{release_markup(movie, t)}{rating_markup(movie)}{genres_markup(movie)}</div>'
        f'{translation_notice}<p class="detail-synopsis" dir="auto">'
        f'{bidi(movie.overview or t("overview_missing"))}</p></div></div>'
        f'<dl class="film-facts">{facts}</dl>{age_ratings}</section>'
    )


@contextmanager
def catalog_loading(label, kind="grid"):
    placeholder = st.empty()
    artwork = '<div class="skeleton-feature"></div>' if kind in {"hero", "detail"} else ""
    if kind != "detail":
        artwork += '<div class="skeleton-grid">' + '<div></div>' * 5 + '</div>'
    placeholder.html(
        f'<div class="film-loading" role="status"><span class="screen-reader">{escape(label)}</span>'
        f'<div aria-hidden="true">{artwork}</div></div>'
    )
    try:
        yield
    finally:
        placeholder.empty()
