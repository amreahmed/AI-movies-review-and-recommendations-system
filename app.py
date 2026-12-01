import html
import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from recommender import get_recommendations, predict_sentiment, search_movie_titles

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Film Recommender",
    layout="wide",
)

CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Source+Sans+3:wght@400;500;600;700&display=swap');
:root {
  --bg-page: #0E1015;
  --bg-surface: #161922;
  --bg-subtle: #1F2430;
  --border: #2A303E;
  --ink: #F1F3F7;
  --muted: #9BA3B4;
  --accent: #C93B58;
  --accent-hover: #DE4D6B;
  --pos-bg: #0D2920;
  --pos-ink: #6EE7B7;
  --pos-border: #1A4D3B;
  --neg-bg: #2C1217;
  --neg-ink: #FCA5A5;
  --neg-border: #5E212B;
}
html, body, .stApp, [class*="css"] {
  font-family: 'Source Sans 3', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
  background-color: var(--bg-page);
}
#MainMenu, footer, header[data-testid="stHeader"] {
  display: none !important;
}
.block-container {
  max-width: 1100px;
  padding-top: 2.2rem !important;
  padding-bottom: 4rem;
}
.masthead {
  border-bottom: 2px solid var(--accent);
  padding-bottom: 1rem;
  margin-bottom: 1.5rem;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  flex-wrap: wrap;
}
.masthead > div:first-child {
  flex: 1 1 360px;
  min-width: 0;
}
.stMarkdown h1.masthead-title, h1.masthead-title, .masthead-title span {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 2.85rem !important;
  font-weight: 400 !important;
  line-height: 1.05 !important;
  color: var(--ink) !important;
  margin: 0 !important;
  padding: 0 !important;
  letter-spacing: -0.01em !important;
}
.masthead-sub {
  font-size: 0.98rem;
  color: var(--muted);
  margin: 0.35rem 0 0 0;
}
.masthead-count {
  font-size: 0.9rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex-shrink: 0;
}
[data-testid="stHeaderActionElements"] {
  display: none !important;
}
.stTabs [data-baseweb="tab-list"] {
  gap: 2rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
  font-family: 'Source Sans 3', sans-serif;
  font-weight: 600;
  font-size: 0.98rem;
  color: var(--muted);
  padding: 0.6rem 0.1rem;
  background: transparent;
}
.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--accent) !important;
}
.stMarkdown h2.section-heading, .stMarkdown h3.section-heading, h2.section-heading, h3.section-heading, .section-heading span {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 1.6rem !important;
  font-weight: 400 !important;
  color: var(--ink) !important;
  margin: 0 0 0.75rem 0 !important;
  padding: 0 !important;
}
div.stButton > button[kind="primary"] {
  background-color: var(--accent);
  border: 1px solid var(--accent);
  color: #FFFFFF;
  font-weight: 600;
  border-radius: 6px;
  padding: 0.55rem 1.2rem;
  transition: background-color 150ms ease;
}
div.stButton > button[kind="primary"]:hover {
  background-color: var(--accent-hover);
  border-color: var(--accent-hover);
}
div.stButton > button[kind="secondary"] {
  background-color: var(--bg-surface);
  border: 1px solid var(--border);
  color: var(--ink);
  font-weight: 500;
  border-radius: 6px;
}
div.stButton > button[kind="secondary"]:hover {
  background-color: var(--bg-subtle);
  border-color: var(--accent);
  color: var(--ink);
}
.preview-sheet {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.25rem;
  display: flex;
  gap: 1.2rem;
  align-items: flex-start;
}
.poster-box {
  width: 122px;
  min-width: 122px;
  height: 183px;
  border-radius: 4px;
  overflow: hidden;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  position: relative;
}
.poster-box img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.poster-fallback {
  width: 100%;
  height: 100%;
  display: none;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 0.5rem;
  font-size: 0.78rem;
  color: var(--muted);
  background: var(--bg-subtle);
}
.stMarkdown h3.film-title, .preview-sheet .film-title, h3.film-title, .film-title span {
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 1.8rem !important;
  font-weight: 400 !important;
  line-height: 1.12 !important;
  margin: 0 0 0.35rem 0 !important;
  padding: 0 !important;
  color: var(--ink) !important;
}
.film-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.9rem;
  font-size: 0.88rem;
  color: var(--muted);
  margin-bottom: 0.65rem;
  font-variant-numeric: tabular-nums;
}
.genre-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-bottom: 0.75rem;
}
.genre-tag {
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--ink);
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 0.14rem 0.5rem;
}
.film-overview {
  font-size: 0.94rem;
  line-height: 1.55;
  color: #D2D7E2;
  margin: 0;
}
.verdict-box {
  border-radius: 6px;
  padding: 1rem 1.2rem;
  margin: 1rem 0 1.4rem 0;
  border: 1px solid;
}
.verdict-pos {
  background: var(--pos-bg);
  border-color: var(--pos-border);
  color: var(--pos-ink);
}
.verdict-neg {
  background: var(--neg-bg);
  border-color: var(--neg-border);
  color: var(--neg-ink);
}
.verdict-title {
  font-weight: 700;
  font-size: 1.05rem;
  margin: 0 0 0.2rem 0;
}
.verdict-desc {
  font-size: 0.94rem;
  margin: 0;
}
.rec-list {
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
}
.rec-row {
  display: flex;
  gap: 1.15rem;
  padding: 1.1rem 1.25rem;
  border-bottom: 1px solid var(--border);
  align-items: flex-start;
}
.rec-row:last-child {
  border-bottom: none;
}
.rec-poster {
  width: 78px;
  min-width: 78px;
  height: 117px;
  border-radius: 4px;
  overflow: hidden;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
}
.rec-poster img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.rec-body {
  flex: 1 1 auto;
  min-width: 0;
}
.rec-title-line {
  display: flex;
  align-items: baseline;
  gap: 0.55rem;
  margin-bottom: 0.25rem;
  flex-wrap: wrap;
}
.rec-rank {
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
}
.rec-title {
  font-family: 'Instrument Serif', Georgia, serif;
  font-size: 1.42rem;
  line-height: 1.15;
  color: var(--ink);
}
.rec-scores {
  width: 185px;
  min-width: 185px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.score-main {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--accent);
  line-height: 1.1;
}
.score-label {
  font-size: 0.78rem;
  color: var(--muted);
  margin-bottom: 0.45rem;
}
.score-bar-track {
  width: 100%;
  height: 6px;
  background: var(--bg-subtle);
  border-radius: 3px;
  overflow: hidden;
  margin-bottom: 0.45rem;
}
.score-bar-fill {
  height: 100%;
  background: var(--accent);
  border-radius: 3px;
}
.score-sub {
  font-size: 0.82rem;
  color: var(--muted);
}
@media (max-width: 760px) {
  .preview-sheet, .rec-row {
    flex-direction: column;
  }
  .rec-scores {
    width: 100%;
    text-align: left;
  }
}
</style>"""


@st.cache_resource
def load_artifacts():
    required = [
        MODELS_DIR / "sentiment_vectorizer.pkl",
        MODELS_DIR / "sentiment_model.pkl",
        MODELS_DIR / "movies_clean.pkl",
        MODELS_DIR / "movies_tfidf_matrix.pkl",
        MODELS_DIR / "movies_genre_matrix.pkl",
        MODELS_DIR / "evaluation_summary.json",
    ]
    if not all(path.exists() for path in required):
        return None

    with open(MODELS_DIR / "sentiment_vectorizer.pkl", "rb") as f:
        sent_vectorizer = pickle.load(f)
    with open(MODELS_DIR / "sentiment_model.pkl", "rb") as f:
        sent_model = pickle.load(f)
    with open(MODELS_DIR / "movies_clean.pkl", "rb") as f:
        movies_df = pickle.load(f)
    with open(MODELS_DIR / "movies_tfidf_matrix.pkl", "rb") as f:
        combined_matrix = pickle.load(f)
    with open(MODELS_DIR / "movies_genre_matrix.pkl", "rb") as f:
        genre_matrix = pickle.load(f)
    with open(MODELS_DIR / "evaluation_summary.json", "r", encoding="utf-8") as f:
        eval_summary = json.load(f)

    return sent_vectorizer, sent_model, movies_df, combined_matrix, genre_matrix, eval_summary


def set_sample_review(text: str) -> None:
    st.session_state.review_input = text


def format_poster_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    if not url or url.lower() == "nan":
        return ""
    return url.replace("/t/p/w500/", "/t/p/w342/")


def render_poster_html(poster_url: str, title: str, css_class: str) -> str:
    safe_title = html.escape(title, quote=True)
    clean_url = format_poster_url(poster_url)
    if not clean_url:
        return (
            f'<div class="{css_class}">'
            f'<div class="poster-fallback" style="display:flex;">No poster</div>'
            f'</div>'
        )
    safe_url = html.escape(clean_url, quote=True)
    return (
        f'<div class="{css_class}">'
        f'<img src="{safe_url}" alt="{safe_title}" loading="lazy" '
        f'onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';">'
        f'<div class="poster-fallback">No poster</div>'
        f'</div>'
    )


def render_meta_items(row: pd.Series) -> str:
    items: list[str] = []
    if str(row.get("year", "")).strip():
        items.append(f"<span>Released {html.escape(str(row['year']))}</span>")
    runtime = int(row.get("runtime", 0) or 0)
    if runtime > 0:
        items.append(f"<span>{runtime} min</span>")
    cert = str(row.get("certification", "")).strip()
    if cert and cert.lower() != "nan":
        items.append(f"<span>Rated {html.escape(cert)}</span>")
    director = str(row.get("director", "")).strip()
    if director and director.lower() != "nan":
        items.append(f"<span>Dir. {html.escape(director)}</span>")
    return "".join(items)


def render_genre_tags(genres_display: str) -> str:
    parts = [g.strip() for g in str(genres_display).split(",") if g.strip()]
    return "".join(f'<span class="genre-tag">{html.escape(g)}</span>' for g in parts[:5])


def render_selected_preview(row: pd.Series) -> None:
    poster_html = render_poster_html(row["poster_url"], row["title_display"], "poster-box")
    title = html.escape(str(row["title_display"]))
    meta_html = render_meta_items(row)
    genres_html = render_genre_tags(row["genres_display"])
    overview = html.escape(str(row["overview"]))

    markup = (
        f'<div class="preview-sheet">'
        f'{poster_html}'
        f'<div style="flex:1;min-width:0;">'
        f'<h3 class="film-title">{title}</h3>'
        f'<div class="film-meta">{meta_html}</div>'
        f'<div class="genre-row">{genres_html}</div>'
        f'<p class="film-overview">{overview}</p>'
        f'</div>'
        f'</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_recommendations(recs: pd.DataFrame, basis_title: str) -> None:
    st.markdown(
        f'<h3 class="section-heading">Five films matched to {html.escape(basis_title)}</h3>',
        unsafe_allow_html=True,
    )

    rows_html: list[str] = []
    for rank, (_, row) in enumerate(recs.iterrows(), start=1):
        poster_html = render_poster_html(row["poster_url"], row["title_display"], "rec-poster")
        title = html.escape(str(row["title_display"]))
        meta_html = render_meta_items(row)
        genres_html = render_genre_tags(row["genres_display"])
        overview_text = str(row["overview"])
        if len(overview_text) > 260:
            overview_text = overview_text[:257].rstrip() + "..."
        overview = html.escape(overview_text)

        cosine_val = float(row["similarity"])
        genre_val = float(row["genre_match"])
        bar_width = min(100, max(6, round(cosine_val * 100)))

        rows_html.append(
            f'<div class="rec-row">'
            f'{poster_html}'
            f'<div class="rec-body">'
            f'<div class="rec-title-line">'
            f'<span class="rec-rank">#{rank}</span>'
            f'<span class="rec-title">{title}</span>'
            f'</div>'
            f'<div class="film-meta">{meta_html}</div>'
            f'<div class="genre-row">{genres_html}</div>'
            f'<p class="film-overview">{overview}</p>'
            f'</div>'
            f'<div class="rec-scores">'
            f'<div class="score-main">{cosine_val:.0%}</div>'
            f'<div class="score-label">Content similarity</div>'
            f'<div class="score-bar-track"><div class="score-bar-fill" style="width:{bar_width}%;"></div></div>'
            f'<div class="score-sub">Genre match: {genre_val:.0%}</div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(f'<div class="rec-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)
    st.caption(
        "Matched by story, keywords, director, and genres, excluding the movie you selected."
    )


def movie_picker(
    movies_df: pd.DataFrame,
    search_key: str,
    select_key: str,
    label: str,
    default_title: str,
    exclude_title: str | None = None,
) -> str | None:
    query = st.text_input(
        "Search movie title",
        key=search_key,
        placeholder="Type a title (e.g. Dune: Part Two, Avatar, Oppenheimer, Inside Out 2)...",
    )
    options = search_movie_titles(query, movies_df, limit=120, exclude_title=exclude_title)
    if not options:
        st.info("No films match that title. Clear the search box or try another keyword.")
        return None

    default_idx = options.index(default_title) if default_title in options else 0
    return st.selectbox(label, options=options, index=default_idx, key=select_key)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    artifacts = load_artifacts()
    if artifacts is None:
        st.error("Trained model files were not found in `models/`. Run `python train_models.py` first.")
        st.stop()

    sent_vectorizer, sent_model, movies_df, combined_matrix, genre_matrix, eval_summary = artifacts

    st.markdown(
        f'<div class="masthead">'
        f'<div>'
        f'<h1 class="masthead-title">Film Recommender</h1>'
        f'<p class="masthead-sub">Write a short review of a movie you watched and discover similar picks</p>'
        f'</div>'
        f'<div class="masthead-count">{eval_summary["movie_count"]:,} movies in catalog</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if "review_input" not in st.session_state:
        st.session_state.review_input = ""
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = None

    tab_app, tab_eval = st.tabs(["Discover & Recommend", "Model Evaluation"])

    with tab_app:
        col_input, col_preview = st.columns([1.05, 1.0], gap="large")

        with col_input:
            st.markdown('<h2 class="section-heading">Select a film & write a review</h2>', unsafe_allow_html=True)
            selected_movie = movie_picker(
                movies_df,
                search_key="watched_search",
                select_key="watched_select",
                label="Choose a film you watched",
                default_title="Avatar",
            )

            sample_c1, sample_c2 = st.columns(2)
            with sample_c1:
                st.button(
                    "Positive example",
                    width="stretch",
                    on_click=set_sample_review,
                    args=("I really loved this movie! Incredible world-building, strong story, and great performances.",),
                )
            with sample_c2:
                st.button(
                    "Negative example",
                    width="stretch",
                    on_click=set_sample_review,
                    args=("This movie was not good at all. Slow pacing, dull characters, and a waste of time.",),
                )

            review_text = st.text_area(
                "Short review in English",
                key="review_input",
                height=115,
                placeholder="Write what you thought of the movie in English...",
            )

            analyze_clicked = st.button(
                "Analyze review",
                type="primary",
                width="stretch",
                disabled=(selected_movie is None),
            )

            if analyze_clicked and selected_movie is not None:
                try:
                    sentiment, confidence = predict_sentiment(review_text, sent_vectorizer, sent_model)
                    st.session_state.analysis_result = {
                        "watched_movie": selected_movie,
                        "sentiment": sentiment,
                        "confidence": confidence,
                    }
                except ValueError as err:
                    st.warning(str(err))
                    st.session_state.analysis_result = None

        with col_preview:
            st.markdown('<h2 class="section-heading">Selected film</h2>', unsafe_allow_html=True)
            if selected_movie is not None:
                movie_row = movies_df[movies_df["title_display"] == selected_movie].iloc[0]
                render_selected_preview(movie_row)

        result = st.session_state.analysis_result
        if result is not None:
            st.divider()
            watched = html.escape(result["watched_movie"])
            conf_str = f"{result['confidence']:.1%}"

            if result["sentiment"] == "positive":
                st.markdown(
                    f'<div class="verdict-box verdict-pos">'
                    f'<p class="verdict-title">Positive reaction detected ({conf_str} confidence)</p>'
                    f'<p class="verdict-desc">Because you enjoyed <strong>{watched}</strong>, here are five similar films based on description and genre.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                recs = get_recommendations(
                    result["watched_movie"], movies_df, combined_matrix, genre_matrix, top_n=5
                )
                render_recommendations(recs, result["watched_movie"])
            else:
                st.markdown(
                    f'<div class="verdict-box verdict-neg">'
                    f'<p class="verdict-title">Negative reaction detected ({conf_str} confidence)</p>'
                    f'<p class="verdict-desc">Since you did not enjoy <strong>{watched}</strong>, choose another film you liked below to base your five recommendations on.</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                enjoyed_movie = movie_picker(
                    movies_df,
                    search_key="fallback_search",
                    select_key="fallback_select",
                    label="Choose another film you enjoyed",
                    default_title="The Dark Knight",
                    exclude_title=result["watched_movie"],
                )
                if enjoyed_movie is not None:
                    if st.button("Recommend 5 films", type="primary"):
                        recs = get_recommendations(
                            enjoyed_movie, movies_df, combined_matrix, genre_matrix, top_n=5
                        )
                        render_recommendations(recs, enjoyed_movie)

    with tab_eval:
        metrics = eval_summary["sentiment_metrics"]
        st.markdown('<h2 class="section-heading">Sentiment classifier evaluation</h2>', unsafe_allow_html=True)
        st.caption(
            f"Term Frequency-Inverse Document Frequency (30,000 word & pair features) + Logistic Regression trained on {metrics['train_samples']:,} IMDB reviews "
            f"and tested on {metrics['test_samples']:,} held-out reviews."
        )

        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("F1-Score", f"{metrics['f1_score']:.2%}")


if __name__ == "__main__":
    main()
