import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app_services import evaluation_summary, load_legacy
from catalog import CatalogError


APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def setUp(self):
        self.live = self.enterContext(patch("app_services.load_live", return_value=None))

    def open_app(self):
        return AppTest.from_file(str(APP), default_timeout=40).run()

    def open_avatar(self):
        app = self.open_app()
        app.text_input(key="catalog_query").set_value("أفاتار").run()
        return app.button(key="catalog_open_19995").click().run()

    def test_discover_paginate_combine_and_clear_filters(self):
        app = self.open_app()
        self.assertFalse(app.exception)
        discover_html = [element.proto.body for element in app.get("html")]
        self.assertTrue(any('class="site-credits"' in html for html in discover_html))
        self.assertFalse(any('class="film-similarity"' in html for html in discover_html))
        self.assertTrue(app.button(key="catalog_egypt").proto.disabled)
        first_page = {button.key for button in app.button if button.key.startswith("catalog_open_")}
        app.button(key="catalog_next").click().run()
        self.assertEqual(app.session_state["catalog_page"], 2)
        second_page = {button.key for button in app.button if button.key.startswith("catalog_open_")}
        self.assertTrue(second_page and not first_page.intersection(second_page))
        app.multiselect(key="filter_genres").set_value([28, 878]).run()
        app.number_input(key="filter_year_from").set_value(2023).run()
        app.selectbox(key="catalog_sort").select("title.asc").run()
        self.assertEqual(app.session_state["catalog_page"], 1)
        self.assertEqual(app.session_state["browse_settings"]["filter_genres"], [28, 878])
        self.assertTrue(any(button.key.startswith("catalog_open_") for button in app.button))
        app.button(key="clear_filters").click().run()
        self.assertEqual(app.multiselect(key="filter_genres").value, [])
        app.text_input(key="catalog_query").set_value("zzqzzqzzqzzq").run()
        self.assertTrue(app.info)
        self.assertFalse(app.exception)

    def test_bilingual_details_preserve_review_without_comments(self):
        app = self.open_avatar()
        app.selectbox(key="site_lang").select("ar").run()
        app.selectbox(key="site_theme").select("light").run()
        self.assertEqual(app.session_state["site_lang"], "ar")
        self.assertEqual(app.session_state["site_theme"], "light")
        self.assertEqual(app.query_params["theme"], "light")
        brand = next(element.proto.body for element in app.get("html") if 'class="site-brand"' in element.proto.body)
        self.assertIn('<a class="site-brand" href="?lang=ar&amp;theme=light">', brand)
        details = next(element.proto.body for element in app.get("html") if '<section class="film-details">' in element.proto.body)
        self.assertIn("تقييم TMDB", details)
        self.assertFalse(app.text_area)
        self.assertEqual({button.key for button in app.button}, {"details_back", "details_review", "details_similar"})
        app.button(key="details_similar").click().run()
        self.assertEqual(len([button for button in app.button if button.key.startswith("recommendation_open_")]), 5)
        cards = [element.proto.body for element in app.get("html") if 'class="film-similarity"' in element.proto.body]
        self.assertEqual(len(cards), 5)
        for card, recommendation in zip(cards, load_legacy().recommendations(19995, "ar-EG"), strict=True):
            self.assertIn(f"تشابه المحتوى {recommendation.similarity:.0%}", card)
        app.button(key="details_review").click().run()
        self.assertEqual([field.key for field in app.text_area], ["review_input"])
        self.assertFalse(app.exception)

    def test_english_and_arabic_automatic_recommendation_flows(self):
        app = self.open_avatar()
        app.button(key="details_review").click().run()
        self.assertEqual([radio.key for radio in app.radio], ["site_nav"])
        self.assertNotIn("manual_recommend", {button.key for button in app.button})
        self.assertFalse(any('class="site-credits"' in element.proto.body for element in app.get("html")))
        app.text_area(key="review_input").set_value("A brilliant and absolutely wonderful film.")
        app.button(key="analyze_review").click().run()
        self.assertEqual(app.session_state["review_result"][0], "positive")
        self.assertEqual(len([b for b in app.button if b.key.startswith("recommendation_open_")]), 5)
        app.text_area(key="review_input").set_value("Dull and painfully bad. A complete waste of time.")
        app.button(key="analyze_review").click().run()
        self.assertEqual(app.session_state["review_result"][0], "negative")
        self.assertNotEqual(app.selectbox(key="fallback_movie").value, 19995)
        app.button(key="fallback_recommend").click().run()
        self.assertEqual(len([b for b in app.button if b.key.startswith("recommendation_open_")]), 5)
        app.text_area(key="review_input").set_value("استمتعت بالفيلم جداً!")
        app.button(key="analyze_review").click().run()
        self.assertEqual(app.session_state["review_result"][0], "positive")
        self.assertEqual(len([b for b in app.button if b.key.startswith("recommendation_open_")]), 5)
        app.selectbox(key="site_lang").select("ar").run()
        app.text_area(key="review_input").set_value("الفيلم كان ممل ومطوّل، والقصة ضعيفة والتمثيل وحش.")
        app.button(key="analyze_review").click().run()
        self.assertEqual(app.session_state["review_result"][0], "negative")
        self.assertNotEqual(app.selectbox(key="fallback_movie").value, 19995)
        self.assertFalse(app.exception)

    def test_personal_wizard_offline_recommendations_and_edit(self):
        app = self.open_app()
        app.radio(key="site_nav").set_value("for_you").run()
        for title, movie_id in (("Avatar", 19995), ("Interstellar", 157336)):
            app.text_input(key="personal_query").set_value(title).run()
            app.button(key=f"personal_toggle_{movie_id}").click().run()
        self.assertEqual(tuple(app.session_state["personal_movies"]), (19995, 157336))

        app.button(key="personal_next").click().run()
        app.pills(key="personal_genre_picker").select(878).run()
        app.button(key="personal_show_results").click().run()
        self.assertEqual(app.session_state["personal_step"], "results")
        result_ids = [
            int(button.key.removeprefix("personal-result_open_")) for button in app.button
            if (button.key or "").startswith("personal-result_open_")
        ]
        self.assertTrue(result_ids)
        self.assertTrue({19995, 157336}.isdisjoint(result_ids))
        reasons = [element.proto.body for element in app.get("html") if 'class="personal-reason"' in element.proto.body]
        self.assertEqual(len(reasons), len(result_ids))
        self.assertTrue(all("Similar to " in reason for reason in reasons))
        self.assertTrue(any("Matches Science Fiction" in reason for reason in reasons))

        first_result = result_ids[0]
        app.button(key=f"personal-result_open_{first_result}").click().run()
        self.assertEqual(app.session_state["movie_id"], first_result)
        self.assertTrue(any('class="film-details"' in element.proto.body for element in app.get("html")))
        app.button(key="details_back").click().run()
        self.assertEqual(app.radio(key="site_nav").value, "for_you")
        self.assertEqual(app.session_state["personal_step"], "results")
        self.assertIsNotNone(app.button(key=f"personal-result_open_{first_result}"))

        app.button(key="personal_edit").click().run()
        self.assertEqual(app.pills(key="personal_genre_picker").value, [878])
        app.button(key="personal_back_films").click().run()
        self.assertEqual(app.text_input(key="personal_query").value, "Interstellar")
        self.assertEqual(tuple(app.session_state["personal_movies"]), (19995, 157336))
        self.assertFalse(app.exception)

    def test_personal_wizard_arabic_navigation_and_restart(self):
        app = self.open_app()
        app.radio(key="site_nav").set_value("for_you").run()
        self.assertTrue(app.button(key="personal_next").proto.disabled)
        app.text_input(key="personal_query").set_value("Avatar").run()
        app.button(key="personal_toggle_19995").click().run()
        app.button(key="personal_remove_19995").click().run()
        self.assertTrue(app.button(key="personal_next").proto.disabled)
        app.button(key="personal_toggle_19995").click().run()
        app.button(key="personal_next").click().run()
        app.pills(key="personal_genre_picker").select(878).run()

        app.selectbox(key="site_lang").select("ar").run()
        self.assertEqual(app.radio(key="site_nav").value, "for_you")
        app.radio(key="site_nav").set_value("evaluation").run()
        self.assertTrue(app.metric)
        app.radio(key="site_nav").set_value("for_you").run()
        self.assertEqual(app.session_state["personal_step"], "genres")
        self.assertIn("خيال علمي", app.pills(key="personal_genre_picker").options)
        self.assertEqual(app.pills(key="personal_genre_picker").value, [878])
        self.assertEqual(tuple(app.session_state["personal_movies"]), (19995,))

        app.button(key="personal_show_results").click().run()
        self.assertTrue(any("أفلام اخترناها لك" in element.proto.body for element in app.get("html")))
        app.button(key="personal_restart").click().run()
        self.assertEqual(app.session_state["personal_step"], "films")
        self.assertFalse(app.session_state["personal_movies"])
        self.assertFalse(app.session_state.get("personal_genre_ids"))
        self.assertEqual(app.text_input(key="personal_query").value, "")
        self.assertTrue(app.button(key="personal_next").proto.disabled)
        self.assertFalse(app.exception)

    def test_live_error_uses_local_catalog_and_evaluation_survives(self):
        class RateLimitedCatalog:
            def browse(self, *_args, **_kwargs):
                raise CatalogError("rate_limit", "Test rate limit")

        self.live.return_value = RateLimitedCatalog()
        app = self.open_app()
        self.assertTrue(app.warning)
        self.assertEqual(app.session_state["catalog_issue"], "catalog_rate_limit")
        self.assertTrue(any(button.key.startswith("catalog_open_") for button in app.button))
        app.radio(key="site_nav").set_value("evaluation").run()
        arabic = evaluation_summary()["arabic_sentiment_metrics"]
        self.assertEqual([metric.value for metric in app.metric],
                         [f"{arabic['accuracy']:.2%}", f"{arabic['f1_score']:.2%}", "90.87%", "91.03%"])
        self.assertFalse(app.exception)
