import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from catalog import CatalogError, MovieFilters, TMDBCatalog


def summary(movie_id, title="The Matrix", **fields):
    return {
        "id": movie_id,
        "title": title,
        "original_title": title,
        "original_language": "en",
        "genre_ids": [28, 878],
        "release_date": "1999-03-30",
        "vote_count": 100,
        "vote_average": 8.2,
        "popularity": 40.0,
        **fields,
    }


def result_page(*results, total_pages=1):
    return {"results": results, "total_pages": total_pages}


class TMDBCatalogHTTPTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.routes = {
            "/genre/movie/list": {"genres": [{"id": 28, "name": "حركة"}, {"id": 878, "name": "خيال علمي"}]},
            "/certification/movie/list": {"certifications": {
                "US": [{"certification": "PG-13", "order": 3}, {"certification": "G", "order": 1}],
                "GB": [{"certification": "15", "order": 4}],
            }},
        }

        case = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                params = {name: values[0] for name, values in parse_qs(url.query).items()}
                case.requests.append((url.path, params, self.headers.get("Authorization")))
                route = case.routes.get(url.path, (404, {"status_message": "Missing fixture"}))
                response = route(params) if callable(route) else route
                status, response = response if isinstance(response, tuple) else (200, response)
                body = json.dumps(response, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.catalog = TMDBCatalog(base_url=self.base_url, read_access_token="fixture-token")

    def test_discover_uses_native_filters_and_the_full_provider_page_range(self):
        self.routes["/discover/movie"] = lambda params: result_page(
            summary(int(params["page"]), "فيلم مصري", original_language="ar"), total_pages=800,
        )
        filters = MovieFilters(
            genre_ids=(28, 878), country="eg", year_from=1995, year_to=2020,
            date_from="1998-04-01", date_to="2025-02-01", min_rating=7.5,
            certification="PG-13", certification_country="us", original_language="AR",
            sort_by="primary_release_date.asc",
        )
        first = self.catalog.browse("", filters, locale="ar-EG")
        self.assertEqual(first.movies[0].title, "فيلم مصري")
        self.assertEqual(first.movies[0].genres, ("حركة", "خيال علمي"))
        self.assertEqual(first.total_pages, 500)
        self.assertTrue(first.has_next)
        self.assertFalse(self.catalog.browse("", filters, page=500).has_next)
        self.assertFalse(self.catalog.browse("", filters, page=501).has_next)
        discover = [(params, auth) for path, params, auth in self.requests if path == "/discover/movie"]
        expected = {
            "include_adult": "false", "language": "ar-EG", "page": "1", "with_origin_country": "EG",
            "with_original_language": "ar", "with_genres": "28,878", "vote_average.gte": "7.5",
            "vote_count.gte": "1", "sort_by": "primary_release_date.asc", "primary_release_date.gte": "1998-04-01",
            "primary_release_date.lte": "2020-12-31", "certification": "PG-13", "certification_country": "US",
            "region": "US",
        }
        self.assertEqual(discover[0], (expected, "Bearer fixture-token"))
        self.assertEqual([params["page"] for params, _ in discover], ["1", "500"])

    def test_certifications_are_region_specific_and_invalid_pairs_fail_before_discover(self):
        self.assertEqual(self.catalog.certifications("us"), ("G", "PG-13"))
        self.assertEqual(self.catalog.certifications("EG"), ())
        with self.assertRaises(CatalogError) as context:
            self.catalog.browse("", MovieFilters(certification="PG-13", certification_country="GB"))
        self.assertEqual(context.exception.code, "invalid_filters")
        self.assertEqual({path for path, _, _ in self.requests}, {"/certification/movie/list"})

    def test_residual_spoken_language_and_popularity_continue_after_an_empty_page(self):
        self.routes["/discover/movie"] = lambda params: {
            "1": result_page(summary(1, popularity=18), summary(2), total_pages=2),
            "2": result_page(summary(3), total_pages=2),
        }[params["page"]]
        self.routes["/movie/2"] = summary(2, spoken_languages=[{"iso_639_1": "en"}])
        self.routes["/movie/3"] = summary(3, spoken_languages=[{"iso_639_1": "ar"}, {"iso_639_1": "en"}])
        filters = MovieFilters(spoken_language="ar", min_popularity=20)
        first = self.catalog.browse("", filters)
        self.assertEqual(first.movies, ())
        self.assertTrue(first.has_next)
        self.assertEqual(first.notice, "partial_results")
        second = self.catalog.browse("", filters, page=2)
        self.assertEqual([movie.id for movie in second.movies], [3])
        self.assertEqual(second.movies[0].spoken_languages, ("ar", "en"))
        self.assertFalse(second.has_next)
        self.assertNotIn("/movie/1", [path for path, _, _ in self.requests])
        for path, params, _ in self.requests:
            if path == "/discover/movie":
                self.assertNotIn("min_popularity", params)
                self.assertNotIn("with_spoken_language", params)

    def test_popularity_batches_consecutive_pages_without_dropping_results(self):
        self.routes["/discover/movie"] = lambda params: result_page(
            summary(int(params["page"]), popularity=10 * int(params["page"])), total_pages=3,
        )
        filters = MovieFilters(min_popularity=15, sort_by="popularity.asc")
        first = self.catalog.browse("", filters)
        second = self.catalog.browse("", filters, page=2)
        self.assertEqual(first.total_pages, 2)
        self.assertEqual([movie.id for movie in first.movies], [2])
        self.assertEqual([movie.id for movie in second.movies], [3])
        self.assertEqual(
            [params["page"] for path, params, _ in self.requests if path == "/discover/movie"], ["1", "2", "3"],
        )

    def test_arabic_query_uses_provider_variants_with_combined_filters_across_pages(self):
        self.catalog = TMDBCatalog(
            base_url=self.base_url, api_key="fixture-key", suggest_titles=lambda _: ("The Matrix",),
        )
        self.routes["/search/movie"] = lambda params: {
            ("The Matrix", "1"): result_page(summary(2), summary(1, genre_ids=[35]), total_pages=5),
            ("The Matrix", "2"): result_page(summary(3), total_pages=5),
        }.get((params["query"], params["page"]), result_page(total_pages=0))
        self.routes["/movie/2"] = summary(2, origin_country=["US"], spoken_languages=[{"iso_639_1": "ar"}])
        self.routes["/movie/3"] = summary(
            3, title="الماتريكس", original_title="The Matrix", origin_country=["EG"],
            spoken_languages=[{"iso_639_1": "ar"}],
            release_dates={"results": [{"iso_3166_1": "US", "release_dates": [{"certification": "PG-13"}]}]},
        )
        filters = MovieFilters(
            genre_ids=(28,), country="EG", spoken_language="ar", original_language="en",
            certification="PG-13", certification_country="US", min_rating=8, min_popularity=20,
            year_from=1998, date_to="2001-01-01", sort_by="vote_average.desc",
        )
        first = self.catalog.browse("ماتريكس", filters, locale="ar-EG")
        self.assertEqual(first.movies, ())
        self.assertTrue(first.has_next)
        self.assertEqual(first.notice, "partial_results")
        second = self.catalog.browse("ماتريكس", filters, page=2, locale="ar-EG")
        self.assertEqual([movie.id for movie in second.movies], [3])
        self.assertTrue(second.has_next)
        last = self.catalog.browse("ماتريكس", filters, page=5, locale="ar-EG")
        self.assertFalse(last.has_next)
        self.assertEqual(last.notice, "partial_results")
        search_requests = [(params, auth) for path, params, auth in self.requests if path == "/search/movie"]
        self.assertEqual(search_requests[0][0]["query"], "ماتريكس")
        for params, authorization in search_requests:
            self.assertEqual(set(params), {"api_key", "include_adult", "language", "page", "query"})
            self.assertEqual(params["api_key"], "fixture-key")
            self.assertIsNone(authorization)
        self.assertNotIn("/movie/1", [path for path, _, _ in self.requests])

    def test_small_search_ranks_the_full_result_set_before_paginating(self):
        self.catalog = TMDBCatalog(base_url=self.base_url, suggest_titles=lambda _: ("The Matrix",))
        self.routes["/search/movie"] = lambda params: {
            "1": result_page(*(summary(i, vote_average=2 + i / 4) for i in range(1, 21)), total_pages=2),
            "2": result_page(summary(33, vote_average=9.7), total_pages=2),
        }[params["page"]]
        filters = MovieFilters(sort_by="vote_average.desc")
        first = self.catalog.browse("Matrix", filters)
        second = self.catalog.browse("Matrix", filters, page=2)
        self.assertEqual(first.total_pages, 2)
        self.assertEqual(first.movies[0].id, 33)
        self.assertEqual(len(first.movies), 20)
        self.assertEqual([movie.id for movie in second.movies], [1])
        self.assertEqual({movie.id for movie in first.movies + second.movies}, {33, *range(1, 21)})
        self.assertEqual(first.notice, "")

    def test_search_checks_alternative_titles_and_deduplicates_provider_variants(self):
        self.catalog = TMDBCatalog(
            base_url=self.base_url, read_access_token="fixture-token", suggest_titles=lambda _: ("The Red Bicycle",),
        )
        self.routes["/search/movie"] = result_page(summary(1, "Deadline"), summary(2, "Moon Orbit"))
        self.routes["/movie/1"] = summary(
            1, "Deadline", alternative_titles={"titles": [{"title": "The Red Bicycle"}]},
        )
        self.routes["/movie/2"] = summary(2, "Moon Orbit")
        page = self.catalog.browse("Red Bicycle", MovieFilters())
        self.assertEqual([movie.id for movie in page.movies], [1])
        self.assertIn("The Red Bicycle", page.movies[0].aliases)

    def test_arabic_search_drops_a_weak_phonetic_match_when_the_title_is_available(self):
        self.catalog = TMDBCatalog(base_url=self.base_url, suggest_titles=lambda _: ("Avatar",))
        self.routes["/search/movie"] = result_page(summary(1, "After"), summary(2, "Avatar"))
        page = self.catalog.browse("أفاتار", MovieFilters(), locale="ar-EG")
        self.assertEqual([movie.title for movie in page.movies], ["Avatar"])

    def test_arabic_search_finds_the_same_titles_without_hamza(self):
        def search(params):
            if params["query"] != "الفيل الأزرق":
                return result_page()
            english = params["language"] == "en-US"
            return result_page(
                summary(289510, "The Blue Elephant" if english else "الفيل الأزرق",
                        original_title="الفيل الأزرق", original_language="ar"),
                summary(599672, "The Blue Elephant 2" if english else "الفيل الأزرق ٢",
                        original_title="الفيل الأزرق ٢", original_language="ar"),
            )

        self.routes["/search/movie"] = search
        for locale in ("ar-EG", "en-US"):
            with self.subTest(locale=locale):
                plain = self.catalog.browse("الفيل الازرق", MovieFilters(), locale=locale)
                standard = self.catalog.browse("الفيل الأزرق", MovieFilters(), locale=locale)
                self.assertEqual([movie.id for movie in plain.movies], [289510, 599672])
                self.assertEqual(plain, standard)

    def test_details_preserve_egyptian_and_english_metadata(self):
        self.routes["/movie/12"] = summary(
            12, "The Night", original_title="الليلة", original_language="ar", runtime=95,
            poster_path="/poster.jpg", backdrop_path="/backdrop.jpg", origin_country=["EG"],
            genres=[{"id": 28, "name": "حركة"}], genre_ids=[28],
            spoken_languages=[{"iso_639_1": "ar", "name": "العربية"}],
            alternative_titles={"titles": [{"title": "Al Layla"}]},
            translations={"translations": [
                {"iso_639_1": "ar", "iso_3166_1": "SA", "data": {"title": "مساء", "overview": ""}},
                {"iso_639_1": "en", "iso_3166_1": "US", "data": {"title": "The Night", "overview": "An evening in Cairo."}},
                {"iso_639_1": "ar", "iso_3166_1": "EG", "data": {"title": "الليلة", "overview": "مساء في القاهرة."}},
            ]},
            release_dates={"results": [
                {"iso_3166_1": "EG", "release_dates": [{"certification": ""}, {"certification": "+12"}]},
            ]},
            credits={"crew": [{"job": "Director", "name": "منى"}]},
        )
        arabic = self.catalog.details(12, locale="ar-EG")
        english = self.catalog.details(12, locale="en-US")
        self.assertEqual((arabic.title, arabic.overview), ("الليلة", "مساء في القاهرة."))
        self.assertEqual((english.title, english.overview), ("The Night", "An evening in Cairo."))
        self.assertEqual(arabic.title_en, "The Night")
        self.assertEqual(english.overview_ar, "مساء في القاهرة.")
        self.assertEqual(arabic.runtime, 95)
        self.assertEqual(arabic.origin_countries, ("EG",))
        self.assertEqual(arabic.certifications, (("EG", "+12"),))
        self.assertEqual(arabic.director, "منى")
        self.assertIn("Al Layla", arabic.aliases)
        self.assertTrue(arabic.poster_url.endswith("/w500/poster.jpg"))
        self.assertEqual(
            self.requests[0][1]["append_to_response"], "translations,alternative_titles,release_dates,credits,keywords",
        )

    def test_discover_language_and_country_options_use_live_metadata(self):
        self.routes["/configuration/countries"] = [
            {"iso_3166_1": "EG", "native_name": "مصر", "english_name": "Egypt"},
        ]
        self.routes["/configuration/languages"] = [
            {"iso_639_1": "ar", "name": "العربية", "english_name": "Arabic"},
        ]
        self.assertEqual(self.catalog.countries("ar-EG"), {"EG": "مصر"})
        self.assertEqual(self.catalog.countries("en-US"), {"EG": "Egypt"})
        self.assertEqual(self.catalog.languages("ar-EG"), {"ar": "العربية"})
        self.assertEqual(self.catalog.languages("en-US"), {"ar": "Arabic"})

    def test_sparse_provider_recommendations_include_egyptian_discover_fallback(self):
        self.routes["/movie/10/recommendations"] = result_page(summary(20, original_language="ar"), summary(30))
        self.routes["/movie/10"] = summary(10, production_countries=[{"iso_3166_1": "EG"}])
        self.routes["/discover/movie"] = lambda params: (
            result_page(summary(10, original_language="ar"), summary(21, original_language="ar"))
            if params.get("with_origin_country") == "EG"
            else result_page(summary(22, original_language="ar"), summary(31))
        )
        self.routes["/movie/10/similar"] = result_page(summary(23, original_language="ar"), summary(32))
        related = self.catalog.recommendations(10, "ar-EG")
        self.assertEqual([movie.id for movie in related], [20, 21, 22, 23])
        discovers = [params for path, params, _ in self.requests if path == "/discover/movie"]
        self.assertEqual([params.get("with_origin_country") for params in discovers], ["EG", None])
        for discover in discovers:
            self.assertEqual(discover["with_original_language"], "ar")
            self.assertEqual(discover["with_genres"], "28|878")

    def test_official_parts_precede_arabic_recommendations_in_both_locales(self):
        first = summary(1, "The Blue Elephant", original_language="ar", release_date="2014-07-28")
        seed = summary(2, "The Blue Elephant 2", original_language="ar", release_date="2019-07-25")
        third = summary(3, "The Blue Elephant: Part III", original_language="ar", release_date="")
        self.routes["/movie/2"] = {
            **seed, "origin_country": ["EG"], "belongs_to_collection": {"id": 12},
        }
        self.routes["/collection/12"] = {"id": 12, "parts": [third, seed, first]}
        self.routes["/movie/3"] = {**third, "status": "In Production"}
        self.routes["/movie/2/recommendations"] = result_page(
            *(summary(movie_id) for movie_id in range(20, 28)), first, summary(30, original_language="ar"),
        )
        self.routes["/discover/movie"] = result_page(
            third, *(summary(movie_id, original_language="ar") for movie_id in range(31, 35)),
        )
        for locale in ("en-US", "ar-EG"):
            with self.subTest(locale=locale):
                related = self.catalog.recommendations(2, locale)
                self.assertEqual([movie.id for movie in related], [1, 3, 30, 31, 32, 33])
                self.assertEqual(related[1].release_status, "In Production")
                self.assertEqual(related[1].release_date, "")

    def test_equal_scores_keep_provider_order_for_non_arabic_seed(self):
        self.routes["/movie/10"] = summary(10, origin_country=["US"])
        self.routes["/movie/10/recommendations"] = result_page(
            summary(10), summary(25, original_language="fr"), *(summary(movie_id) for movie_id in range(20, 28)),
        )
        related = self.catalog.recommendations(10, "ar-EG")
        self.assertEqual([movie.id for movie in related], [25, 20, 21, 22, 23, 24])
        self.assertFalse(any(path == "/discover/movie" for path, _, _ in self.requests))

    def test_provider_recommendations_are_ranked_before_the_result_limit(self):
        self.routes["/movie/10"] = summary(10, "The Rescue", overview="Secret agents rescue a scientist.")
        weaker = tuple(summary(movie_id, f"Bakery competition {movie_id}", overview="Bakers compete.")
                       for movie_id in range(20, 29))
        strongest = summary(40, "The Scientist", overview="The secret agents rescue the scientist!")
        self.routes["/movie/10/recommendations"] = result_page(*weaker, strongest, strongest, summary(10))

        related = self.catalog.recommendations(10)

        self.assertEqual([movie.id for movie in related], [40, 20, 21, 22, 23, 24])
        self.assertEqual([movie.similarity for movie in related], [1.0, 0.45, 0.45, 0.45, 0.45, 0.45])

    def test_recommendation_scores_compare_each_film_to_the_selected_seed(self):
        self.routes["/movie/10"] = summary(10, overview="Secret agents rescue a scientist.")
        self.routes["/movie/11"] = summary(11, genre_ids=[35], overview="Bakery competition.")
        self.routes["/movie/10/recommendations"] = self.routes["/movie/11/recommendations"] = result_page(
            summary(20, genre_ids=[35], overview="Bakery competition."),
            summary(21, overview="The secret agents rescue the scientist!"),
            summary(22, genre_ids=[878]),
        )
        self.routes["/discover/movie"] = result_page()
        self.routes["/movie/10/similar"] = self.routes["/movie/11/similar"] = result_page()

        related = self.catalog.recommendations(10)
        self.assertEqual([movie.id for movie in related], [21, 22, 20])
        self.assertAlmostEqual(related[0].similarity, 1.0)
        self.assertAlmostEqual(related[1].similarity, 0.45 / 2 ** 0.5)
        self.assertAlmostEqual(related[2].similarity, 0.0)
        self.assertEqual([movie.rating for movie in related], [8.2, 8.2, 8.2])
        self.assertEqual([movie.similarity for movie in self.catalog.recommendations(11)], [1.0, 0.0, 0.0])

    def test_named_character_and_original_author_find_an_adaptation_outside_full_provider_results(self):
        scrooge = {"id": 259213, "name": "scrooge"}
        ghost = {"id": 162846, "name": "ghost"}
        christmas = {"id": 207317, "name": "christmas"}
        dickens = {"id": 3557, "name": "Charles Dickens", "job": "Novel", "department": "Writing"}

        def story_details(movie, keywords, characters, authors=()):
            return {
                **movie,
                "keywords": {"keywords": keywords},
                "credits": {"cast": [{"character": character} for character in characters], "crew": authors},
            }

        seed = summary(10, "Ebenezer", genre_ids=[14, 35], overview="An elderly miser confronts his past.")
        self.routes["/movie/10"] = story_details(
            seed, [scrooge, ghost, christmas], ["Ebenezer Scrooge", "Bob Cratchit"], [dickens],
        )
        topic_match = summary(20, "Holiday Haunting", genre_ids=[14, 35], overview="A hotel hosts a wedding.")
        named_keyword_only = summary(21, "Another Scrooge", genre_ids=[14, 35], overview="A mountain expedition.")
        other_results = tuple(summary(movie_id, f"A Mystery {movie_id}", genre_ids=[53])
                              for movie_id in range(22, 26))
        self.routes["/movie/10/recommendations"] = result_page(topic_match, named_keyword_only, *other_results)
        self.routes["/movie/20"] = story_details(topic_match, [ghost, christmas], ["Oliver Twist"], [dickens])
        self.routes["/movie/21"] = story_details(named_keyword_only, [scrooge], ["Ebenezer Scrooge"])

        adaptation = summary(30, "A Christmas Carol", genre_ids=[14, 18], overview="Three spirits visit a businessman.")
        self.routes["/movie/30"] = story_details(adaptation, [scrooge, ghost], ["Scrooge (voice)"], [dickens])
        self.routes["/discover/movie"] = lambda params: (
            result_page(seed, topic_match, adaptation, adaptation) if params.get("with_keywords") else result_page()
        )

        related = self.catalog.recommendations(10)
        scores = {movie.id: movie.similarity for movie in related}

        self.assertEqual(related[0].id, 30)
        self.assertEqual([movie.id for movie in related].count(30), 1)
        self.assertNotIn(10, scores)
        self.assertGreater(scores[30], scores[20])
        self.assertGreater(scores[30], scores[21])
        self.assertTrue(any(path == "/discover/movie" and params.get("with_keywords")
                            for path, params, _ in self.requests))

    def test_recommendation_scores_can_use_a_seed_synopsis_translation(self):
        self.routes["/movie/10"] = summary(10, genre_ids=[], overview="Moon adventure", translations={
            "translations": [{"iso_639_1": "ar", "iso_3166_1": "EG", "data": {"overview": "مغامرة على القمر"}}],
        })
        self.routes["/movie/10/recommendations"] = result_page(
            summary(21, genre_ids=[], original_language="ar", overview="مُغامرة على القمر."),
            summary(22, genre_ids=[], original_language="ar"),
        )
        self.routes["/movie/10/similar"] = result_page()
        related = self.catalog.recommendations(10, "ar-EG")
        self.assertEqual([movie.similarity for movie in related], [0.55, 0.0])

    def test_missing_collection_preserves_other_arabic_recommendations(self):
        self.routes["/movie/10"] = summary(10, original_language="ar", belongs_to_collection={"id": 12})
        self.routes["/collection/12"] = {"id": 12}
        self.routes["/movie/10/recommendations"] = result_page(summary(21, original_language="ar"), summary(20))
        related = self.catalog.recommendations(10)
        self.assertEqual([movie.id for movie in related], [21])

    def test_errors_are_safe_and_rate_limited_requests_can_be_retried(self):
        self.routes["/discover/movie"] = (429, {"status_message": "Secret fixture-token"})
        with self.assertRaises(CatalogError) as context:
            self.catalog.browse("", MovieFilters())
        self.assertEqual(context.exception.code, "rate_limit")
        self.assertNotIn("fixture-token", str(context.exception))
        self.routes["/discover/movie"] = result_page(summary(1))
        filters = MovieFilters(
            country=None, certification=None, certification_country=None, spoken_language=None,
            original_language=None, date_from=None, date_to=None,
        )
        self.assertEqual(self.catalog.browse("", filters).movies[0].id, 1)
        self.routes["/movie/1"] = (401, {})
        with self.assertRaises(CatalogError) as context:
            self.catalog.details(1)
        self.assertEqual(context.exception.code, "auth")

    def test_from_env_without_credentials_disables_live_catalog(self):
        with patch.dict(os.environ, {"TMDB_READ_ACCESS_TOKEN": " ", "TMDB_API_KEY": ""}):
            self.assertIsNone(TMDBCatalog.from_env())

    def test_incomplete_success_payloads_are_safe_and_retriable(self):
        self.routes["/discover/movie"] = {"total_pages": 1}
        with self.assertRaises(CatalogError) as context:
            self.catalog.browse("", MovieFilters())
        self.assertEqual(context.exception.code, "unavailable")
        self.routes["/discover/movie"] = result_page(summary(32))
        self.assertEqual(self.catalog.browse("", MovieFilters()).movies[0].id, 32)
        self.routes["/movie/32"] = {"id": 32, "title": "Minimal", "spoken_languages": None,
                                    "production_countries": None, "translations": None, "credits": None}
        movie = self.catalog.details(32)
        self.assertEqual((movie.title, movie.title_ar, movie.overview), ("Minimal", "", ""))


if __name__ == "__main__":
    unittest.main()
