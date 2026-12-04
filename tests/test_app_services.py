import unittest
from unittest.mock import Mock

from app_services import LegacyCatalog, MOVIE_SNAPSHOT, analyze_review, recommend
from catalog import CatalogError, Movie, MovieFilters


class RecommendationFallbackTests(unittest.TestCase):
    def test_arabic_seed_does_not_fall_back_to_english_or_unknown_language(self):
        seed = Movie(1, "The Blue Elephant", original_language="ar")
        arabic = Movie(2, "The Blue Elephant 2", original_language="ar")
        legacy = Mock()
        legacy.rows.index = (seed.id,)
        legacy.recommendations.return_value = (
            Movie(3, "English", original_language="en"), Movie(4, "Unknown language"), arabic,
        )
        live = Mock()
        live.recommendations.side_effect = CatalogError("network", "Could not connect")
        self.assertEqual(recommend(seed, live, legacy), ((arabic,), "legacy"))


class LegacyCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = LegacyCatalog(MOVIE_SNAPSHOT)

    def test_four_arabic_queries_in_real_snapshot(self):
        self.assertEqual(self.catalog.count, 92953)
        for query, movie_id in (("هاري بوتر", 671), ("ميشن امبسبل", 954), ("تيتانيك", 597), ("أفاتار", 19995)):
            with self.subTest(query=query):
                result = self.catalog.browse(query, MovieFilters(), locale="ar-EG")
                self.assertEqual(result.movies[0].id, movie_id)

    def test_combined_filters_and_order_across_pages(self):
        filters = MovieFilters(genre_ids=(28, 878), year_from=2010, year_to=2022,
                               date_from="2011-04-01", min_popularity=2, sort_by="title.asc")
        page = self.catalog.browse("", filters)
        next_page = self.catalog.browse("", filters, page=2)
        self.assertTrue(page.has_next)
        self.assertEqual(len(page.movies), 20)
        self.assertFalse(set(movie.id for movie in page.movies) & set(movie.id for movie in next_page.movies))
        for movie in page.movies + next_page.movies:
            self.assertTrue({28, 878}.issubset(movie.genre_ids))
            self.assertGreaterEqual(movie.release_date, "2011-04-01")
            self.assertLessEqual(movie.release_date, "2022-12-31")
            self.assertGreaterEqual(movie.popularity, 2)
        titles = [movie.title_en.casefold() for movie in page.movies + next_page.movies]
        self.assertEqual(titles, sorted(titles))
        restricted = self.catalog.browse("Avatar", MovieFilters(year_from=2009, year_to=2009))
        self.assertEqual(restricted.movies[0].id, 19995)
        with self.assertRaises(CatalogError):
            self.catalog.browse("", MovieFilters(country="EG"))

    def test_original_recommendation_scores_and_exclusion(self):
        basis = self.catalog.details(19995)
        movies, source = recommend(basis, None, self.catalog)
        self.assertEqual(source, "legacy")
        self.assertEqual(len(movies), 5)
        self.assertNotIn(basis.id, {movie.id for movie in movies})
        self.assertTrue(all(0 <= movie.similarity <= 1 and 0 <= movie.genre_match <= 1.000001 for movie in movies))

    def test_real_english_and_arabic_classifiers(self):
        for text, expected in (("An excellent film with a brilliant story!", "positive"),
                               ("Boring and painfully bad, a complete waste of time.", "negative"),
                               ("فيلم رائع، عام ٢٠٢٤!", "positive"),
                               ("إجمالاً كان عملاً ركيكاً وتمثيله سيئ.", "negative"),
                               ("أداء ممتاز، فيلم Avatar يستاهل", "positive")):
            with self.subTest(text=text):
                sentiment, confidence = analyze_review(text)
                self.assertEqual(sentiment, expected)
                self.assertGreater(confidence, 0.5)
        for text in ("٢٠٢٦!", "zqxjvfvxfw", " "):
            with self.subTest(text=text), self.assertRaises(ValueError):
                analyze_review(text)
