import unittest
from unittest.mock import Mock, call

from app_services import PERSONAL_RESULT_LIMIT, PERSONAL_SEED_LIMIT, recommend_personal
from catalog import CatalogError, Movie


class PersonalRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.first = Movie(1, "First seed")
        self.second = Movie(2, "Second seed")
        self.live = Mock()

    def test_excludes_every_seed_and_keeps_the_strongest_match_for_each_film(self):
        self.live.recommendations.side_effect = [
            (Movie(2, "Second seed", similarity=1.0), Movie(3, "Shared", similarity=0.4)),
            (Movie(1, "First seed", similarity=1.0), Movie(3, "Shared", similarity=0.7),
             Movie(4, "Another match", similarity=0.6)),
        ]

        results = recommend_personal((self.first, self.second, self.first), (), self.live, None, "ar-EG")

        self.assertEqual([result.movie.id for result in results], [3, 4])
        self.assertEqual(results[0].seed, self.second)
        self.assertEqual(results[0].score, 0.7)
        self.assertIsNone(results[0].matched_genre_id)
        self.assertEqual(self.live.recommendations.call_args_list, [call(1, "ar-EG"), call(2, "ar-EG")])

    def test_genre_preferences_rerank_and_explain_actual_genre_overlap(self):
        self.live.recommendations.return_value = (
            Movie(3, "Closest to the seed", genre_ids=(18,), similarity=0.81),
            Movie(4, "A comedy", genre_ids=(35,), similarity=0.70),
            Movie(5, "An action comedy", genre_ids=(28, 35), similarity=0.68),
        )

        without_genres = recommend_personal((self.first,), (), self.live, None)
        with_genres = recommend_personal((self.first,), (35, 28, 35), self.live, None)

        self.assertEqual([result.movie.id for result in without_genres], [3, 4, 5])
        self.assertEqual([result.movie.id for result in with_genres], [5, 4, 3])
        self.assertEqual([result.matched_genre_id for result in with_genres], [35, 35, None])
        self.assertAlmostEqual(with_genres[0].score, 0.744)
        self.assertEqual(with_genres[0].movie.similarity, 0.68)

    def test_uses_selective_local_fallback_and_keeps_other_seeds_after_an_error(self):
        third = Movie(3, "Third seed")
        self.live.recommendations.side_effect = [
            CatalogError("not_found", "Missing"),
            CatalogError("network", "Connection failed"),
            (Movie(5, "Live candidate", similarity=0.7),),
        ]
        legacy = Mock()
        legacy.rows.index = (self.second.id, third.id)
        legacy.recommendations.return_value = (Movie(4, "Local candidate", similarity=0.8),)

        results = recommend_personal((self.first, self.second, third), (), self.live, legacy)

        self.assertEqual([(result.movie.id, result.source) for result in results], [(4, "legacy"), (5, "tmdb")])
        self.assertEqual([result.seed for result in results], [self.second, third])
        legacy.recommendations.assert_called_once_with(self.second.id, "en-US", limit=PERSONAL_RESULT_LIMIT)

    def test_returns_empty_for_a_responsive_seed_with_no_matches(self):
        self.live.recommendations.side_effect = [CatalogError("not_found", "Missing"), ()]

        self.assertEqual(recommend_personal((self.first, self.second), (), self.live, None), ())

    def test_reraises_catalog_error_when_every_seed_fails(self):
        error = CatalogError("rate_limit", "Try again later")
        self.live.recommendations.side_effect = error

        with self.assertRaises(CatalogError) as failure:
            recommend_personal((self.first, self.second), (), self.live, None)
        self.assertIs(failure.exception, error)

    def test_excludes_missing_and_nonpositive_evidence_and_bounds_rounding_overshoot(self):
        scores = (None, float("nan"), float("inf"), -0.5, 0.0, 1.0000000001)
        self.live.recommendations.return_value = tuple(
            Movie(index, f"Film {index}", genre_ids=(35,), similarity=score)
            for index, score in enumerate(scores, start=3)
        )

        results = recommend_personal((self.first,), (35,), self.live, None)

        self.assertEqual([(result.movie.id, result.score) for result in results], [(8, 1.0)])

    def test_personal_results_skip_films_with_future_dates_or_known_production_status(self):
        self.live.recommendations.return_value = (
            Movie(3, "Future sequel", release_date="2999-10-01", similarity=0.98),
            Movie(4, "Undated planned sequel", release_status="Planned", similarity=0.95),
            Movie(5, "Released film", release_date="2001-09-01", similarity=0.79),
            Movie(6, "Undated film", similarity=0.60),
        )

        results = recommend_personal((self.first,), (), self.live, None)

        self.assertEqual([result.movie.id for result in results], [5, 6])

    def test_validates_the_seed_limit_before_requesting_candidates(self):
        too_many = (Movie(index, f"Seed {index}") for index in range(PERSONAL_SEED_LIMIT + 1))
        for seeds in ((), too_many):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                recommend_personal(seeds, (), self.live, None)

        self.live.recommendations.assert_not_called()

    def test_caps_results_after_merging_all_seeds(self):
        seeds = tuple(Movie(index, f"Seed {index}") for index in range(1, PERSONAL_SEED_LIMIT + 1))

        def candidates(seed_id, _locale):
            return tuple(Movie(seed_id * 100 + index, f"Match {seed_id}-{index}", similarity=score)
                         for index, score in enumerate((0.9, 0.8, 0.7)))

        self.live.recommendations.side_effect = candidates

        results = recommend_personal(seeds, (), self.live, None)

        self.assertEqual(len(results), PERSONAL_RESULT_LIMIT)
        self.assertEqual({result.seed for result in results}, set(seeds))
        self.assertEqual([result.score for result in results], [0.9] * 5 + [0.8] * 5)
