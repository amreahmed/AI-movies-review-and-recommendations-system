import unittest

from title_search import TitleIndex, hamza_query_variants, has_arabic, query_variants, title_score


class TitleScoreTests(unittest.TestCase):
    def test_arabic_detection_requires_letters(self):
        self.assertTrue(has_arabic("Avatar / أفاتار"))
        self.assertFalse(has_arabic("2026 / ٢٠٢٦ / ۲۰۲۶ / ـ ؟"))

    def test_normalization_matches_diacritics_punctuation_and_digits(self):
        self.assertEqual(title_score("\u200fأَفـاتَار!", ("افاتار",)), 1.0)
        self.assertEqual(title_score("Ａｍｅｌｉｅ", ("Amélie",)), 1.0)
        self.assertEqual(title_score("𝐀vatar", ("Avatar",)), 1.0)
        self.assertEqual(title_score("Mission Impossible ۲", ("Mission: Impossible II",)), 1.0)
        self.assertEqual(title_score("Mission Impossible ٢", ("Mission: Impossible 20",)), 0.0)
        self.assertEqual(title_score("ميشن إمبسبل ٢", ("Mission: Impossible III",)), 0.0)

    def test_aliases_and_partial_lexical_matches(self):
        self.assertEqual(title_score("Le fabuleux destin", ("Amélie", "Le Fabuleux Destin")), 1.0)
        self.assertGreater(title_score("Harry Pott", ("Harry Potter",)), 0.85)
        self.assertGreater(title_score("Ti", ("Titanic",)), 0.85)
        self.assertGreater(title_score("minator", ("The Terminator",)), 0.78)
        self.assertEqual(title_score("it", ("Titanic",)), 0.0)
        self.assertEqual(title_score("!?!", ("Titanic",)), 0.0)

    def test_provides_english_query_when_local_title_is_known(self):
        variants = query_variants("  هاري  بوتر  ", (
            "Harry Potter and the Philosopher's Stone", "Harry Potter and the Goblet of Fire",
        ))
        self.assertEqual(variants[:2], ("هاري بوتر", "Harry Potter"))
        self.assertEqual(len(set(variant.casefold() for variant in variants)), len(variants))
        self.assertIn("ميشن امبسبل", query_variants("ميشن إمبسبل"))
        self.assertEqual(query_variants("Titanic", ("titanic",)), ("Titanic",))
        self.assertEqual(query_variants("…"), ())

    def test_provider_variants_restore_hamza_without_changing_the_definite_article(self):
        self.assertIn("الفيل الأزرق 2", hamza_query_variants("الفيل الازرق 2"))
        self.assertIn("إرهاب", hamza_query_variants("ارهاب"))
        self.assertIn("آخر أيام المدينة", hamza_query_variants("اخر ايام المدينة"))


class TitleIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = TitleIndex([
            (1, ("Harry Potter and the Philosopher's Stone",)),
            (2, ("Mission: Impossible",)),
            (3, ("Titanic",)),
            (4, ("Avatar",)),
            (5, ("After",)),
            (6, ("The Aviator",)),
            (7, ("Avatar: The Way of Water",)),
            (8, ("Oppenheimer",)),
            (9, ("Mission: Impossible II",)),
            (10, ("Here But Not There",)),
            (11, ("The Thaw",)),
            (12, ("The Lion King", "الأسد الملك")),
            (13, ("Duel",)),
            (14, ("Dune", "DUNE")),
            (15, ("Spider-Man",)),
        ])

    def test_rank_arabic_transliterations(self):
        for query, movie_id in (
            ("هاري بوتر", 1), ("ميشن امبسبل", 2), ("تيتانيك", 3),
            ("أفاتار", 4), ("اوبنهايمر", 8), ("ميشن إمبسبل ٢", 9),
            ("اَلأَسَدُ المَلِك", 12), ("سبايدرمان", 15),
        ):
            with self.subTest(query=query):
                self.assertEqual(self.index.search(query, limit=1)[0][0], movie_id)

    def test_partial_titles_and_typos(self):
        for query, movie_id in (
            ("هاري بوت", 1), ("تيتا", 3), ("أفات", 4), ("Titanci", 3),
            ("Hary Poter", 1), ("Avatr", 4), ("Dnue", 14), ("Duen", 14),
        ):
            with self.subTest(query=query):
                self.assertEqual(self.index.search(query, limit=1)[0][0], movie_id)

    def test_index_matches_arabic_aliases_with_and_without_hamza(self):
        self.assertEqual(self.index.search("الاسد الملك"), [(12, 1.0)])
        self.assertEqual(self.index.search("الاسد الملك"), self.index.search("الأسد الملك"))

    def test_excludes_similar_titles_and_unrelated_queries(self):
        ids = [movie_id for movie_id, _ in self.index.search("أفاتار")]
        self.assertEqual(ids, [4, 7])
        self.assertEqual(self.index.search("زغسجخغ"), [])
        self.assertEqual(self.index.search("Unrelated fixture"), [])
        self.assertEqual(self.index.search(""), [])
        self.assertEqual(self.index.search("Avatar", limit=0), [])

    def test_filter_precedes_rank_and_collapse_aliases_by_movie(self):
        results = self.index.search("أفاتار", allowed_ids={7})
        self.assertEqual([movie_id for movie_id, _ in results], [7])
        self.assertEqual(self.index.search("أفاتار", allowed_ids=set()), [])
        self.assertEqual(self.index.search("Dune"), [(14, 1.0)])

    def test_filter_applies_before_the_approximate_candidate_budget(self):
        rows = [(movie_id, ("Avatar",)) for movie_id in range(500)]
        index = TitleIndex(rows)
        self.assertEqual(index.search("أفاتار", limit=1)[0][0], 0)
        self.assertEqual(index.search("أفاتار", allowed_ids={499})[0][0], 499)


if __name__ == "__main__":
    unittest.main()
