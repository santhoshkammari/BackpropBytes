"""Ranking tests: IDF, BM25, the top-k heap and the snippet window."""
import unittest

from minisearch.index import Document, Index
from minisearch.rank import best_window, bm25, idf, snippet, top_k


class IdfTest(unittest.TestCase):
    def test_rarer_terms_weigh_more_and_nothing_is_negative(self):
        self.assertGreater(idf(10, 1), idf(10, 5))
        self.assertGreater(idf(10, 10), 0)


class TopKTest(unittest.TestCase):
    def test_keeps_the_k_best_in_order(self):
        self.assertEqual(top_k(range(10), lambda d: d, 3), [(9, 9), (8, 8), (7, 7)])

    def test_ties_break_on_the_smaller_doc_id(self):
        self.assertEqual(top_k([5, 3, 9], lambda d: 0, 2), [(3, 0), (5, 0)])

    def test_k_larger_than_input(self):
        self.assertEqual(len(top_k([1, 2], lambda d: 0, 5)), 2)


class Bm25Test(unittest.TestCase):
    def setUp(self):
        idx = Index()
        for doc in [
            Document(1, "Refund policy", "refund refund refund card", "", []),
            Document(2, "Refund", "a much longer document that mentions refund once and then fills space", "", []),
            Document(3, "Other", "nothing relevant here", "", []),
        ]:
            idx.add(doc)
        idx.finish()
        self.idx = idx

    def test_a_doc_without_the_term_scores_zero(self):
        self.assertEqual(bm25(self.idx, ["refund"], 2), 0)

    def test_more_hits_score_higher(self):
        self.assertGreater(bm25(self.idx, ["refund"], 0), bm25(self.idx, ["refund"], 1))


class WindowTest(unittest.TestCase):
    def test_densest_window(self):
        tokens = "a b c d".split()
        self.assertEqual(best_window(tokens, ["c"], 2), (1, 3))

    def test_empty_tokens(self):
        self.assertEqual(best_window([], ["a"]), (0, 0))


class SnippetTest(unittest.TestCase):
    def test_short_text_has_no_ellipsis(self):
        self.assertEqual(snippet("one two three", ["two"], 5), "one two three")

    def test_window_is_marked_with_ellipsis(self):
        out = snippet("one two three four five six seven", ["six"], 3)
        self.assertIn("six", out)
        self.assertTrue(out.startswith("…"))
        self.assertTrue(out.endswith("…"))


if __name__ == "__main__":
    unittest.main()
