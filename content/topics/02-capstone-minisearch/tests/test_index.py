"""Index tests: tokenization, posting lists, positions, phrases, dates and tags."""
import unittest
from pathlib import Path

from minisearch.index import Document, Index, read_docs
from minisearch.tokenize import tokenize

DATA = Path(__file__).resolve().parents[1] / "data" / "corpus.jsonl"


class TokenizeTest(unittest.TestCase):
    def test_lowercases_and_drops_punctuation(self):
        self.assertEqual(tokenize("Fix the 429 Error!"), ["fix", "the", "429", "error"])

    def test_underscore_is_a_separator(self):
        self.assertEqual(tokenize("ACME_API_KEY"), ["acme", "api", "key"])

    def test_no_stemming(self):
        self.assertNotEqual(tokenize("webhooks"), tokenize("webhook"))


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.idx = Index()
        for doc in [
            Document(10, "Alpha beta", "beta gamma beta", "2025-01-02", ["x"]),
            Document(20, "Gamma", "alpha delta", "2025-02-03", ["x", "y"]),
            Document(30, "Beta", "delta beta", "2025-03-04", ["y"]),
            Document(40, "Delta", "gamma beta", "2025-03-05", ["x"]),
        ]:
            self.idx.add(doc)
        self.idx.finish()

    def test_postings_are_sorted_and_unique(self):
        self.assertEqual(self.idx.postings_of("beta"), [0, 2, 3])
        self.assertEqual(self.idx.postings_of("missing"), [])

    def test_tf_and_df(self):
        self.assertEqual(self.idx.tf("beta", 0), 3)
        self.assertEqual(self.idx.tf("beta", 1), 0)
        self.assertEqual(self.idx.df("beta"), 3)

    def test_positions_are_token_offsets(self):
        self.assertEqual(self.idx.positions["beta"][0], [1, 2, 4])

    def test_phrase_in_order(self):
        self.assertEqual(self.idx.phrase(["beta", "gamma"]), [0])

    def test_phrase_reversed_is_a_different_set(self):
        self.assertEqual(self.idx.phrase(["gamma", "beta"]), [0, 3])

    def test_phrase_uses_positions_not_just_membership(self):
        self.assertEqual(self.idx.phrase(["gamma", "delta"]), [])

    def test_date_range_is_inclusive(self):
        self.assertEqual(self.idx.docs_between("2025-02-01", "2025-03-31"), [1, 2, 3])
        self.assertEqual(self.idx.docs_between(None, "2025-02-03"), [0, 1])

    def test_tag_filter_is_an_and(self):
        self.assertEqual(self.idx.docs_with_tags(["x"]), [0, 1, 3])
        self.assertEqual(self.idx.docs_with_tags(["x", "y"]), [1])
        self.assertEqual(self.idx.docs_with_tags(["nope"]), [])

    def test_average_length(self):
        self.assertEqual(self.idx.n, 4)
        self.assertAlmostEqual(self.idx.avgdl, (5 + 3 + 3 + 3) / 4)

    def test_read_jsonl(self):
        docs = list(read_docs(DATA))
        self.assertEqual(len(docs), 30)
        self.assertEqual(docs[0].title, "Reset your password")


if __name__ == "__main__":
    unittest.main()
