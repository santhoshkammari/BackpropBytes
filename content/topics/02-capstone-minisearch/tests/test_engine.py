"""Engine tests: the public API against the real corpus."""
import unittest
from pathlib import Path

from minisearch import Engine, Hit

DATA = Path(__file__).resolve().parents[1] / "data" / "corpus.jsonl"


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.e = Engine.from_jsonl(DATA)

    def ids(self, query, **kw):
        kw.setdefault("k", 100)
        return [hit.id for hit in self.e.search(query, **kw)]

    def test_best_title_match_ranks_first(self):
        hits = self.e.search("refund policy", 3)
        self.assertIsInstance(hits[0], Hit)
        self.assertEqual(hits[0].id, 6)

    def test_and_needs_both_terms(self):
        self.assertEqual(self.ids("card AND refund"), [6])

    def test_phrase_is_exact_and_ordered(self):
        ids = self.ids('"api key"')
        self.assertIn(28, ids)
        self.assertNotIn(4, ids)

    def test_or_with_not(self):
        self.assertEqual(sorted(self.ids("429 OR \"rate limit\"")), [4, 12])

    def test_not_excludes_docs(self):
        ids = self.ids("NOT billing")
        self.assertNotIn(5, ids)
        self.assertIn(1, ids)

    def test_both_terms_of_an_and_query(self):
        self.assertEqual(self.ids("webhooks AND retries"), [10])

    def test_empty_query_returns_everything(self):
        self.assertEqual(len(self.ids("")), 30)

    def test_date_filter(self):
        ids = self.ids("", date_from="2025-03-01", date_to="2025-03-31")
        self.assertEqual(sorted(ids), [6, 7, 8, 9])

    def test_tag_filter(self):
        ids = self.ids("", tags=("billing",))
        self.assertEqual(sorted(ids), [5, 6, 7, 8, 9, 26, 27])

    def test_query_and_filters_combine(self):
        self.assertEqual(self.ids("refund", tags=("billing",)), [6])
        self.assertEqual(self.ids("refund", date_from="2025-04-01"), [])

    def test_limit_is_respected(self):
        self.assertEqual(len(self.e.search("", 3)), 3)

    def test_cache_hits(self):
        self.assertEqual((self.e.hits, self.e.misses), (0, 0))
        self.e.search("refund")
        self.assertEqual((self.e.hits, self.e.misses), (0, 1))
        self.e.search("refund")
        self.assertEqual((self.e.hits, self.e.misses), (1, 1))

    def test_suggest(self):
        self.assertIn("refund", self.e.suggest("ref"))

    def test_did_you_mean(self):
        self.assertIn("password", self.e.did_you_mean("pawword"))

    def test_stats(self):
        self.e.search("refund")
        stats = self.e.stats()
        for key in ("queries", "cache_hits", "p95_ms", "peak_ms", "sampled_queries"):
            self.assertIn(key, stats)


if __name__ == "__main__":
    unittest.main()
