"""Feature tests: trie, banded edit distance, LRU, Bloom filter, sliding max, reservoir sample."""
import random
import unittest

from minisearch.autocomplete import Trie, by_length, did_you_mean, edit_distance
from minisearch.bloom import Bloom
from minisearch.cache import LRU
from minisearch.metrics import ReservoirSampler, SlidingWindowMax


class EditDistanceTest(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(edit_distance("kitten", "sitting", 4), 3)
        self.assertEqual(edit_distance("abc", "abc"), 0)
        self.assertEqual(edit_distance("ab", "ba"), 2)
        self.assertEqual(edit_distance("", "abc", 3), 3)

    def test_cutoff_returns_maxd_plus_one(self):
        self.assertEqual(edit_distance("kitten", "sitting", 2), 3)

    def test_length_difference_prunes_immediately(self):
        self.assertEqual(edit_distance("a", "abcdef", 2), 3)


class TrieTest(unittest.TestCase):
    def setUp(self):
        self.trie = Trie()
        for word, count in [("car", 5), ("card", 2), ("cat", 3), ("dog", 9)]:
            self.trie.insert(word, count)

    def test_suggestions_are_ranked_by_count(self):
        self.assertEqual(self.trie.suggest("ca"), ["car", "cat", "card"])

    def test_k_limits_the_heap(self):
        self.assertEqual(self.trie.suggest("ca", k=2), ["car", "cat"])

    def test_unknown_prefix(self):
        self.assertEqual(self.trie.suggest("z"), [])

    def test_exact_word_is_a_suggestion(self):
        self.assertEqual(self.trie.suggest("dog"), ["dog"])


class DidYouMeanTest(unittest.TestCase):
    def setUp(self):
        self.vocab = ["card", "cat", "dog", "refund", "refunds", "refundable"]
        self.buckets = by_length(self.vocab)
        counts = {"refunds": 3, "refund": 2}
        self.freq = counts.get

    def test_typo_finds_the_word(self):
        self.assertIn("refund", did_you_mean("refnd", self.buckets, self.freq))

    def test_nothing_close(self):
        self.assertEqual(did_you_mean("zzz", self.buckets, self.freq), [])

    def test_more_frequent_word_wins_a_tie(self):
        self.assertEqual(did_you_mean("refund", self.buckets, self.freq)[0], "refunds")


class LRUTest(unittest.TestCase):
    def test_eviction_order(self):
        c = LRU(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)   # a is now most recent
        c.put("c", 3)                    # b is least recent: evicted
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.keys(), ["c", "a"])

    def test_update_moves_to_front(self):
        c = LRU(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        self.assertEqual(c.keys(), ["a", "b"])
        self.assertEqual(c.get("a"), 10)

    def test_capacity_must_be_positive(self):
        with self.assertRaises(ValueError):
            LRU(0)


class BloomTest(unittest.TestCase):
    def test_no_false_negatives_and_few_false_positives(self):
        words = ["w%d" % i for i in range(1000)]
        b = Bloom(n_items=1000, fp_rate=0.01)
        for w in words:
            b.add(w)
        self.assertTrue(all(w in b for w in words))
        absent = ["z%d" % i for i in range(1000)]
        false_positives = sum(w in b for w in absent)
        self.assertLess(false_positives, 100)  # target is 1%; allow slack

    def test_empty_filter_contains_nothing(self):
        self.assertNotIn("x", Bloom())


class SlidingWindowMaxTest(unittest.TestCase):
    def test_sequence(self):
        w = SlidingWindowMax(3)
        out = [w.push(v) for v in [3, 1, 4, 1, 5, 9, 2, 6]]
        self.assertEqual(out, [3, 3, 4, 4, 5, 9, 9, 9])

    def test_matches_a_brute_force_max(self):
        rng = random.Random(3)
        values = [rng.randrange(100) for _ in range(200)]
        w = SlidingWindowMax(7)
        for i, v in enumerate(values):
            w.push(v)
            self.assertEqual(w.max, max(values[max(0, i - 6):i + 1]))

    def test_window_must_be_positive(self):
        with self.assertRaises(ValueError):
            SlidingWindowMax(0)


class ReservoirSamplerTest(unittest.TestCase):
    def test_sample_size_and_membership(self):
        s = ReservoirSampler(5, rng=random.Random(1))
        for i in range(100):
            s.add(i)
        self.assertEqual(len(s.sample()), 5)
        self.assertTrue(all(0 <= x < 100 for x in s.sample()))

    def test_same_seed_same_sample(self):
        a, b = ReservoirSampler(5, random.Random(9)), ReservoirSampler(5, random.Random(9))
        for i in range(50):
            a.add(i)
            b.add(i)
        self.assertEqual(a.sample(), b.sample())

    def test_short_stream_keeps_everything(self):
        s = ReservoirSampler(10)
        for i in range(3):
            s.add(i)
        self.assertEqual(s.sample(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
