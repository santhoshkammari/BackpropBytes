import unittest

from complaints.data import Record, dedupe, time_split
from complaints.route import MultinomialNB, SoftmaxRegression, Tfidf, macro_f1, most_confused, per_class


def toy():
    docs = ["refund my card", "card charge refund", "wire transfer stuck", "transfer pending wire",
            "collector calls me", "debt collector calls", "hold on savings", "savings hold deposit"]
    y = ["card", "card", "transfer", "transfer", "debt", "debt", "bank", "bank"]
    return docs, y


class RouteTest(unittest.TestCase):
    def test_tfidf_rows_are_unit_norm(self):
        X = Tfidf().fit(["a b", "b c"]).transform(["a b", "c"])
        for row in X:
            n = (row ** 2).sum() ** 0.5
            self.assertAlmostEqual(float(n), 1.0, places=5)

    def test_naive_bayes_separates_toy_set(self):
        docs, y = toy()
        vec = Tfidf().fit(docs)
        model = MultinomialNB().fit(vec.transform(docs), y)
        self.assertGreaterEqual(macro_f1(y, model.predict(vec.transform(docs))), 0.99)

    def test_softmax_learns(self):
        docs, y = toy()
        vec = Tfidf().fit(docs)
        model = SoftmaxRegression(epochs=400).fit(vec.transform(docs), y)
        self.assertGreaterEqual(macro_f1(y, model.predict(vec.transform(docs))), 0.99)

    def test_per_class_and_confusion(self):
        rows = per_class(["a", "a", "b"], ["a", "b", "b"])
        self.assertEqual(rows["a"]["recall"], 0.5)
        self.assertEqual(rows["b"]["precision"], 0.5)
        self.assertEqual(most_confused(["a", "a", "b"], ["a", "b", "b"]), [("a", "b", 1)])

    def test_time_split_is_chronological(self):
        rows = [Record(str(i), f"2024-01-{i:02d}", "p", "i", "c", "n") for i in range(1, 11)]
        train, test = time_split(rows, 0.3)
        self.assertTrue(max(r.date_received for r in train) < min(r.date_received for r in test))
        self.assertEqual(len(test), 3)

    def test_dedupe_drops_near_repeats(self):
        same = "My card was charged twice and I want a refund of the second charge."
        rows = [Record("1", "2024-01-01", "p", "i", "c", same),
                Record("2", "2024-01-02", "p", "i", "c", same + " Please help."),
                Record("3", "2024-01-03", "p", "i", "c", "A completely different complaint about a wire.")]
        self.assertEqual(len(dedupe(rows)), 2)


if __name__ == "__main__":
    unittest.main()
