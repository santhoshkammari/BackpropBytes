import unittest

from complaints.extract import Span, extract, key, per_type, score, spans_from_bio, to_bio


class ExtractTest(unittest.TestCase):
    TEXT = "On March 3, 2025 Acme Bank charged my credit card $450 twice. I want a refund."

    def test_money_and_date(self):
        spans = extract(self.TEXT, ("Acme Bank",), ("Credit card",))
        got = {(s.label, s.text) for s in spans}
        self.assertIn(("MONEY", "$450"), got)
        self.assertIn(("DATE", "March 3, 2025"), got)
        self.assertIn(("COMPANY", "Acme Bank"), got)
        self.assertIn(("PRODUCT", "credit card"), got)
        self.assertTrue(any(s.label == "DEMAND" and s.text.startswith("I want") for s in spans))

    def test_spans_do_not_overlap(self):
        spans = extract(self.TEXT, ("Acme Bank",), ("Credit card",))
        for a, b in zip(spans, spans[1:]):
            self.assertLessEqual(a.end, b.start)

    def test_bio_round_trip(self):
        spans = extract(self.TEXT, ("Acme Bank",), ("Credit card",))
        self.assertEqual(spans_from_bio(to_bio(self.TEXT, spans)), key(spans))

    def test_strict_beats_relaxed_on_a_boundary_error(self):
        gold = {(0, 6, "MONEY")}
        pred = {(0, 5, "MONEY")}
        self.assertEqual(score(gold, pred, strict=True)["f1"], 0.0)
        self.assertEqual(score(gold, pred, strict=False)["f1"], 1.0)

    def test_wrong_type_is_never_a_hit(self):
        self.assertEqual(score({(0, 6, "MONEY")}, {(0, 6, "DATE")})["f1"], 0.0)

    def test_per_type(self):
        rows = per_type({(0, 2, "A"), (4, 6, "B")}, {(0, 2, "A")})
        self.assertEqual(rows["A"]["f1"], 1.0)
        self.assertEqual(rows["B"]["recall"], 0.0)

    def test_span_is_hashable(self):
        self.assertEqual(len({Span(0, 1, "X", "a"), Span(0, 1, "X", "a")}), 1)


if __name__ == "__main__":
    unittest.main()
