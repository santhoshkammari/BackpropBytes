import unittest

from complaints.brief import answer, draft_reply, faithfulness, guard, make_brief, rouge_l
from complaints.evaluate import bootstrap_ci, mcnemar_p, paired_diff_ci
from complaints.extract import extract

TEXT = ("On March 3, 2025 Acme Bank charged my credit card $450 twice. "
        "I called and the agent said the second charge would drop off. "
        "I want a refund of the duplicate charge.")


class BriefTest(unittest.TestCase):
    def setUp(self):
        self.spans = extract(TEXT, ("Acme Bank",), ("Credit card",))

    def test_brief_is_short_and_in_order(self):
        brief = make_brief(TEXT, self.spans, max_sentences=2)
        self.assertEqual(len(brief), 2)
        self.assertLess(brief[0][1][0], brief[1][1][0])

    def test_faithfulness(self):
        self.assertGreater(faithfulness(make_brief(TEXT, self.spans, 2), self.spans), 0.9)

    def test_qa_answers_with_evidence(self):
        text, span = answer("How much was charged?", self.spans)
        self.assertEqual((text, span.label), ("$450", "MONEY"))

    def test_qa_abstains_without_evidence(self):
        self.assertIsNone(answer("How much was charged?", []))

    def test_qa_abstains_on_unknown_question(self):
        self.assertIsNone(answer("What is the weather?", self.spans))

    def test_guard_drops_an_invented_number(self):
        draft = "We received your complaint. A $9,999 fee was charged twice. We will reply in writing."
        kept, dropped = guard(draft, TEXT)
        self.assertIn("We received your complaint.", kept)
        self.assertNotIn("9,999", kept)
        self.assertEqual(len(dropped), 1)

    def test_guard_keeps_a_source_number(self):
        kept, dropped = guard("You were charged $450 twice.", TEXT)
        self.assertEqual(dropped, [])
        self.assertIn("$450", kept)

    def test_draft_mentions_only_source_facts(self):
        draft = draft_reply("Acme Bank", "Credit card", self.spans)
        kept, _ = guard(draft, TEXT)
        self.assertTrue(kept.startswith("Thank you"))

    def test_rouge_l_edges(self):
        self.assertEqual(rouge_l("a b c", "a b c"), 1.0)
        self.assertEqual(rouge_l("a b", "x y"), 0.0)
        self.assertAlmostEqual(rouge_l("a b c d", "a b d"), 0.857142, places=5)


class EvaluateTest(unittest.TestCase):
    def test_bootstrap_interval_brackets_the_mean(self):
        lo, hi = bootstrap_ci([0, 1] * 50)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_paired_diff(self):
        a, b = [1] * 90 + [0] * 10, [1] * 70 + [0] * 30
        d, lo, hi = paired_diff_ci(a, b)
        self.assertAlmostEqual(d, 0.2)
        self.assertLess(lo, d)
        self.assertGreater(hi, d)

    def test_mcnemar_symmetric_and_bounded(self):
        self.assertEqual(mcnemar_p(3, 3), 1.0)
        self.assertLess(mcnemar_p(1, 20), 0.001)
        self.assertEqual(mcnemar_p(0, 0), 1.0)


if __name__ == "__main__":
    unittest.main()
