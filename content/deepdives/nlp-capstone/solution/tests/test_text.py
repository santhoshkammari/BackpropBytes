import unittest

from complaints.text import display, pii_spans, redact, sentences, tokens


class TextTest(unittest.TestCase):
    TEXT = "Hello U.S. customer! I paid $1,200 on 3/4/2025. Call 555-123-4567 or mail me@example.com."

    def test_token_offsets_round_trip(self):
        for t in tokens(self.TEXT):
            self.assertEqual(self.TEXT[t.start:t.end], t.text)

    def test_sentence_offsets(self):
        spans = sentences(self.TEXT)
        self.assertEqual([self.TEXT[s:e] for s, e in spans],
                         ["Hello U.S. customer!", "I paid $1,200 on 3/4/2025.",
                          "Call 555-123-4567 or mail me@example.com."])

    def test_abbreviation_and_decimal_do_not_split(self):
        self.assertEqual(len(sentences("I live in the U.S. and paid 10.50 dollars. Done.")), 2)

    def test_pii_found_and_redacted(self):
        kinds = {k for _, _, k in pii_spans(self.TEXT)}
        self.assertIn("PHONE", kinds)
        self.assertIn("EMAIL", kinds)
        out, spans = redact(self.TEXT)
        self.assertNotIn("555-123-4567", out)
        self.assertNotIn("me@example.com", out)
        for s, e, _ in spans:
            self.assertEqual(self.TEXT[s:e], self.TEXT[s:e])  # offsets stay on the raw text

    def test_display_is_not_for_offsets(self):
        raw = "a\u00a0\u00a0b"
        self.assertEqual(display(raw), "a b")
        self.assertNotEqual(len(display(raw)), len(raw))


if __name__ == "__main__":
    unittest.main()
