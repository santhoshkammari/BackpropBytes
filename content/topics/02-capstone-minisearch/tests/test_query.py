"""Query tests: the lexer, the shunting-yard parser, and postfix evaluation."""
import unittest

from minisearch.index import Document, Index
from minisearch.ops import complement, difference, intersect, union
from minisearch.query import QueryError, evaluate, lex, parse, search, terms_of


class OpsTest(unittest.TestCase):
    def test_intersect(self):
        self.assertEqual(intersect([1, 3, 5, 9], [3, 4, 5]), [3, 5])
        self.assertEqual(intersect([], [1]), [])

    def test_union(self):
        self.assertEqual(union([1, 5], [2, 5, 7]), [1, 2, 5, 7])

    def test_difference(self):
        self.assertEqual(difference([1, 3, 5, 9], [3, 9]), [1, 5])

    def test_complement(self):
        self.assertEqual(complement([1, 3], 5), [0, 2, 4])


class LexTest(unittest.TestCase):
    def test_operators_phrases_and_parens(self):
        self.assertEqual(lex('"API key" AND (foo OR NOT bar)'),
                         [("phrase", ["api", "key"]), "AND", "(", ("term", "foo"), "OR", "NOT",
                          ("term", "bar"), ")"])

    def test_hyphenated_word_becomes_two_terms(self):
        self.assertEqual(lex("api-key"), [("term", "api"), ("term", "key")])

    def test_keywords_are_case_insensitive(self):
        self.assertEqual(lex("a and b"), [("term", "a"), "AND", ("term", "b")])

    def test_unclosed_quote(self):
        with self.assertRaises(QueryError):
            lex('"oops')


class ParserTest(unittest.TestCase):
    def test_precedence_not_then_and_then_or(self):
        self.assertEqual(parse("a OR b AND NOT c"),
                         [("term", "a"), ("term", "b"), ("term", "c"), "NOT", "AND", "OR"])

    def test_parentheses_override(self):
        self.assertEqual(parse("(a OR b) c"),
                         [("term", "a"), ("term", "b"), "OR", ("term", "c"), "AND"])

    def test_juxtaposition_is_and(self):
        self.assertEqual(parse("a b"), [("term", "a"), ("term", "b"), "AND"])

    def test_not_after_operand_becomes_and_not(self):
        self.assertEqual(parse("a NOT b"),
                         [("term", "a"), ("term", "b"), "NOT", "AND"])

    def test_unbalanced_parens(self):
        for text in ("(a", "a)"):
            with self.assertRaises(QueryError):
                parse(text)

    def test_empty_query(self):
        self.assertEqual(parse("   "), [])


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        idx = Index()
        for doc in [
            Document(1, "Alpha", "alpha beta beta", "", []),
            Document(2, "Beta", "beta gamma", "", []),
            Document(3, "Gamma", "gamma alpha", "", []),
        ]:
            idx.add(doc)
        idx.finish()
        self.idx = idx

    def test_or_and_and(self):
        self.assertEqual(search(self.idx, "alpha OR gamma"), [0, 1, 2])
        # d0 has alpha but no gamma; only d2 has both
        self.assertEqual(search(self.idx, "alpha AND gamma"), [2])

    def test_not(self):
        self.assertEqual(search(self.idx, "NOT alpha"), [1])
        self.assertEqual(search(self.idx, "beta AND NOT gamma"), [0])

    def test_phrase(self):
        self.assertEqual(search(self.idx, '"beta gamma"'), [1])
        self.assertEqual(search(self.idx, '"gamma beta"'), [])

    def test_empty_query_matches_nothing(self):
        self.assertEqual(search(self.idx, ""), [])

    def test_missing_term_is_empty_not_an_error(self):
        self.assertEqual(search(self.idx, "zeta"), [])
        self.assertEqual(search(self.idx, "zeta OR alpha"), [0, 2])

    def test_dangling_operator(self):
        with self.assertRaises(QueryError):
            evaluate(parse("a AND"), self.idx)

    def test_terms_of_dedupes(self):
        self.assertEqual(terms_of(parse('refund AND "refund card"')), ["refund", "card"])


if __name__ == "__main__":
    unittest.main()
