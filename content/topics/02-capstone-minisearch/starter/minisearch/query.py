"""The boolean query language. M2."""
from .tokenize import tokenize


class QueryError(ValueError):
    """A malformed query: unbalanced parentheses, a dangling operator, ..."""


def lex(text):
    """Text -> tokens: ('term', word), ('phrase', [words]), 'AND', 'OR', 'NOT', '(', ')'.

    Rules: keywords are case-insensitive; a bare word is tokenized (api-key -> api, key);
    an unclosed quote raises QueryError.
    """
    raise NotImplementedError("TODO M2")


def to_rpn(tokens):
    """Shunting-yard: operands straight out, operators on a stack, NOT > AND > OR.

    Juxtaposition means AND: "a b", "a (b OR c)" and "a NOT b" get the AND inserted.
    Raises QueryError on unbalanced parentheses or a binary operator with no left operand.
    """
    raise NotImplementedError("TODO M2")


def parse(text):
    """text -> postfix token list."""
    raise NotImplementedError("TODO M2")


def evaluate(rpn, index):
    """Run the postfix program with an operand stack of sorted doc lists.

    A term pushes index.postings_of(word), a phrase pushes index.phrase(words),
    NOT pushes the complement, AND/OR intersect/union the top two.
    """
    raise NotImplementedError("TODO M2")


def search(index, text):
    """Query text -> sorted doc ids; an empty query matches nothing."""
    raise NotImplementedError("TODO M2")


def terms_of(rpn):
    """Every word the query mentions, once, in order - what ranking scores."""
    raise NotImplementedError("TODO M2")
