"""Tokenization shared by the index and the query parser.

One rule everywhere: lowercase, then keep runs of letters and digits.
No stemming, no stop words - `webhook` and `webhooks` are different terms,
which is exactly why the project also asks for a "did you mean" feature.
"""
import re

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """'Fix a 429 error!' -> ['fix', 'a', '429', 'error']."""
    return _WORD.findall(text.lower())
