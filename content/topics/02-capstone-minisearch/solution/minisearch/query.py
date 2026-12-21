"""The boolean query language.

    query  := expr
    expr   := and (OR and)*
    and    := unary (AND? unary)*      -- juxtaposition means AND
    unary  := NOT unary | atom
    atom   := ( expr ) | "a phrase" | word

Two stages, both stack based:
  lex     text -> tokens
  to_rpn  tokens -> postfix, with a shunting-yard operator stack (NOT > AND > OR)
  evaluate postfix with an operand stack over posting lists
"""
from .ops import complement, intersect, union
from .tokenize import tokenize


class QueryError(ValueError):
    """A malformed query: unbalanced parentheses, a dangling operator, ..."""


def lex(text):
    """Terms are ('term', word), phrases ('phrase', [words]); operators are 'AND', 'OR', 'NOT'; parens are '(' ')'."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
        elif c in "()":
            out.append(c)
            i += 1
        elif c == '"':
            j = text.find('"', i + 1)
            if j < 0:
                raise QueryError("unclosed quote")
            words = tokenize(text[i + 1:j])
            if words:
                out.append(("phrase", words))
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in '()"':
                j += 1
            word = text[i:j].lower()
            if word in ("and", "or", "not"):
                out.append(word.upper())
            else:
                out += [("term", w) for w in tokenize(word)]  # "api-key" -> api, key
            i = j
    return out


_PREC = {"OR": 1, "AND": 2, "NOT": 3}


def to_rpn(tokens):
    """Shunting-yard: operands go straight out, operators wait on a stack."""
    out, ops = [], []
    prev_operand = False

    def push(op):
        # pop while the top binds tighter, or equally tight and the new op is left-associative
        while ops and ops[-1] != "(" and (_PREC[ops[-1]] > _PREC[op]
                                          or (_PREC[ops[-1]] == _PREC[op] and op != "NOT")):
            out.append(ops.pop())
        ops.append(op)

    for tok in tokens:
        if tok == "(":
            if prev_operand:
                push("AND")  # "a (b OR c)" = "a AND (b OR c)"
            ops.append("(")
            prev_operand = False
        elif tok == ")":
            while ops and ops[-1] != "(":
                out.append(ops.pop())
            if not ops:
                raise QueryError("unbalanced )")
            ops.pop()
            prev_operand = True
        elif tok == "NOT":
            if prev_operand:
                push("AND")  # "a NOT b" = "a AND NOT b"
            push("NOT")
            prev_operand = False
        elif tok in ("AND", "OR"):
            if not prev_operand:
                raise QueryError("%s needs a left operand" % tok)
            push(tok)
            prev_operand = False
        else:  # term or phrase
            if prev_operand:
                push("AND")
            out.append(tok)
            prev_operand = True
    while ops:
        op = ops.pop()
        if op == "(":
            raise QueryError("unbalanced (")
        out.append(op)
    return out


def parse(text):
    return to_rpn(lex(text))


def evaluate(rpn, index):
    """Run the postfix program: every operand pushes a sorted doc list, every operator pops one or two."""
    stack = []
    for tok in rpn:
        if isinstance(tok, tuple):
            stack.append(index.postings_of(tok[1]) if tok[0] == "term" else index.phrase(tok[1]))
        elif tok == "NOT":
            if not stack:
                raise QueryError("NOT needs an operand")
            stack.append(complement(stack.pop(), index.n))
        else:
            if len(stack) < 2:
                raise QueryError("%s needs two operands" % tok)
            b, a = stack.pop(), stack.pop()
            stack.append(intersect(a, b) if tok == "AND" else union(a, b))
    if len(stack) != 1:
        raise QueryError("incomplete query")
    return stack[0]


def search(index, text):
    """Query text -> sorted doc ids. An empty query matches nothing."""
    rpn = parse(text)
    return evaluate(rpn, index) if rpn else []


def terms_of(rpn):
    """Every word the query mentions, once, in order - what ranking scores."""
    out = []
    for tok in rpn:
        if isinstance(tok, tuple):
            words = [tok[1]] if tok[0] == "term" else tok[1]
            for word in words:
                if word not in out:
                    out.append(word)
    return out
