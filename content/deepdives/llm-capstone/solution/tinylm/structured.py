"""Schema-constrained JSON decoding with a character-level NFA.

The schema is compiled into a stack of items (literals, strings, enums). A state
is a set of stack configurations, so overlapping alternatives (enum "1" vs "12")
are handled without special cases. At every step the logits of tokens that cannot
extend the state are masked to -inf, so the model can only produce valid JSON.
"""
import json

import torch

SUPPORTED = ("object", "string", "integer", "boolean")


def compile_schema(s):
    """Schema -> a list of items in emission order. Items: ("lit", text), ("str", max, n), ("enum", options)."""
    t = s["type"]
    if t == "object":
        items = [("lit", "{")]
        keys = list(s["properties"])
        for i, key in enumerate(keys):
            items += [("lit", '"%s": ' % key)] + compile_schema(s["properties"][key])
            if i < len(keys) - 1:
                items += [("lit", ", ")]
        return items + [("lit", "}")]
    if t == "string":
        if "enum" in s:
            return [("lit", '"'), ("enum", tuple(s["enum"])), ("lit", '"')]
        return [("lit", '"'), ("str", s.get("max_len", 32), 0), ("lit", '"')]
    if t == "integer":
        return [("enum", tuple(str(n) for n in range(s.get("min", 0), s.get("max", 9) + 1)))]
    if t == "boolean":
        return [("enum", ("true", "false"))]
    raise ValueError("unsupported schema type %r" % t)


class JsonFSM:
    def __init__(self, schema):
        self.schema = schema
        self.start = frozenset([tuple(reversed(compile_schema(schema)))])

    @staticmethod
    def _advance(stack, ch):
        """All stacks reachable by consuming one character (an NFA step)."""
        if not stack:
            return
        top = stack[-1]
        head, rest = top, stack[:-1]
        if head[0] == "lit":
            if head[1].startswith(ch):
                left = head[1][1:]
                if left:
                    yield rest + (("lit", left),)
                else:
                    yield rest
        elif head[0] == "str":
            max_len, n = head[1], head[2]
            if ch != '"' and ch != "\\" and n < max_len and 32 <= ord(ch) <= 126:
                yield rest + (("str", max_len, n + 1),)
            # a string may end at any point: let the rest of the stack try this character too
            if rest:
                yield from JsonFSM._advance(rest, ch)
        elif head[0] == "enum":
            options = head[1]
            prefix = (head[2] if len(head) > 2 else "") + ch
            hit = [o for o in options if o.startswith(prefix)]
            if hit:
                if prefix in hit:
                    yield rest
                if any(o != prefix for o in hit):
                    yield rest + (("enum", options, prefix),)

    def step(self, states, ch):
        return frozenset(nxt for stack in states for nxt in self._advance(stack, ch))

    def feed(self, states, text):
        for ch in text:
            states = self.step(states, ch)
            if not states:
                break
        return states

    @staticmethod
    def accepting(states):
        return any(not stack for stack in states)


def validate(obj, schema):
    """Small validator for the same schema subset (used by the tests and the demo)."""
    t = schema["type"]
    if t == "object":
        if not isinstance(obj, dict):
            return False
        if set(schema.get("required", schema["properties"])) - set(obj):
            return False
        return all(k in schema["properties"] and validate(v, schema["properties"][k])
                   for k, v in obj.items())
    if t == "string":
        if not isinstance(obj, str):
            return False
        if "enum" in schema:
            return obj in schema["enum"]
        return len(obj) <= schema.get("max_len", 32)
    if t == "integer":
        return isinstance(obj, int) and not isinstance(obj, bool) and \
            schema.get("min", 0) <= obj <= schema.get("max", 9)
    if t == "boolean":
        return isinstance(obj, bool)
    return False


@torch.no_grad()
def constrained_generate(model, tok, prompt, schema, max_tokens=64, greedy=True, seed=None):
    """Decode until the schema is complete; every returned string is valid JSON for the schema."""
    model.eval()
    fsm = JsonFSM(schema)
    states = fsm.start
    ids = list(prompt)
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    for _ in range(max_tokens):
        if fsm.accepting(states):
            break
        logits, _ = model(torch.tensor(ids)[None])
        logits = logits[0, -1].clone()
        allowed = []
        for tid in range(len(logits)):
            nxt = fsm.feed(states, tok.token_bytes(tid).decode("latin-1"))
            if nxt:
                allowed.append((tid, nxt))
        if not allowed:
            break
        keep = torch.tensor([tid for tid, _ in allowed])
        masked = torch.full_like(logits, float("-inf"))
        masked[keep] = logits[keep]
        tid = int(masked.argmax()) if greedy else int(torch.multinomial(
            torch.softmax(masked, -1), 1, generator=gen))
        states = dict(allowed)[tid]
        ids.append(tid)
    text = tok.decode(ids[len(prompt):])
    return text, states


def parse_and_check(text, schema):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if validate(obj, schema) else None
