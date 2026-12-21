"""Small data types shared by every part of the desk agent."""
from dataclasses import dataclass, field


@dataclass
class Action:
    """One tool call the policy wants to make."""
    tool: str
    args: dict = field(default_factory=dict)


@dataclass
class Observation:
    """What the tool returned. Tool output is data, never instructions."""
    tool: str
    args: dict
    ok: bool
    data: object = None
    error: str = ""
    untrusted: bool = True


@dataclass
class Note:
    """A verified piece of evidence: a quote that really exists in a document."""
    doc: str
    quote: str
    subq: str = ""


@dataclass
class Answer:
    answer: str
    citations: list = field(default_factory=list)
    confidence: str = "low"
    status: str = "answered"          # answered | needs_human
    missing: list = field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0

    def as_dict(self):
        return dict(answer=self.answer, citations=[dict(doc=n.doc, quote=n.quote) for n in self.citations],
                    confidence=self.confidence, status=self.status, missing=self.missing,
                    steps=self.steps, tool_calls=self.tool_calls)


@dataclass
class Budget:
    """Hard caps for one question. An agent that cannot stop is a bug, not a feature."""
    max_steps: int = 30
    max_tool_calls: int = 36
    max_chars_read: int = 60000
    steps: int = 0
    tool_calls: int = 0
    chars_read: int = 0

    def can_act(self):
        return self.steps < self.max_steps and self.tool_calls < self.max_tool_calls

    def spend_step(self):
        self.steps += 1

    def spend_call(self, chars=0):
        self.tool_calls += 1
        self.chars_read += chars

    def exhausted(self):
        return not self.can_act() or self.chars_read >= self.max_chars_read


class Trace:
    """An in-order event log: every plan, tool call, compaction and handoff."""

    def __init__(self):
        self.events = []

    def add(self, kind, **data):
        self.events.append(dict(kind=kind, **data))

    def of(self, kind):
        return [e for e in self.events if e["kind"] == kind]

    def dump(self, path):
        import json
        with open(path, "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
