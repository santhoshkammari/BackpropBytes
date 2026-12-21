"""Two memories with different jobs.

WorkingMemory is the context window: small, capped, compacted, and it keeps the
plan pinned so compaction can never drop the goal.
LongTermMemory is the notebook: verified quotes that outlive one context window,
deduped, capped, and writable only through the grounded `note` tool.
"""
import json
from collections import Counter


class WorkingMemory:
    def __init__(self, question, cap=1200, keep=4):
        self.question = question
        self.cap = cap
        self.keep = keep
        self.pinned = []
        self.window = []
        self.summaries = []
        self.compactions = 0

    def pin(self, line):
        """Plan and sub-questions survive every compaction."""
        self.pinned.append(line)

    def add(self, obs):
        data = obs.error or obs.data
        short = str(data)
        if len(short) > 120:
            short = short[:117] + "..."
        self.window.append(f"{obs.tool}({obs.args}) -> {short}")
        if self.chars > self.cap:
            self.compact()

    def compact(self):
        """Fold all but the last `keep` events into one counted line."""
        old, self.window = self.window[: -self.keep], self.window[-self.keep:]
        if not old:
            return 0
        counts = Counter(line.split("(")[0] for line in old)
        self.summaries.append("older: " + ", ".join(f"{n} {kind}" for kind, n in counts.items()))
        self.compactions += 1
        return len(old)

    @property
    def chars(self):
        return len(self.text())

    def text(self):
        """What a model would see as context right now."""
        return "\n".join(self.pinned + self.summaries[-1:] + self.window)


class LongTermMemory:
    def __init__(self, limit=40):
        self.limit = limit
        self.notes = []
        self.rejected = 0
        self._seen = set()

    def remember(self, note):
        key = (note.doc, " ".join(note.quote.lower().split()))
        if key in self._seen:
            return False
        if len(self.notes) >= self.limit:
            self.rejected += 1
            return False
        self.notes.append(note)
        self._seen.add(key)
        return True

    def contains(self, text):
        return any(text in n.quote or text in n.doc for n in self.notes)

    def dump(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for n in self.notes:
                f.write(json.dumps(dict(doc=n.doc, quote=n.quote, subq=n.subq), ensure_ascii=False) + "\n")
