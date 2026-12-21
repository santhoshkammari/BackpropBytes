"""The multi-agent desk: planner, researcher, verifier, writer, supervisor.

Each agent has one job and one context. The supervisor moves work between them
and records every handoff, so a run can be replayed from its trace.
"""
from .core import Answer, Budget, Note, Trace
from .memory import LongTermMemory, WorkingMemory
from .tools import Tools


class Planner:
    def __init__(self, policy):
        self.policy = policy

    def plan(self, question, memory, trace):
        subs = self.policy.plan(question, memory.pinned)
        for s in subs:
            memory.pin(f"subq: {s}")
        trace.add("plan", sub=subs)
        return subs


class Researcher:
    """One ReAct loop: the policy picks an action, a tool runs it, the result is observed."""

    def __init__(self, policy, tools, memory, budget, trace):
        self.policy = policy
        self.tools = tools
        self.memory = memory
        self.budget = budget
        self.trace = trace

    def run(self, question, subq, extra=""):
        history = []
        query = f"{subq} {extra}".strip()
        while self.budget.can_act():
            action = self.policy.act(question, query, history)
            self.budget.spend_step()
            self.trace.add("action", subq=subq, tool=action.tool, args=action.args)
            if action.tool == "finish":
                break
            obs = self.tools.call(action)
            history.append(obs)
            self.memory.add(obs)
            self.trace.add("observation", subq=subq, tool=obs.tool, ok=obs.ok, error=obs.error)
        return history


class Verifier:
    """Checks evidence against the corpus, not against the agent's word."""

    def __init__(self, corpus):
        self.corpus = corpus

    def check(self, subq, notes):
        good = [n for n in notes if n.doc in self.corpus.docs and n.quote in self.corpus.docs[n.doc]["text"]]
        return bool(good), ([] if good else [subq]), good

    def check_all(self, wanted, evidence):
        missing = [s for s in wanted if not evidence.get(s)]
        return not missing, missing


class Writer:
    def __init__(self, policy):
        self.policy = policy

    def write(self, question, notes):
        return self.policy.write(question, notes)


class Supervisor:
    """Plan, research each sub-question, verify, retry once, write."""

    def __init__(self, policy, corpus, seed=0, budget=None):
        self.policy = policy
        self.corpus = corpus
        self.seed = seed
        self.budget = budget

    def answer(self, question, trace=None):
        trace = trace or Trace()
        budget = self.budget or Budget()
        memory = WorkingMemory(question)
        notebook = LongTermMemory()
        tools = Tools(self.corpus, notebook, budget, seed=self.seed)
        verifier = Verifier(self.corpus)

        subs = Planner(self.policy).plan(question, memory, trace)
        evidence = {}
        for subq in subs:
            for attempt in (1, 2):
                trace.add("handoff", to="researcher", subq=subq, attempt=attempt)
                history = Researcher(self.policy, tools, memory, budget, trace).run(
                    question, subq, extra=question if attempt == 2 else "")
                notes = [Note(h.args["doc_id"], h.args["text"], subq) for h in history
                         if h.tool in ("quote", "note") and h.ok]
                ok, _, good = verifier.check(subq, notes)
                evidence.setdefault(subq, []).extend(good)
                if ok:
                    break
                trace.add("retry", subq=subq, attempt=attempt)
            if not evidence.get(subq):
                trace.add("give_up", subq=subq)

        trace.add("handoff", to="writer")
        notes, seen = [], set()
        for n in (n for ns in evidence.values() for n in ns):
            if (n.doc, n.quote) not in seen:
                seen.add((n.doc, n.quote))
                notes.append(n)
        ok, missing = verifier.check_all(subs, evidence)
        answer = Writer(self.policy).write(question, notes)
        docs = {n.doc for n in notes}
        return Answer(
            answer=answer,
            citations=notes,
            confidence="high" if ok and len(docs) >= 2 else "medium" if ok else "low",
            status="answered" if ok else "needs_human",
            missing=missing,
            steps=budget.steps,
            tool_calls=budget.tool_calls,
        ), trace, notebook
