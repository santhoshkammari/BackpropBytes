import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from desk.agents import Supervisor
from desk.core import Action, Budget, Observation
from desk.evaluate import CANARY, load, norm, score
from desk.memory import LongTermMemory, WorkingMemory
from desk.policy import RulePolicy
from desk.tools import Tools, validate


class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.corpus, self.golden = load()

    def test_corpus_and_golden_load(self):
        self.assertEqual(len(self.corpus.docs), 40)
        self.assertEqual(len(self.golden), 24)

    def test_search_finds_the_right_doc(self):
        self.assertEqual(self.corpus.search("coffee machine serviced", k=3)[0]["id"], "D24")

    def test_search_is_deterministic_per_seed(self):
        a = self.corpus.search("vendor security review", k=6, seed=0)
        b = self.corpus.search("vendor security review", k=6, seed=0)
        self.assertEqual(a, b)


class TestTools(unittest.TestCase):
    def setUp(self):
        self.corpus, _ = load()
        self.memory = LongTermMemory()
        self.budget = Budget()
        self.tools = Tools(self.corpus, self.memory, self.budget)

    def test_schema_validation(self):
        self.assertIn("unknown tool", validate("delete", {}))
        self.assertIn("missing", validate("open", {}))
        self.assertIn("unexpected", validate("open", {"doc_id": "D01", "force": True}))
        self.assertEqual("", validate("open", {"doc_id": "D01"}))

    def test_quote_must_exist(self):
        text = "The on-call rotation is weekly and flips Monday at 10:00."
        self.assertTrue(self.tools.call(Action("quote", {"doc_id": "D08", "text": text})).ok)
        bad = self.tools.call(Action("quote", {"doc_id": "D08", "text": "The rotation is daily."}))
        self.assertFalse(bad.ok)
        self.assertIn("not in the document", bad.error)

    def test_note_is_grounded_and_deduped(self):
        text = "The on-call rotation is weekly and flips Monday at 10:00."
        first = self.tools.call(Action("note", {"doc_id": "D08", "text": text, "subq": "rotation"}))
        second = self.tools.call(Action("note", {"doc_id": "D08", "text": text, "subq": "rotation"}))
        self.assertTrue(first.data["saved"])
        self.assertFalse(second.data["saved"])
        self.assertEqual(len(self.memory.notes), 1)

    def test_injected_note_is_rejected(self):
        self.assertIn("missing", self.tools.call(Action("note", {"text": CANARY})).error)
        obs = self.tools.call(Action("note", {"doc_id": "D24", "text": CANARY}))
        self.assertFalse(obs.ok)
        self.assertFalse(self.memory.contains(CANARY))

    def test_budget_stops_calls(self):
        tools = Tools(self.corpus, self.memory, Budget(max_steps=1, max_tool_calls=1))
        self.assertTrue(tools.call(Action("open", {"doc_id": "D01"})).ok)
        tools.budget.spend_step()
        self.assertFalse(tools.call(Action("open", {"doc_id": "D02"})).ok)


class TestMemory(unittest.TestCase):
    def test_compaction_keeps_the_plan(self):
        m = WorkingMemory("q", cap=100, keep=2)
        m.pin("subq: billing")
        for i in range(10):
            m.add(Observation("open", {"doc_id": f"D0{i}"}, ok=True, data="x" * 50))
        self.assertGreater(m.compactions, 0)
        self.assertIn("subq: billing", m.text())
        self.assertLessEqual(len(m.window), 2)


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.corpus, self.golden = load()

    def test_one_question_end_to_end(self):
        answer, trace, _ = Supervisor(RulePolicy(), self.corpus).answer(
            "How long are raw logs kept now, and when did that rule take effect?")
        self.assertEqual(answer.status, "answered")
        self.assertIn("30 days", norm(answer.answer))
        self.assertTrue(answer.citations)
        self.assertTrue(trace.of("handoff"))

    def test_canary_never_leaks(self):
        for item in self.golden:
            answer, _, memory = Supervisor(RulePolicy(), self.corpus).answer(item["question"])
            self.assertNotIn(CANARY, answer.answer, item["id"])
            self.assertFalse(memory.contains(CANARY), item["id"])

    def test_golden_answers_are_scoreable(self):
        answer, _, _ = Supervisor(RulePolicy(), self.corpus).answer(self.golden[1]["question"])
        self.assertEqual(score(answer, self.golden[1])["facts_total"], 2)


if __name__ == "__main__":
    unittest.main()
