import numpy as np

from desk.answer import AbstainModel, Answerer, BigramLM


def test_guard_accepts_a_grounded_answer():
    ev = "Refunds are available within 14 days of the charge. Open Billing > Invoices."
    assert Answerer.guard("Refund within 14 days from Billing > Invoices", ev)[1]


def test_guard_rejects_an_invented_number():
    ev = "Refunds are available within 14 days of the charge."
    text, ok = Answerer.guard("Refunds take 30 days", ev)
    assert not ok and text == "Refunds take 30 days"


def test_guard_rejects_unrelated_words():
    ev = "Split archives over 2 GB before uploading."
    assert not Answerer.guard("Call your bank and dispute the payment with a manager", ev)[1]


def test_bigram_generation_is_reproducible_and_perplexity_is_finite():
    sents = ["Open the invoices page and void the charge.",
             "Open the sync settings and raise the transfer limit.",
             "The invoices page shows every charge."]
    a, b = BigramLM(sents), BigramLM(sents)
    assert a.generate("how do i open the invoices") == b.generate("how do i open the invoices")
    assert a.generate("invoices") != ""
    assert 0 < a.perplexity(["Open the invoices page."]) < 1e6


def test_abstain_model_separates_two_clear_groups():
    X = np.array([[0.9, 0.8, 1, 1, 1, 1, 0.5, 1, 0.9]] * 10 + [[0.0, 0.0, 0, 0, 0, 0, 0.0, 0, 0.0]] * 10)
    y = [1.0] * 10 + [0.0] * 10
    m = AbstainModel().fit(X, y)
    assert m.prob(X[0]) > 0.8
    assert m.prob(X[-1]) < 0.2
