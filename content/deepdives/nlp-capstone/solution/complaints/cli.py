"""End-to-end demo and single-text triage."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from .brief import answer, draft_reply, faithfulness, guard, make_brief, rouge_l
from .data import dedupe, load_jsonl, time_split
from .evaluate import bootstrap_ci
from .extract import extract, key, score
from .route import MultinomialNB, SoftmaxRegression, Tfidf, macro_f1, most_confused, per_class

# Hand labels for the demo test rows: (substring in the narrative, label).
# A substring is used instead of an offset so a typo in the data shows up as "not found".
GOLD: dict[str, list[tuple[str, str]]] = {
    "9003": [("$450", "MONEY"), ("March 3, 2025", "DATE"), ("Acme Bank", "COMPANY"),
             ("credit card", "PRODUCT"), ("I want a refund", "DEMAND")],
    "9006": [("$1,200", "MONEY"), ("February 14, 2025", "DATE"), ("Northstar Savings", "COMPANY"),
             ("Please remove the hold", "DEMAND")],
    "9010": [("$89.99", "MONEY"), ("January 9, 2025", "DATE"), ("Acme Bank", "COMPANY"),
             ("Credit card", "PRODUCT"), ("I am requesting a chargeback", "DEMAND")],
    "9013": [("$2,400", "MONEY"), ("December 2, 2024", "DATE"), ("Summit Collections", "COMPANY"),
             ("I dispute this debt", "DEMAND")],
    "9017": [("$75", "MONEY"), ("November 18, 2024", "DATE"), ("Northstar Savings", "COMPANY"),
             ("Please refund the fees", "DEMAND")],
    "9020": [("$310", "MONEY"), ("October 5, 2024", "DATE"), ("Relay Payments", "COMPANY"),
             ("I need the money delivered", "DEMAND")],
}

# One hand-written reference brief per labelled row: what a good agent note says.
REF_BRIEF = {
    "9003": "Acme Bank charged the customer's credit card $450 twice for one purchase. The agent promised the duplicate would drop off and it did not. The customer wants the duplicate charge refunded and a written explanation.",
    "9006": "Northstar Savings put a $1,200 hold on the customer's account on February 14, 2025 without authorization. Three calls have not resolved it. The customer wants the hold removed and to know who authorized it.",
    "9010": "An $89.99 subscription charge from Acme Bank appeared on the customer's credit card on January 9, 2025. The dispute was closed and the charge returned. The customer wants a chargeback and the merchant blocked.",
    "9013": "Summit Collections claims the customer owes $2,400 from an account closed on December 2, 2024, with no validation notice. The customer disputes the debt and wants proof it is theirs.",
    "9017": "Northstar Savings charged $75 in overdraft fees on November 18, 2024 after posting a deposit late. The deposit was made on time at the branch. The customer wants the fees refunded and the posting date corrected.",
    "9020": "The customer sent $310 to their landlord through Relay Payments on October 5, 2024 and the transfer is still pending. Support keeps promising 24 hours. The customer wants it delivered or returned.",
}


def gold_spans(rec) -> set[tuple[int, int, str]]:
    out = set()
    for sub, label in GOLD.get(rec.complaint_id, []):
        i = rec.narrative.find(sub)
        if i >= 0:
            out.add((i, i + len(sub), label))
    return out


def span_report(records, companies, products, strict: bool) -> dict:
    tp = n_gold = n_pred = 0
    per = defaultdict(lambda: [0, 0, 0])  # tp, n_gold, n_pred
    for r in records:
        g = gold_spans(r)
        p = key(extract(r.narrative, companies, products))
        s = score(g, p, strict)
        tp, n_gold, n_pred = tp + s["tp"], n_gold + s["n_gold"], n_pred + s["n_pred"]
        for lab in {x[2] for x in g} | {x[2] for x in p}:
            ss = score({x for x in g if x[2] == lab}, {x for x in p if x[2] == lab}, strict)
            per[lab][0] += ss["tp"]
            per[lab][1] += ss["n_gold"]
            per[lab][2] += ss["n_pred"]
    pr = tp / n_pred if n_pred else 0.0
    rc = tp / n_gold if n_gold else 0.0
    def row(t, ng, npred):
        p = t / npred if npred else 0.0
        r = t / ng if ng else 0.0
        return dict(precision=round(p, 3), recall=round(r, 3), f1=round(2 * p * r / (p + r), 3) if p + r else 0.0)
    return dict(precision=round(pr, 3), recall=round(rc, 3),
                f1=round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0,
                tp=tp, n_gold=n_gold, n_pred=n_pred,
                per_type={k: row(*v) for k, v in sorted(per.items())})


def qa_report(records, companies, products) -> dict:
    ok = n = abstain_ok = abstain_n = 0
    for r in records:
        spans = extract(r.narrative, companies, products)
        g = gold_spans(r)
        for question, label in [("How much was charged?", "MONEY"), ("When did this happen?", "DATE"),
                                ("Which company?", "COMPANY"), ("What product?", "PRODUCT")]:
            has_gold = any(x[2] == label for x in g)
            got = answer(question, spans)
            if has_gold:
                n += 1
                ok += int(got is not None and got[1].label == label)
            else:
                abstain_n += 1
                abstain_ok += int(got is None)
    return dict(answer_accuracy=round(ok / n, 3) if n else 0.0, answered=n,
                abstain_precision=round(abstain_ok / abstain_n, 3) if abstain_n else 0.0,
                abstain_cases=abstain_n)


def demo(path: str) -> dict:
    recs = dedupe(load_jsonl(path))
    train, test = time_split(recs)
    vec = Tfidf(max_features=2000).fit([r.narrative for r in train])
    Xtr, Xte = vec.transform([r.narrative for r in train]), vec.transform([r.narrative for r in test])
    ytr, yte = [r.product for r in train], [r.product for r in test]
    majority = Counter(ytr).most_common(1)[0][0]
    models = {"majority": None, "naive_bayes": MultinomialNB().fit(Xtr, ytr),
              "softmax": SoftmaxRegression(epochs=200).fit(Xtr, ytr)}
    routing = {}
    for name, model in models.items():
        pred = [majority] * len(yte) if model is None else model.predict(Xte)
        correct = [int(a == b) for a, b in zip(pred, yte)]
        routing[name] = dict(macro_f1=round(macro_f1(yte, pred), 3),
                             ci95=[round(x, 3) for x in bootstrap_ci(correct)],
                             per_class={k: round(v["f1"], 3) for k, v in per_class(yte, pred).items()})
    routing["most_confused"] = most_confused(yte, models["softmax"].predict(Xte), 3)

    companies = tuple({r.company for r in train})
    products = tuple({r.product for r in train})
    labelled = [r for r in test if r.complaint_id in GOLD]
    one = labelled[0]
    spans = extract(one.narrative, companies, products)
    brief = make_brief(one.narrative, spans)
    draft = draft_reply(one.company, one.product, spans)
    kept, dropped = guard(draft + " A $9,999 fee was charged twice.", one.narrative)
    brief_text = " ".join(b for b, _ in brief)
    return dict(
        rows=len(recs), train=len(train), test=len(test), test_products=dict(Counter(yte)),
        routing=routing,
        extraction=dict(strict=span_report(labelled, companies, products, True),
                        relaxed=span_report(labelled, companies, products, False)),
        qa=qa_report(labelled, companies, products),
        brief=dict(rouge_l=round(sum(rouge_l(" ".join(b for b, _ in make_brief(r.narrative, extract(r.narrative, companies, products))),
                                            REF_BRIEF[r.complaint_id]) for r in labelled) / len(labelled), 3),
                   n_references=len(labelled)),
        example=dict(complaint_id=one.complaint_id, brief=[b for b, _ in brief],
                     brief_rouge_l=round(rouge_l(brief_text, REF_BRIEF[one.complaint_id]), 3),
                     faithfulness=round(faithfulness(brief, spans), 3),
                     draft_kept=kept, draft_dropped=dropped),
    )


def triage(text: str) -> dict:
    spans = extract(text)
    return dict(routing="(train the router on real data)", spans=[s.__dict__ for s in spans],
                brief=[b for b, _ in make_brief(text, spans)],
                money=answer("How much?", spans), demand=answer("What do they want?", spans))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run every stage on a JSONL file")
    d.add_argument("--data", default="data/sample.jsonl")
    t = sub.add_parser("triage", help="extract facts from one text")
    t.add_argument("text")
    a = ap.parse_args()
    if a.cmd == "demo":
        print(json.dumps(demo(a.data), indent=1, default=str))
    else:
        print(json.dumps(triage(a.text), indent=1))


if __name__ == "__main__":
    main()
