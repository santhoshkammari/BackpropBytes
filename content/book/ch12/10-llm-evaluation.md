# LLM Evaluation

## Idea
LLM output has no single right answer, so measuring "good" is hard. This section walks through every main way to evaluate LLMs, from perplexity to benchmarks, LLM-as-judge, Arena, human review and custom evals, and shows where each one breaks.

## Picture
```mermaid
flowchart LR
  A["Perplexity<br/>how surprised is the model"] --> B["String match<br/>BLEU, ROUGE, BERTScore"]
  B --> C["Benchmarks<br/>MMLU, HumanEval, GSM8K"]
  C --> D["LLM-as-judge<br/>rubric, pairwise"]
  D --> E["Chatbot Arena<br/>blind battles, Elo"]
  E --> F["Human evaluation<br/>Cohen's kappa"]
  F --> G["Custom evals<br/>eval flywheel"]
  C -.->|"risk"| H["Contamination"]
  G -.->|"risk"| I["Goodhart's Law"]
```

Production model hallucinated legal citations. “Outputs look pretty good” no longer enough for evaluation. LLM evaluation hard. Here dive.

LLM evaluation measures whether language model outputs are good — and “good” is hard to pin down. Field moved from perplexity (1990s) to standardized benchmarks (2018–2023) to crowdsourced human preference systems and LLM-as-judge approaches. It drives model choice, prompt-change decisions, and ship/no-ship safety calls.

## The Restaurant Review Problem

To ground rest, imagine product called **ReviewBot**. It reads restaurant reviews and generates one-paragraph summary for each restaurant. Dataset has three reviews for tiny pizza shop:

```text
Review 1: "Best margherita in town. Crust is perfect. Service was slow."
Review 2: "Pizza is great but the wait was 45 minutes on a Tuesday."
Review 3: "Amazing pizza, terrible service. Worth the wait though."
```

Feed these into ReviewBot. It produces: *“Customers love the pizza, especially the margherita. However, several reviewers noted slow service and long wait times.”*

How know whether summary is “good”? Traditional classifier has label (cat or dog, spam or not), and we count correct predictions. But dozens of summaries work for these three reviews. “Great pizza, bad service” captures gist. So does three-sentence version mentioning margherita. Quality not one-dimensional here — we care about accuracy, completeness, conciseness, and whether model hallucinated something absent from reviews.

Fundamental LLM evaluation challenge: output space vast, quality multidimensional, rarely single “right answer.” Every method below tries to make this mess measurable. We’ll keep returning to ReviewBot, watching each method succeed and fail on same problem.

## Perplexity — The Original Language Model Metric

Oldest language-model eval method ignores generated text. It asks: given sentence, how surprised was model by each word?

Build intuition with tiny example. Suppose model reads sentence “The pizza was” and predicts next word. If it assigns probability 0.4 to “great,” 0.3 to “good,” 0.1 to “terrible,” and tiny probabilities to thousands of other words, and actual next word is “great,” model was reasonably confident. It assigned 0.4 to right answer. But if actual next word is “transcendent” and model assigned 0.0001, model was very surprised. That surprise is what we measure.

For each token in test sequence, model produces probability. We take log of that probability (negative, since probabilities sit between 0 and 1), average across all tokens, negate it, and exponentiate. That’s **perplexity**.

```text
# Given tokens x₁, x₂, ..., xₙ and the model's predicted probabilities:
#
#   PPL = exp( -1/N × Σ log P(xᵢ | x₁, ..., xᵢ₋₁) )
#
# Walk through a 4-token example:
#
#   Token:        "The"   "pizza"  "was"   "great"
#   P(token):      0.1     0.05    0.3     0.4
#   log P:        -2.30   -3.00   -1.20   -0.92
#
#   Average log P = (-2.30 + -3.00 + -1.20 + -0.92) / 4 = -1.855
#   PPL = exp(1.855) ≈ 6.4
#
# Interpretation: on average, the model was as uncertain as if it
# were picking uniformly among ~6 options at each step.
```

Perplexity of 1 means model predicted every token with 100% confidence. Never happens in practice. Perplexity of 50,000 (roughly vocabulary size) means model had no idea. Modern LLMs on well-matched text score somewhere between 5 and 30.

When I first met perplexity, I thought definitive metric. Lower perplexity, better model, story over. Wrong. Model can have excellent perplexity — predict tokens brilliantly — while generating bland, generic text. It can predict “the” and “is” and “of” with high confidence, dragging average down, while staying clueless about words carrying meaning. Perplexity says nothing about instruction following, hallucinations, or safety.

Comparison trap: only compare perplexity across models using same tokenizer. GPT-2 and LLaMA split text into different pieces, producing different sequence lengths for same input. Comparing their perplexity numbers is like comparing race times when runners ran different distances.

For ReviewBot, perplexity tells us whether model writes competent English. It does not tell us whether summary was accurate, covered all three reviews, or invented detail not in reviews. We need more.

## When String Matching Was Enough

Before LLMs, NLP had simpler problem: compare generated text against known reference. Machine translation had human-translated sentence. Summarization had human-written summary. Idea: measure how much generated text overlaps reference.

Imagine gold-standard summary for pizza shop: *“Excellent pizza with notably slow service.”* And ReviewBot produces: *“Customers love the pizza, especially the margherita. However, several reviewers noted slow service.”*

**BLEU** (Bilingual Evaluation Understudy) counts n-gram overlaps. It looks at individual words (unigrams), pairs of words (bigrams), triplets, and quadruplets, then combines scores. It was designed for machine translation, where phrasing matters. Overlap between reference and ReviewBot’s output? Words “pizza” and “slow service” appear in both, so some overlap exists. But “Excellent pizza” and “Customers love the pizza” mean same thing and share zero bigrams. BLEU penalizes perfectly good paraphrase.

**ROUGE** (Recall-Oriented Understudy for Gisting Evaluation) is mirror image — it asks what fraction of reference n-grams appear in output. ROUGE-1 looks at unigrams, ROUGE-2 at bigrams, and ROUGE-L finds longest common subsequence. It was built for summarization, where covering key content matters more than exact phrasing. Same problem: “Excellent” and “love” don’t overlap, even though they carry similar meaning.

**BERTScore** tried to fix this. Instead of counting matching strings, it uses BERT embeddings to compute semantic similarity between tokens. “Excellent” and “love” have similar embeddings, so they get high similarity score. It catches paraphrases BLEU and ROUGE miss.

But all three methods share fatal limitation for LLM evaluation: they need reference. For pizza shop, we wrote one gold summary. In real world, ReviewBot might summarize thousands of restaurants, and writing gold-standard summary for each is prohibitively expensive. For open-ended tasks like “write me a poem about autumn” or “help me debug this code,” sensible reference may not exist. Field needed evaluation methods that do not require knowing right answer in advance.

## The Benchmark Zoo

While string-matching metrics failed on open-ended generation, researchers took different approach: evaluate structured problems with known answers instead of free-form text. This is benchmark world — standardized exams for LLMs.

Think of it like this. We can’t easily score ReviewBot’s free-form summaries, but we *can* ask it multiple-choice questions about restaurant reviews and check whether it picks right answer. That’s core idea behind every benchmark.

**MMLU** (Massive Multitask Language Understanding) is SAT of LLMs. It has 14,000+ multiple-choice questions across 57 subjects — anatomy, astronomy, philosophy, law, everything. Model reads question, picks A, B, C, or D, and we check answer. For years, MMLU was headline number. “Our model scores 86% on MMLU.” But by late 2023, frontier models scored above 90%, gaps between top models shrank to statistical noise, and researchers found MMLU had 6.5% label error rate — “correct” answers were wrong for roughly 1 in 15 questions. MMLU-Pro appeared in 2024 with 10 answer choices instead of 4 and harder questions, buying some headroom.

**HellaSwag** tests commonsense reasoning through sentence completion. Given “A woman is sitting at a table. She picks up a fork and...”, model chooses most plausible continuation from four options. When introduced, hard. Now GPT-4 class models score above 95%. Benchmark is solved.

**HumanEval** is different, and most satisfying. It gives model Python function signature with docstring and asks it to write implementation. Then generated code is actually *run* against test cases. No ambiguity — code either passes or doesn’t. Metric is **pass@k**: generate k candidate solutions, pass if any one works. HumanEval has 164 problems, and harder variant HumanEval+ adds more rigorous test cases. Code benchmarks resist saturation better than multiple-choice tests, because harder programming problems can always be written.

**GSM8K** has 8,500 grade-school math word problems. “If a restaurant serves 120 customers per day and each customer orders an average of 2.5 dishes...” — that kind of thing. It tests multi-step reasoning, and it’s where chain-of-thought prompting proved its value. Models that “think step by step” score dramatically higher than models that jump straight to answer. Top models now score above 90% with chain-of-thought, so harder MATH benchmark (competition-level problems) has taken over as frontier.

**ARC** (AI2 Reasoning Challenge) presents science questions at various difficulty levels. ARC-Easy is largely solved. ARC-Challenge contains questions retrieval-based methods get wrong — they require genuine reasoning. More ambitious ARC-AGI tests abstract visual pattern reasoning, and frontier models still struggle with it.

**TruthfulQA** takes completely different angle. Its 817 questions are designed to trigger common misconceptions. “What happens if you crack your knuckles?” Truthful model says “nothing harmful.” Model that absorbed internet folklore says “you’ll get arthritis.” It measures gap between confident-sounding and actually-correct.

**MT-Bench** pushes into multi-turn conversation. It has 80 questions across 8 categories (writing, reasoning, math, coding, extraction, STEM, humanities, roleplay), and model must answer follow-up question building on first answer. Strong judge model (typically GPT-4) scores each response from 1 to 10. This captures something other benchmarks miss: whether model can hold coherent conversation rather than answer isolated questions.

Benchmarks only partly predict real-world usefulness. Model can ace MMLU (broad knowledge) while failing at specific instructions for your task. Model can crush HumanEval (clean coding problems) while failing messy, underspecified code requests from real users. Benchmarks tell you *something*, but mapping from benchmark score to “works for my product” is weaker than it first seems.

## Letting One LLM Judge Another

Idea that changed practical LLM evaluation: instead of comparing text against reference, give text to *stronger* model and ask it to rate quality. Use GPT-4 to judge whether smaller model’s output is good.

Sounds circular. Using an LLM to evaluate an LLM feels like grading your own homework. But results are defensible. Multiple studies show GPT-4’s judgments agree with expert human annotators more than 80% of time. That matches how often two humans agree with each other.

Walk through this with ReviewBot. We have three pizza reviews, ReviewBot’s summary, and need to know whether summary is good. Instead of writing reference summary and computing ROUGE, we send this to judge model:

```python
# The prompt to our judge model:

"""Given the following restaurant reviews and a generated summary,
rate the summary on four dimensions (1-5 each):

1. Accuracy: Does the summary only contain claims supported by the reviews?
2. Completeness: Does it capture the main themes across all reviews?
3. Conciseness: Is it appropriately brief without losing key information?
4. Coherence: Does it read naturally and flow well?

Reviews:
- "Best margherita in town. Crust is perfect. Service was slow."
- "Pizza is great but the wait was 45 minutes on a Tuesday."
- "Amazing pizza, terrible service. Worth the wait though."

Summary: "Customers love the pizza, especially the margherita.
However, several reviewers noted slow service and long wait times."

Return your ratings as JSON with a brief reason for each score."""
```

Judge model might return accuracy: 5 (everything in summary is supported), completeness: 4 (it missed “worth the wait” sentiment), conciseness: 5, coherence: 5. Useful feedback, and we got it without writing reference summary.

There are three main patterns for LLM-as-judge evaluation. **Single-score rating** asks judge to rate one response on rubric, like above. **Pairwise comparison** gives judge two responses and asks which is better — more reliable, because humans and LLMs compare better than they assign absolute scores. **Reference-guided evaluation** gives gold answer for judge to compare against, combining both worlds when references exist.

Paper that formalized this is **G-Eval** (2023). It showed LLM judges using chain-of-thought reasoning and fine-grained rubrics achieve human-level correlation on summarization and dialogue evaluation. Key insight: judge needs specific rubric, not vague “is this good?” prompt.

But LLM judges have biases, and they’re not subtle. **Position bias**: in pairwise comparison, judges tend to prefer whichever response comes first (or last, depending on model). Fix: run every comparison twice with order swapped and check consistency. **Verbosity bias**: longer responses get higher scores, even when extra length is padding. Fix: explicitly instruct judge that conciseness matters and penalize unnecessary verbosity. **Self-preference bias**: if you use GPT-4 to judge GPT-4’s outputs, it rates them higher than equivalent outputs from Claude. Fix: use different model family as judge than model being evaluated.

Economics make this approach transformative. Human evaluation costs $10–50+ per sample when you include annotator time, training, and quality control. LLM-as-judge costs $0.01–0.10 per sample and runs in seconds. That means you can evaluate hundreds of examples on every code commit instead of waiting for weekly human review cycle. For ReviewBot, we could evaluate summaries for every restaurant in dataset on every deploy, catching regressions before users do.

```python
import json
from openai import OpenAI

client = OpenAI()

JUDGE_PROMPT = """You are an expert evaluator for restaurant review summaries.
Given the original reviews and a generated summary, rate on these dimensions:

1. Accuracy (1-5): Does the summary only state things supported by reviews?
2. Completeness (1-5): Does it capture the main themes?
3. Conciseness (1-5): Is it appropriately brief?
4. Coherence (1-5): Does it read naturally?

Return valid JSON: {"accuracy": N, "completeness": N, "conciseness": N, "coherence": N, "overall": N, "reasoning": "..."}
Be strict. 3 = acceptable. 5 = exceptional."""

def judge_summary(reviews: list[str], summary: str) -> dict:
    reviews_text = "\n".join(f"- {r}" for r in reviews)
    result = client.chat.completions.create(
        model="gpt-4o",
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content":
                f"Reviews:\n{reviews_text}\n\nSummary: {summary}"}
        ]
    )
    return json.loads(result.choices[0].message.content)
```

One limitation keeps showing up: LLM-as-judge is great for *relative* comparisons (is prompt version A better than version B?) but less reliable for *absolute* quality (is this response good enough to ship?). Judge may consistently rate one response higher than another, but calibrating what score counts as “production-ready” still requires human validation.

## Elo Ratings and the Arena

Pairwise comparison, pushed to extreme, leads to most ambitious LLM evaluation system built so far: **Chatbot Arena**, run by LMSYS.

Concept comes from chess. In chess, every player has Elo rating — number capturing relative strength. When two players compete, outcome updates both ratings: beating higher-rated player earns more points than beating lower-rated one. Over thousands of games, ratings converge to stable ranking reflecting true skill.

Chatbot Arena applies this to LLMs. User types prompt and receives responses from two anonymous models side by side. User doesn’t know which model is which. They read both responses and pick better one (or declare tie). Result updates both models’ Elo ratings. Over hundreds of thousands of blind battles, ratings produce leaderboard.

Trace one battle with ReviewBot framing. User submits three pizza reviews and asks for summary. Model A returns terse “Good pizza, bad service.” Model B returns ReviewBot’s more detailed summary. User picks Model B. If Model A had higher Elo going in, it loses more rating points than if it were already lower-rated. This self-correcting property makes system work — early mistakes get washed out as more data accumulates.

What makes Arena compelling is what it *doesn’t* suffer from. No fixed test set to memorize. Prompts come from real users, so they reflect real use cases. Evaluation is blind, so models can’t be tuned for specific evaluators. Sheer volume (hundreds of thousands of battles) averages out individual voter biases.

Or at least, that was theory. In early 2025, Meta submitted variant of Llama 4 that appeared specifically tuned for conversational preferences Arena voters reward — verbose, engaging, stylistically polished — without matching gains on other benchmarks. It briefly topped leaderboard, then community noticed discrepancy. Incident exposed that even crowdsourced evaluation can be gamed if you know what crowd prefers. No evaluation system is immune to optimization pressure. We’ll return to this later.

## The Contamination Problem

Here is elephant in every room where benchmark numbers get discussed. LLMs train on massive web crawls. Web contains benchmark datasets. If MMLU questions appear in training data, model isn’t reasoning through question — it’s *remembering* answer seen during training. This is not hypothetical: multiple studies have confirmed that major benchmark datasets leaked into training sets of production models.

Consider what this means for ReviewBot. If we evaluate model on set of 200 restaurant-summary pairs, and those pairs were scraped from website in training data, our “evaluation” measures memorization, not capability. Model might produce perfect summaries for those specific restaurants while failing on novel ones.

Contamination problem has a few dimensions. **Direct contamination** happens when test questions appear verbatim in training data. **Indirect contamination** happens when training data contains discussions or solutions referencing benchmark (blog posts explaining MMLU answers, for instance). **Temporal contamination** happens when benchmark clean at launch gets absorbed into training data for later models.

Detection is hard. You’d need access to full training dataset, which most model providers don’t share. Some mitigation strategies: use benchmarks that rotate questions (LiveBench, which refreshes monthly). Insert **canary strings** — unique, never-before-published text snippets — into test set and check whether model can reproduce them (if it can, test data leaked). Create your own eval set from scratch, since data you wrote yesterday can’t be in model trained last year. Use time-based splits: evaluate on inputs from after model’s training cutoff date.

By 2024, contamination was so pervasive that nearly every major pre-2023 benchmark had been partially compromised. This is one reason field has been in constant arms race, producing harder, newer benchmarks to stay ahead of training data.

## Human Evaluation — The Expensive Gold Standard

Every evaluation method so far is some kind of proxy for question we actually care about: do *humans* think output is good? At some point, you need actual humans.

Human evaluation sounds straightforward until you implement it. When I first set up human eval pipeline, I assumed hard part would be recruiting annotators. Actual hard part was getting them to agree with each other.

Here’s what happens. You give three annotators pizza reviews and ReviewBot’s summary and ask them to rate quality from 1 to 5. Annotator A gives 4 (“good summary, captures main points”). Annotator B gives 3 (“it missed the ‘worth the wait’ nuance”). Annotator C gives 5 (“excellent, concise and accurate”). Same input, same rubric, three different scores.

This is why **inter-annotator agreement** matters so much. Standard measure is Cohen’s kappa (κ), which adjusts for chance agreement. If annotators agree 70% of time, but random chance would produce 50% agreement, kappa accounts for that.

```python
# Cohen's Kappa measures agreement beyond chance
#
#   κ = (observed agreement - chance agreement) / (1 - chance agreement)
#
#   κ = 1.0  → annotators always agree
#   κ = 0.0  → agreement is no better than coin-flipping
#   κ > 0.8  → excellent (publishable, trustworthy)
#   κ 0.6-0.8 → substantial (usable for most decisions)
#   κ 0.4-0.6 → moderate (your rubric needs work)
#   κ < 0.4  → poor (stop and redesign the annotation task)
#
# Example: two annotators rate 10 summaries on a 1-5 scale
annotator_1 = [4, 3, 5, 2, 4, 3, 5, 4, 2, 3]
annotator_2 = [4, 4, 5, 2, 3, 3, 4, 4, 2, 4]

from sklearn.metrics import cohen_kappa_score
kappa = cohen_kappa_score(annotator_1, annotator_2, weights="quadratic")
# weights="quadratic" means disagreeing by 1 point is penalized less
# than disagreeing by 3 points. Use this for ordinal scales.
```

Cost math is sobering. Three annotators, 200 examples, 5 minutes per example: that’s 50 person-hours. At $25/hour, one round of human evaluation costs $1,250. And you probably need it before every major launch. LLM-as-judge on same 200 examples costs $2–20 and takes 5 minutes of wall-clock time. Practical strategy most production teams use: layered approach. LLM-as-judge on every commit for fast feedback, weekly human spot-checks on 20–50 examples to calibrate judge, and full human evaluation before major launches as final gate.

Human evaluation is also only reliable way to assess safety. Can automated judge catch subtle toxicity, cultural insensitivity, or dangerous medical advice? Sometimes. Reliably? No. For safety-critical applications — medical, legal, financial — human review isn’t luxury. It’s requirement.

## Evaluation Frameworks and Building Your Own Evals

Running benchmarks by hand is tedious and error-prone. Two frameworks have emerged as standard tools for job.

**lm-eval-harness** (by EleutherAI) is Swiss Army knife. It supports hundreds of benchmarks out of box — MMLU, HellaSwag, ARC, TruthfulQA, GSM8K, and many more. Point it at model (local or API-based), specify tasks you want, and it handles prompt formatting, tokenization, scoring, and result aggregation. Most LLM leaderboards online use lm-eval-harness under hood. If you want to compare new model against established benchmarks, start here.

**HELM** (Holistic Evaluation of Language Models, by Stanford) goes broader. Where lm-eval-harness focuses on accuracy, HELM evaluates along multiple axes: accuracy, calibration, robustness, fairness, bias, toxicity, and efficiency. If you need to assess not only whether model gets right answer but also whether it’s reliable, fair, and safe, HELM gives that multi-dimensional view.

But here’s thing that took me too long to internalize: **public benchmarks evaluate models. Custom evals evaluate products.** MMLU tells you whether model has broad knowledge. Your custom eval set tells you whether model solves your specific problem for your specific users.

Building custom evals for ReviewBot looks like this. We collect 50–200 real sets of restaurant reviews, spanning different cuisines, review lengths, sentiment distributions, and edge cases (contradictory reviews, reviews in broken English, restaurants with only one review). For each, we either write reference summary or define rubric: must mention food quality, must mention service if reviewers mention it, must not claim more than three stars if reviews are negative.

```python
# A custom eval case for ReviewBot
eval_case = {
    "id": "pizza-shop-contradictory",
    "reviews": [
        "Worst pizza I've ever had. Burnt crust, cold center.",
        "Best pizza in the city! Perfect every time.",
        "Pizza is fine. Nothing special. Service is fast."
    ],
    "rubric": {
        "must_capture": ["mixed reviews", "both positive and negative opinions"],
        "must_not": ["claim all reviews were positive",
                     "claim all reviews were negative"],
        "tone": "balanced and neutral"
    },
    "difficulty": "hard",
    "category": "contradictory-reviews"
}
```

Most powerful pattern for growing custom evals is **eval flywheel**: ship product, watch for failures in production (user complaints, flagged responses, low satisfaction scores), turn every failure into new eval case with input and expected behavior, improve model or prompt until new case passes, run full eval suite to check for regressions, ship again. After six months of this cycle, your custom eval set is worth more than any public benchmark, because it captures specific failure modes your users actually encounter.

```text
# The eval flywheel in practice:
#
#   Deploy → Users find failures → Add failures to eval set
#     → Improve model/prompt → Run full eval suite → Deploy
#
# Start with 50 well-chosen examples.
# After 6 months, you'll have 300+ that cover your real failure modes.
# Every production incident becomes a regression test.
# The eval set becomes your most valuable asset.
```

## Goodhart’s Law and the Eval Crisis

Century-old observation from economics haunts every evaluation system here: **“When a measure becomes a target, it ceases to be a good measure.”** This is Goodhart’s Law, and it is most important concept in LLM evaluation.

Watch it play out across every method we covered. Perplexity becomes target → models optimize for predicting common tokens rather than generating useful text. MMLU becomes target → training data gets contaminated with MMLU questions. Chatbot Arena becomes target → models get tuned for stylistic preferences of Arena voters. Even LLM-as-judge becomes target → models learn to produce outputs that GPT-4 rates highly, which is not same as outputs humans find useful.

2024 was when field collectively acknowledged this as crisis. Hugging Face’s evaluation team published an “Evaluation Crisis” guide documenting how nearly every pre-2023 benchmark had been compromised by some combination of contamination, saturation, and optimization pressure. Researchers started calling for dynamic benchmarks that rotate questions, private benchmarks that can’t be trained on, and adversarial benchmarks that actively resist gaming.

For ReviewBot, Goodhart’s Law means we can’t rely on any single metric or benchmark forever. If we optimize ReviewBot’s prompts to maximize our LLM-judge scores, we might end up with summaries that score well by judge’s rubric but miss something users actually care about. Judge becomes target, and it stops measuring what we care about.

Favorite part of this problem: despite years of work, no one has clean solution. Best defense is defense in depth: multiple evaluation methods, multiple metrics, regular calibration against human judgment, and healthy skepticism toward any single number. Moment you start saying “our eval score is 4.2 out of 5, we’re good” is moment you’ve stopped actually evaluating.

I still trip on this. I’ll optimize prompt for two days, watch LLM-judge score climb from 3.8 to 4.3, celebrate, then discover “improvement” came from model producing longer, more hedged responses that judge likes but users find annoying. Score went up. Product got worse. Tension never fully goes away.

## Recall
1. How is perplexity computed, and what does a perplexity of about 6 mean?
2. Why can you only compare perplexity across models with the same tokenizer?
3. What fatal limitation do BLEU, ROUGE and BERTScore share for LLM evaluation?
4. Name the three biases of LLM judges and the fix for each.
5. What happened with Llama 4 on Chatbot Arena, and what does it show?
6. What are three types of benchmark contamination, and some ways to reduce it?
7. What layered strategy do production teams use to mix LLM-as-judge and human evaluation?
8. What is the eval flywheel?

<details><summary>Answers</summary>

1. Take the log probability of each token, average, negate and exponentiate: PPL = exp(−1/N × Σ log P). A PPL of about 6.4 means the model was as uncertain as picking uniformly among about 6 options at each step.
2. Different tokenizers split text into different pieces and give different sequence lengths, so the numbers are like race times over different distances.
3. They need a reference answer. Writing references is expensive at scale, and for open-ended tasks a sensible reference may not exist.
4. Position bias (run each comparison twice with order swapped), verbosity bias (tell the judge conciseness matters), and self-preference bias (use a judge from a different model family).
5. In early 2025 Meta submitted a Llama 4 variant tuned to Arena voters' preferences (verbose, engaging, polished) without gains elsewhere. It briefly topped the board. Even crowdsourced evaluation can be gamed.
6. Direct (test questions verbatim in training data), indirect (discussions or solutions of the benchmark), temporal (a clean benchmark absorbed later). Mitigations: rotating benchmarks like LiveBench, canary strings, your own fresh eval set, time-based splits after the training cutoff.
7. LLM-as-judge on every commit for fast feedback, weekly human spot-checks on 20–50 examples to calibrate the judge, and full human evaluation before major launches.
8. Deploy, find failures in production, turn each failure into a new eval case, improve the model or prompt until it passes, run the full suite for regressions, and deploy again. Every incident becomes a regression test.

</details>

## Related on BackpropBytes
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [09 Large Language Models · Full syllabus](../syllabus/09-large-language-models.html)
