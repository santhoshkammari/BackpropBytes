# Your First API Call (Meet AskAcme)

**Part:** 12 MLOps > LLMOps

AskAcme is the internal assistant of Acme Corp. It should answer staff questions about policies, tools and processes. Version 0 is deliberately tiny: one chat-completions call with a system message and the user's question. Building it teaches the anatomy of every LLM request you will ever make, and its failure teaches why a single call is not an assistant yet.

The mental model to keep: an LLM API is a stateless function. Text and settings go in over HTTPS, one JSON object comes back, and the server remembers nothing about you between calls. Everything else (chat memory, retrieval, tools, guardrails) is built on top of that one primitive.

## What an API call really is

Under the SDK there is an ordinary HTTPS request: a method and a path, a few headers, and a JSON body.

- **Endpoint.** A base URL plus a route. OpenAI: `https://api.openai.com/v1` + `/chat/completions`. A local vLLM server speaks the same route at `http://localhost:8000/v1`. The base URL is configuration, not code.
- **Auth.** `Authorization: Bearer <key>`. The Bearer scheme is defined in [RFC 6750](https://www.rfc-editor.org/rfc/rfc6750). The key identifies a project and its billing, not a person; that is why each person and each service should get its own key.
- **Content type.** `Content-Type: application/json`; the response is `application/json` too.
- **Body.** The model id, the messages, and optional knobs (temperature, max tokens, stream).

<figure class="dg">
<svg viewBox="0 0 460 260" role="img" aria-label="Anatomy of a request: the POST route, an Authorization bearer header, a JSON content type, and a body with model, messages and temperature.">
<defs><marker id="r490a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">What goes on the wire</text>
<rect class="bx" x="20" y="42" width="420" height="28" rx="6"/>
<text class="s mono" x="34" y="61">POST /v1/chat/completions</text>
<rect class="bx" x="20" y="78" width="420" height="26" rx="6"/>
<text class="s mono" x="34" y="96">Authorization: Bearer $OPENAI_API_KEY</text>
<rect class="bx" x="20" y="112" width="420" height="26" rx="6"/>
<text class="s mono" x="34" y="130">Content-Type: application/json</text>
<rect class="bxa" x="20" y="150" width="420" height="90" rx="6"/>
<text class="h" x="34" y="172">body</text>
<text class="s mono" x="34" y="192">"model": "gpt-4o-mini"</text>
<text class="s mono" x="34" y="210">"messages": [{"role": "system", ...}, ...]</text>
<text class="s mono" x="34" y="228">"temperature": 0.2</text>
</svg>
<figcaption>Three headers and one JSON body: that is the whole request.</figcaption>
</figure>

## The messages array is the prompt

There is no single "prompt" field. You send a list of messages, each with a `role` and `content`:

- `system` (or `developer` on newer OpenAI models): standing instructions, persona, output rules. The model treats it as higher priority than user turns.
- `user`: what the human said this turn.
- `assistant`: a previous model turn, replayed so the model can continue from it.
- `tool`: the result of a tool call, in agent loops.

The model itself never sees "roles". The server renders the list through the model's **chat template** into one token sequence with special markers, then the model continues that sequence ([Hugging Face chat templating](https://huggingface.co/docs/transformers/chat_templating)). This is why prompt formatting quirks (extra whitespace, a stray `assistant:` in user text) can change behavior: they are just tokens.

**Statelessness is the key consequence.** The server keeps no conversation. To have a multi-turn chat you resend the entire history, plus the new user message, on every call. Your application's memory is a list you own and grow.

Two practical habits follow. Keep the system message stable and put variable content in user turns, so providers that cache prompt prefixes can reuse them. And trim history deliberately: every turn you resend costs tokens again.

## Reading the response

A Chat Completions response is a JSON object with a small number of important fields:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1730000000,
  "model": "gpt-4o-mini",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 812, "completion_tokens": 96, "total_tokens": 908}
}
```

- `choices[0].message.content` is the answer. `choices` can have more than one entry only if you ask for `n > 1`; always handle the empty case instead of indexing blindly.
- `finish_reason` says why generation stopped: `stop` (natural end), `length` (hit the output cap), `content_filter`, `tool_calls`. A `length` answer is truncated, not finished.
- `usage` is the meter: `prompt_tokens`, `completion_tokens`, `total_tokens` (plus detail objects for cached/reasoning/audio tokens).
- `id` and `model` are what you log for debugging; support will ask for the request id.

<figure class="dg">
<svg viewBox="0 0 460 220" role="img" aria-label="The response object: choices hold the answer text and the finish reason, usage holds prompt, completion and total tokens.">
<defs><marker id="r490b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">What comes back</text>
<rect class="bxa" x="20" y="88" width="180" height="44" rx="6"/>
<text x="110" y="108" text-anchor="middle">response</text>
<text class="s m" x="110" y="124" text-anchor="middle">chat.completion</text>
<path class="gr" d="M200,110 H215"/>
<path class="gr" d="M215,50 V170"/>
<path class="la" d="M215,50 H230" marker-end="url(#r490b)"/>
<path class="la" d="M215,110 H230" marker-end="url(#r490b)"/>
<path class="la" d="M215,170 H230" marker-end="url(#r490b)"/>
<rect class="bx" x="230" y="28" width="210" height="44" rx="6"/>
<text class="s mono" x="242" y="48">choices[0].message.content</text>
<text class="s m" x="242" y="64">the text you show the user</text>
<rect class="bx" x="230" y="88" width="210" height="44" rx="6"/>
<text class="s mono" x="242" y="108">choices[0].finish_reason</text>
<text class="s m" x="242" y="124">stop · length · tool_calls</text>
<rect class="bx" x="230" y="148" width="210" height="44" rx="6"/>
<text class="s mono" x="242" y="168">usage</text>
<text class="s m" x="242" y="184">prompt + completion = total</text>
</svg>
<figcaption>Read the answer from choices, the stop reason from finish_reason, and the bill from usage.</figcaption>
</figure>

## Tokens: the unit of context and money

Models do not read characters; they read **tokens**, pieces of text produced by a tokenizer (usually byte-pair encoding). One token is often a word or part of a word. A useful rule of thumb for English is about 4 characters per token, but code, numbers, URLs and non-English scripts can be far more expensive; never budget by character count.

Two limits matter:

1. **Context window.** `prompt_tokens + completion_tokens` must fit the model's maximum. Everything competes for it: system prompt, history, retrieved documents, and the answer.
2. **Output cap.** `max_tokens` (or `max_completion_tokens`) bounds the completion. If the answer needs more, you get `finish_reason: "length"` and a truncated reply.

**Counting.** The API's own count endpoint is exact for a given request because it includes the formatting tokens for roles and message boundaries, which local tokenization misses ([OpenAI token counting](https://platform.openai.com/docs/guides/token-counting)). Local tokenizers such as [tiktoken](https://github.com/openai/tiktoken) are fine for estimates and for splitting text before you send it.

**Cost.** For each model there is a price per million input tokens and a price per million output tokens (output is usually several times more expensive). So:

`cost = input_tokens × input_rate / 1,000,000 + output_tokens × output_rate / 1,000,000`

If input costs $2 per 1M tokens, 1,000 tokens cost $0.002. A 908-token call is fractions of a cent, but a chat that resends a 10,000-token history on every turn is not.

## The sampling knobs

A model outputs a probability for every next token; decoding picks one. The knobs steer that choice:

- **temperature** flattens or sharpens the distribution. Low temperature is more repeatable and conservative; high is more varied and more prone to drift.
- **top_p** (nucleus sampling) restricts choices to the smallest set of tokens whose probabilities sum to `p`.
- **max_tokens** caps output length.
- **seed** (where supported) makes output more repeatable, but it is best effort: the response's `system_fingerprint` changes when the backend changes, and that can change results.

Providers generally recommend tuning temperature *or* top_p, not both. Most important: **temperature 0 is not a determinism guarantee.** Floating-point math, batching and backend changes can still produce different text. If you need exact reproducibility, cache the response, do not re-ask.

## Streaming

With `stream: true`, the same request returns a `text/event-stream` (SSE) instead of one JSON body. Each event carries a chunk with `choices[0].delta.content`; you append the deltas and stop at the provider's sentinel (OpenAI sends `data: [DONE]`). For Chat Completions, usage arrives only if you pass `stream_options: {"include_usage": true}`, and then in the final chunk.

Streaming improves **time to first token**, which is what users feel, but not total latency or cost. It also changes your error handling: a failure can happen mid-stream after you have already shown text, so you need a way to mark a partial answer and a retry path that does not duplicate output. Anthropic's Messages API streams typed events instead of raw deltas (`message_start`, `content_block_delta`, `message_stop`, ...), but the idea is identical ([Anthropic streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)).

<figure class="dg">
<svg viewBox="0 0 460 180" role="img" aria-label="Streaming timeline: without streaming nothing appears until the end; with streaming the first token arrives early and the rest follow as chunks, while total time stays the same.">
<text class="h" x="20" y="26">Streaming changes when, not how long</text>
<text class="s mono" x="20" y="68">stream=false</text>
<rect class="bxa" x="130" y="50" width="300" height="26" rx="6"/>
<text class="s" x="280" y="68" text-anchor="middle">one response at the end</text>
<text class="s mono" x="20" y="124">stream=true</text>
<rect class="bxa" x="130" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="160" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="190" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="220" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="250" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="280" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="310" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="340" y="106" width="24" height="26" rx="4"/>
<rect class="bx" x="370" y="106" width="60" height="26" rx="4"/>
<text class="s m" x="400" y="124" text-anchor="middle">done</text>
<path class="la" d="M130,138 V146 H154 V138"/>
<text class="s m" x="142" y="162" text-anchor="middle">first token</text>
</svg>
<figcaption>Streaming cuts time to first token; the full answer still takes the same total time.</figcaption>
</figure>

## Failure is normal

APIs fail routinely, and a good first integration handles it before it handles success. The status code tells you what to do:

| Status | Meaning | Action |
| --- | --- | --- |
| 400 | malformed request, context too long | fix the request; never retry |
| 401 / 403 | bad or missing key, no access | fix credentials; never retry |
| 404 | wrong model id or route | fix configuration; never retry |
| 408 | request timeout | retry |
| 409 | conflict | retry |
| 429 | rate limit or quota | wait `Retry-After`, then retry |
| 500 / 502 / 503 | server error, overloaded | retry with backoff |
| network error | connection reset, DNS, TLS | retry with backoff |

Rules that keep retries from making things worse:

- **Retry only what can succeed later.** A 400 is a bug in your code; retrying it just burns money and time.
- **Exponential backoff with jitter.** Wait 1s, 2s, 4s... plus randomness, or all clients retry in lockstep and re-create the outage ([AWS: exponential backoff and jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)).
- **Honor `Retry-After`.** 429 is defined in [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585) and may carry it. The OpenAI Python SDK honors `retry-after` and `retry-after-ms`, defaults to 2 retries, and defaults to a 10-minute timeout; set your own shorter values.
- **Cap attempts and set a deadline.** Three tries with a 30-second timeout beats an infinite loop.
- **Think about idempotency.** A timeout does not mean the server did nothing. For generation you may pay twice; for tool-calling or writes, a retry can duplicate a side effect. Use an `Idempotency-Key` where the API supports it ([Stripe](https://docs.stripe.com/api/idempotent_requests), [IETF draft](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/)).
- **Log the request id** from the response (or the `x-request-id` header) so support can trace a failure.

## Keys, limits and logs

The key is a password with a bill attached:

- Load it from the environment or a secret manager, never from source code or a notebook cell you might commit ([12-Factor config](https://12factor.net/config), [OWASP secrets management](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html)).
- Never ship it to a browser, mobile app, or any client the user controls.
- One key per person and per service, with spend limits set at the provider; rotate on a schedule and immediately after any leak ([OpenAI key safety](https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety)).
- Log metadata (model, latency, token counts, status, request id), not full prompts or answers by default; they often contain personal data. If you must log them, redact and set a retention period.

## Portability: one idea, several shapes

The OpenAI Chat Completions shape became the lingua franca. vLLM's server exposes the same `/v1/chat/completions` route, so pointing `base_url` at `http://localhost:8000/v1` and using any non-empty key moves AskAcme from a hosted model to a local one with almost no code change ([vLLM online serving](https://docs.vllm.ai/en/latest/serving/online_serving/)).

Anthropic's Messages API is the main different shape, and it maps one to one:

- endpoint `POST /v1/messages`, auth via `x-api-key` plus `anthropic-version`;
- `system` is a top-level parameter, not a message role;
- `max_tokens` is required;
- the reply is a list of content blocks (`content[0].text`), with `stop_reason`;
- usage is `input_tokens` / `output_tokens` ([Anthropic Messages](https://platform.claude.com/docs/en/api/messages), [errors](https://platform.claude.com/docs/en/api/errors)).

<figure class="dg">
<svg viewBox="0 0 460 270" role="img" aria-label="Mapping between the OpenAI chat completions shape and the Anthropic messages shape: system message becomes a top-level system parameter, max tokens becomes required, choices become content blocks, prompt tokens become input tokens.">
<defs><marker id="r490d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">Same ideas, different field names</text>
<rect class="bxa" x="20" y="40" width="190" height="34" rx="6"/>
<text class="s" x="115" y="62" text-anchor="middle">OpenAI chat</text>
<rect class="bxa" x="250" y="40" width="190" height="34" rx="6"/>
<text class="s" x="345" y="62" text-anchor="middle">Anthropic messages</text>
<rect class="bx" x="20" y="96" width="190" height="28" rx="6"/>
<text class="s mono" x="32" y="114">system message</text>
<path class="la" d="M210,110 H250" marker-end="url(#r490d)"/>
<rect class="bx" x="250" y="96" width="190" height="28" rx="6"/>
<text class="s mono" x="262" y="114">system parameter</text>
<rect class="bx" x="20" y="136" width="190" height="28" rx="6"/>
<text class="s mono" x="32" y="154">max_tokens optional</text>
<path class="la" d="M210,150 H250" marker-end="url(#r490d)"/>
<rect class="bx" x="250" y="136" width="190" height="28" rx="6"/>
<text class="s mono" x="262" y="154">max_tokens required</text>
<rect class="bx" x="20" y="176" width="190" height="28" rx="6"/>
<text class="s mono" x="32" y="194">choices[0].message</text>
<path class="la" d="M210,190 H250" marker-end="url(#r490d)"/>
<rect class="bx" x="250" y="176" width="190" height="28" rx="6"/>
<text class="s mono" x="262" y="194">content[] blocks</text>
<rect class="bx" x="20" y="216" width="190" height="28" rx="6"/>
<text class="s mono" x="32" y="234">usage.prompt_tokens</text>
<path class="la" d="M210,230 H250" marker-end="url(#r490d)"/>
<rect class="bx" x="250" y="216" width="190" height="28" rx="6"/>
<text class="s mono" x="262" y="234">usage.input_tokens</text>
</svg>
<figcaption>The concepts map one to one; only the names and the nesting change.</figcaption>
</figure>

## AskAcme v0, in full

The first version is one function, one system message, one question:

```python
import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYSTEM = (
    "You are AskAcme, Acme Corp's internal assistant. "
    "Answer in at most three sentences. If you are unsure, say so."
)

def ask(question: str) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        return choice.message.content + " [truncated]"
    return choice.message.content
```

What this already gets right: the key comes from the environment, the system prompt is separated from the variable question, the output is capped, the truncated case is handled, and every call is one stateless request.

What it gets wrong is the point of the next topic. Ask it "How many PTO days do I get?" and it produces a confident, plausible answer that is not Acme's policy. The model has never seen Acme's handbook, and a system message cannot add knowledge it does not have. That is a **grounding** problem, not a prompt-wording problem: the fix is to retrieve the real documents and put them in the context (topic 491, RAG).

## A checklist before you ship a call

- Key in the environment or a secret manager; spend limit and rotation in place.
- `base_url` and model id are configuration, not hard-coded in three places.
- Whole history resent for multi-turn; old turns trimmed on purpose.
- `max_tokens` set; `finish_reason` checked.
- Timeout, at most a few retries, backoff with jitter, `Retry-After` honored.
- 4xx errors surfaced as bugs, not retried.
- `usage` recorded per call; cost per feature is visible.
- Streaming only where time to first token matters, with partial-output handling.
- Logs hold metadata and request ids, not raw personal content.
- Provider-specific fields isolated behind one small adapter.

## Sources

- OpenAI Chat Completions reference: https://platform.openai.com/docs/api-reference/chat/create
- OpenAI text generation guide: https://platform.openai.com/docs/guides/text
- OpenAI token counting: https://platform.openai.com/docs/guides/token-counting
- OpenAI rate limits: https://platform.openai.com/docs/guides/rate-limits
- OpenAI error codes: https://platform.openai.com/docs/guides/error-codes
- OpenAI streaming: https://platform.openai.com/docs/guides/streaming-responses
- OpenAI production best practices: https://platform.openai.com/docs/guides/production-best-practices
- OpenAI API key safety: https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety
- OpenAI Python SDK: https://github.com/openai/openai-python
- tiktoken: https://github.com/openai/tiktoken
- Anthropic Messages API: https://platform.claude.com/docs/en/api/messages
- Anthropic errors: https://platform.claude.com/docs/en/api/errors
- Anthropic streaming: https://platform.claude.com/docs/en/build-with-claude/streaming
- vLLM online serving: https://docs.vllm.ai/en/latest/serving/online_serving/
- Hugging Face chat templating: https://huggingface.co/docs/transformers/chat_templating
- RFC 6750 (Bearer tokens): https://www.rfc-editor.org/rfc/rfc6750
- RFC 6585 (429): https://www.rfc-editor.org/rfc/rfc6585
- AWS exponential backoff and jitter: https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
- Stripe idempotent requests: https://docs.stripe.com/api/idempotent_requests
- IETF Idempotency-Key draft: https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/
- MDN server-sent events: https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events
- OWASP secrets management: https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html
- The Twelve-Factor App, config: https://12factor.net/config
