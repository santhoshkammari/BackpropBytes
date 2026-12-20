# 396 — Computer-use and browser agents

**Part:** 10 Agents > Frontier — Agentic AI > Computer-use and browser agents
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## What it is

A computer-use agent is an LLM that operates a computer the way a person does: it looks at a screen, decides where to click or what to type, performs the action, looks again, and repeats until the task is finished. A browser agent is the same idea scoped to a web browser. The interface is the GUI itself, so the agent can drive software that has no API: a legacy desktop app, a bank portal, a spreadsheet, an internal tool.

This is the difference from a tool-calling agent. A tool agent calls functions that were written for it. A computer-use agent gets pixels and a keyboard, and must discover what is clickable, what it means, and what changed after it acted. That makes perception and grounding the core problems, and it makes safety much harder: the agent acts with the user's session, on content the user did not write.

## The loop

Every agent in this family runs the same loop:

1. **Observe** the environment: screenshot, DOM/accessibility tree, URL, terminal output, and the history of past steps.
2. **Decide** the next step: plan in words, then choose one action.
3. **Ground** the action: turn "click Book now" into an element id or a pixel coordinate.
4. **Act** in the environment: click, type, press a key, scroll, or run a shell command.
5. **Check** the new state. Repeat until the task check passes or a step cap is hit.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The agent loop: the environment shows a state, the agent observes it as a screenshot and accessibility tree, the model plans and grounds an action, the action runs in the environment, and the loop repeats until the task check passes or the step cap is hit.">
<defs><marker id="r396a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="24" text-anchor="middle">Task: book the cheapest tour</text>
<rect class="bxa" x="40" y="50" width="160" height="70" rx="6"/>
<text class="h" x="120" y="74" text-anchor="middle">1 Observe</text>
<text class="s" x="120" y="94" text-anchor="middle">screenshot + a11y tree</text>
<text class="s m" x="120" y="110" text-anchor="middle">URL, tab, history</text>
<rect class="bxa" x="280" y="50" width="160" height="70" rx="6"/>
<text class="h" x="360" y="74" text-anchor="middle">2 Decide</text>
<text class="s" x="360" y="94" text-anchor="middle">plan, then ground</text>
<text class="s m" x="360" y="110" text-anchor="middle">"click Book now"</text>
<rect class="bxa" x="280" y="180" width="160" height="70" rx="6"/>
<text class="h" x="360" y="204" text-anchor="middle">3 Act</text>
<text class="s" x="360" y="224" text-anchor="middle">click, type, key, scroll</text>
<text class="s m" x="360" y="240" text-anchor="middle">one action per step</text>
<rect class="bxa" x="40" y="180" width="160" height="70" rx="6"/>
<text class="h" x="120" y="204" text-anchor="middle">4 Environment</text>
<text class="s" x="120" y="224" text-anchor="middle">browser or desktop</text>
<text class="s m" x="120" y="240" text-anchor="middle">the real page changes</text>
<path class="ln" d="M120,180 V120" marker-end="url(#r396a)"/>
<path class="ln" d="M200,85 H280" marker-end="url(#r396a)"/>
<path class="ln" d="M360,120 V180" marker-end="url(#r396a)"/>
<path class="ln" d="M280,215 H200" marker-end="url(#r396a)"/>
<text class="s m" x="240" y="76" text-anchor="middle">prompt</text>
<text class="s m" x="372" y="154">tool call</text>
<text class="s m" x="240" y="207" text-anchor="middle">result</text>
<text class="s m" x="132" y="154">new state</text>
<text class="s ok" x="240" y="280" text-anchor="middle">stop when the task check passes, or at the step cap</text>
</svg>
<figcaption>One turn = one action. The model sees the latest observation plus a short history, never the whole task at once.</figcaption>
</figure>

This is the ReAct pattern (reason, act, observe) with a GUI as the tool. The formal version is a gym-style environment: state, observation, action space, and a task set. BrowserGym writes it exactly that way for the web (https://arxiv.org/abs/2412.05467), and OSWorld does it for a whole desktop (https://arxiv.org/abs/2404.07972).

Two properties matter more than the loop itself:

- **The observation is a choice, not a given.** The same page can arrive as pixels, HTML, an accessibility tree, or a mix.
- **One action per turn.** Long tasks become hundreds of turns, so every error compounds.

## Perception: pixels, DOM, accessibility tree

There are three ways to show a page to a model, and each trades size for precision.

**Screenshot (pixels).** This is what a human sees: layout, color, what is actually visible. It is compact (one image) and universal (same format for a web page, a spreadsheet, or a phone). The cost is that the model must read text from the image and locate targets visually, which is exactly the grounding problem. Resolution matters: small text becomes unreadable, so production setups often render at a fixed size such as 1024×768 and scale coordinates back.

**DOM / HTML.** This is exact and complete: every element, its text, its attributes, its handlers. It is also enormous and noisy. BrowserGym's authors note that most modern LLMs can take more than 100,000 tokens, yet the accessibility tree can still be larger than 100,000 tokens, with the raw HTML/DOM counting more than 1,000,000 tokens (https://arxiv.org/abs/2412.05467). Hidden elements, tracking attributes, and generated class names add noise on top of size.

**Accessibility tree.** The browser's own semantic view: roles, names, states, and structure (`button "Upvote"`, `textbox "Search"`). It is much smaller than raw HTML and much more meaningful, which is why BrowserGym exposes both the raw DOM and the AXTree and is built on Playwright/Chrome DevTools. It is still not small: complex pages push it past 100k tokens. Playwright now documents it directly as "aria snapshots": a YAML rendering of the tree that is stable and far cheaper to feed to an LLM than HTML (https://playwright.dev/docs/aria-snapshots).

**Hybrid.** In practice, the good harnesses send a screenshot plus a pruned tree whose elements carry stable ids. BrowserGym injects a unique `bid` attribute into the DOM and the AXTree so the model can say `click(bid)` instead of guessing coordinates (https://arxiv.org/abs/2412.05467). Anthropic's browser-use tool prefers accessibility refs (`ref_N`) when the tree is usable and falls back to viewport coordinates otherwise. Set-of-Mark does the visual version: draw numbered marks over candidate regions on the screenshot, then let the model answer with a number (https://arxiv.org/abs/2310.11441).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three ways to see a page: a screenshot of pixels, the raw DOM with more than a million tokens, and the accessibility tree with more than a hundred thousand tokens. A pruning step keeps the useful elements, labels them with ids, and sends a small context to the model.">
<defs><marker id="r396b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What the model sees</text>
<rect class="bx" x="20" y="40" width="150" height="54" rx="6"/>
<text class="s" x="95" y="62" text-anchor="middle">Screenshot</text>
<text class="s m" x="95" y="80" text-anchor="middle">what a human sees</text>
<rect class="bx" x="20" y="110" width="150" height="54" rx="6"/>
<text class="s" x="95" y="132" text-anchor="middle">DOM / HTML</text>
<text class="s wa" x="95" y="150" text-anchor="middle">&gt; 1M tokens</text>
<rect class="bx" x="20" y="180" width="150" height="54" rx="6"/>
<text class="s" x="95" y="202" text-anchor="middle">Accessibility tree</text>
<text class="s wa" x="95" y="220" text-anchor="middle">&gt; 100k tokens</text>
<rect class="bxa" x="205" y="95" width="110" height="84" rx="6"/>
<text class="s" x="260" y="118" text-anchor="middle">prune</text>
<text class="s" x="260" y="136" text-anchor="middle">keep top-k</text>
<text class="s" x="260" y="154" text-anchor="middle">label ids</text>
<rect class="bxo" x="350" y="95" width="110" height="84" rx="6"/>
<text class="s" x="405" y="118" text-anchor="middle">context</text>
<text class="s" x="405" y="136" text-anchor="middle">1 image +</text>
<text class="s" x="405" y="154" text-anchor="middle">few k tokens</text>
<path class="ln" d="M170,67 H260 V95" marker-end="url(#r396b)"/>
<path class="ln" d="M170,137 H205" marker-end="url(#r396b)"/>
<path class="ln" d="M170,207 H230 V179" marker-end="url(#r396b)"/>
<path class="ln" d="M315,137 H350" marker-end="url(#r396b)"/>
<text class="s m" x="240" y="284" text-anchor="middle">the screenshot is cheap; the raw page is not</text>
</svg>
<figcaption>Pixels are compact but need grounding; the DOM and tree are exact but huge, so a pruning step turns them into a short list of labelled elements.</figcaption>
</figure>

The evidence says perception is not a detail. On OSWorld, the paper compares pure-screenshot, pure-accessibility-tree, screenshot + tree, and Set-of-Marks baselines; pure-screenshot GPT-4V was around 5%, and the best 2024 agent reached 12.24% against 72.36% for humans (https://arxiv.org/abs/2404.07972). On VisualWebArena, the best VLM agent reached 16.4% against 88.7% for humans (https://arxiv.org/abs/2401.13649). Same story on the web: WebArena's best GPT-4 agent reached 14.41% against 78.24% for humans (https://arxiv.org/abs/2307.13854).

## Action space

Action spaces come in three levels, and the choice shapes everything else.

| Level | Examples | Used by |
| --- | --- | --- |
| Raw input | `click(x, y)`, `type(text)`, `key("ctrl+c")`, `scroll(dy)`, shell commands | OSWorld (`pyautogui`), Anthropic computer-use tool, Gemini computer use |
| Element | `click(bid)`, `fill(bid, text)`, `select_option(bid, option)`, `hover(bid)` | BrowserGym on Playwright |
| Script | raw Python, Playwright code | BrowserGym's base action space, agent frameworks |

**Raw input** is universal: the same action set drives a browser, a terminal, or a phone. It is also the hardest to learn, because the model must output exact coordinates. Anthropic's computer-use tool uses coordinates in screenshot pixels and recommends a 1024×768 (XGA) display, scaling images down for the model and coordinates back up for the environment (https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool). Gemini's computer-use tool uses normalized coordinates on a 1000×1000 grid, so the same output works at any screen size (https://ai.google.dev/gemini-api/docs/computer-use).

**Element-level** actions remove the coordinate problem: the page is parsed, elements get ids, and the model picks an id. BrowserGym's default action set is exactly this (`click(bid, button)`, `fill(bid, text)`, `select_option(bid, option)`, plus scrolling, tabs, navigation, and keyboard). The catch is that ids exist only after a parse, and they go stale as soon as the page changes.

**Script** is the most powerful and the most dangerous. BrowserGym's base action space is raw executable Python; an `action_mapping` function is the control point that restricts it to a safe list (https://arxiv.org/abs/2412.05467). Any harness that lets a model run arbitrary code in the browser is one prompt injection away from running the attacker's code too.

## Grounding

Grounding is the step from a phrase ("the cheapest tour's Book button") to a target (an element id or a pixel). It is the bottleneck of the whole field, and there are four families of solutions:

1. **Candidate generation + ranking.** Mind2Web took the HTML of a page, used a small DeBERTa model (86M parameters) to rank elements, kept the top 50 candidates, and let a larger LLM choose among them (https://arxiv.org/abs/2306.06070). The lesson: do not give the LLM the whole page; give it a shortlist.
2. **Visual marks.** Set-of-Mark draws numbered boxes over regions and asks the model to answer with a number (https://arxiv.org/abs/2310.11441). It turns a coordinate regression into a multiple-choice question.
3. **Screen parsing.** OmniParser detects icons and interactive regions in a screenshot and captions them, producing a structured element list from pixels alone (https://arxiv.org/abs/2408.00203).
4. **End-to-end models.** SeeClick trains GUI grounding directly (https://arxiv.org/abs/2401.10935), and UI-TARS trains one native model for perception, grounding, and action (https://arxiv.org/abs/2501.12326).

SeeAct made the key diagnosis: GPT-4V often chooses the right action when the right element is already identified, so the failure is largely "where", not "what" (https://arxiv.org/abs/2401.01614). That is why every strong harness spends its engineering on element extraction, pruning, and labelling.

## Memory and history

A GUI agent has a tiny working memory unless the harness builds one. Each step adds a screenshot and an action, and a 100-step task would blow any context budget with images alone.

Common recipe:

- **Clip observations, keep reasoning.** WebVoyager keeps only the three most recent observations but the full history of thoughts and actions (https://arxiv.org/abs/2401.13919).
- **Keep recent turns, summarize the rest.** OSWorld's baselines keep a short observation/action history; ablations found that more text history helps while more screenshot history does not.
- **Write notes.** A scratchpad of facts ("logged in as X", "item in cart: 2") survives context clipping better than raw pixels.
- **Track subgoals.** Long tasks succeed when the agent checks off steps, not when it improvises from the last screen.

## Benchmarks

The benchmarks split by environment, and each has a different failure mode.

**Web, self-hosted:**

- **WebArena**: 812 tasks from 241 templates on self-hosted clones of four common web apps (e-commerce, forum, GitLab, CMS). The best GPT-4 agent scored 14.41%, humans 78.24% (https://arxiv.org/abs/2307.13854).
- **VisualWebArena**: 910 visually grounded tasks; best VLM 16.4%, humans 88.7% (https://arxiv.org/abs/2401.13649).
- **WorkArena**: 33 ServiceNow knowledge-work tasks, built on BrowserGym (https://arxiv.org/abs/2403.07718).
- **WebLINX**: 100k interactions from 2,300 expert demonstrations of conversational web navigation (https://arxiv.org/abs/2402.05930).

**Web, live:**

- **WebVoyager**: 643 tasks on 15 live websites. WebVoyager scored 59.1%, judged by GPT-4V, whose verdict agrees with humans 85.3% of the time (https://arxiv.org/abs/2401.13919). Live sites drift, so numbers age.

**Offline / replay:**

- **Mind2Web**: 2,000+ tasks over 137 websites in 31 domains, scored offline on element accuracy, step success, and task success (https://arxiv.org/abs/2306.06070). Cheap and reproducible, but it never checks that the real site changed.

**Desktop / OS:**

- **OSWorld**: 369 tasks across real web and desktop apps, file I/O, and multi-app workflows, with 134 unique execution-based evaluation functions. Best 2024 agent 12.24%, humans 72.36% (https://arxiv.org/abs/2404.07972).
- **OSWorld 2.0** (2026): 108 long-horizon tasks on 31 self-hosted sites. 69.6% of tasks need more than an hour of human work (median about 1.6 hours), and the average task takes more than 250 agent steps. Best binary success 20.6% at 500 steps (Claude Opus 4.8 with max thinking, 54.8% partial), GPT-5.5 around 14% (https://osworld-v2.xlang.ai/).
- **WindowsAgentArena**: 150+ Windows tasks; Navi scored 19.5% against 74.5% for humans, and a full eval takes about 20 minutes on parallel Azure VMs (https://arxiv.org/abs/2409.08264).
- **AndroidWorld**: 116 tasks across 20 apps with randomized parameters; the best agent at release was about 30.6% (https://arxiv.org/abs/2405.14573).

**Work:**

- **TheAgentCompany**: a simulated software company. The best agent fully resolved about 30% of tasks autonomously (https://arxiv.org/abs/2412.14161).

**Harness:**

- **BrowserGym**: not a benchmark itself but the gym that unifies WebArena, WorkArena, MiniWoB++, WebLINX and others under one observation/action API (https://arxiv.org/abs/2412.05467).

Three evaluation styles, with different trust levels:

- **Offline action matching** (Mind2Web): cheap, deterministic, but a proxy for success.
- **Execution-based checks** (OSWorld's 134 functions): the strongest signal, because they inspect the final state (files, app state, URLs). They are also brittle to environment changes.
- **LLM judges** (WebVoyager): needed for open-ended tasks, but 85.3% agreement means roughly one verdict in seven differs from a human.

The human baselines are the important number. Every benchmark above shows agents far below people, and the gap grows with horizon length: OSWorld 2.0's tasks are hours of human work, and the best agent solves one in five.

## Safety

Browser agents combine three dangerous properties, which Simon Willison named the **lethal trifecta** (https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/):

1. access to private data (the user's session, files, inbox),
2. exposure to untrusted content (any web page, email, or document can carry instructions),
3. the ability to communicate externally (send an email, submit a form, open a URL with data attached).

With all three, an attacker can hide instructions in a page and have the agent exfiltrate the user's data. The instruction does not look like a command to the user; it looks like page text to the model.

The measured numbers are sobering. Anthropic's browser-use research reports a Claude in Chrome pilot over 123 cases in 29 scenarios: without mitigations, 23.6% of prompt-injection attempts succeeded; with mitigations, 11.2%. On a browser-specific challenge set, the success rate went from 35.7% to 0%. With improved safeguards, Best-of-N attack success rates were 2.0% for Sonnet 4, 1.9% for Sonnet 4.5, 2.4% for Haiku 4.5 and 1.4% for Opus 4.5, down from 13.8%, 13.8%, 12.0% and 8.0% for the models alone. Anthropic's conclusion is explicit: no browser agent is immune, and guardrails reduce but do not eliminate the risk (https://www.anthropic.com/research/prompt-injection-defenses).

Defenses stack in layers:

- **Confinement**: run the agent in a VM or container with minimal privileges, a domain allowlist, and no host filesystem. Anthropic's reference implementation runs Ubuntu in Docker with Xvfb, a window manager, Firefox and LibreOffice, exposed through a web UI and VNC; it is a sandbox, not the user's machine (https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo).
- **Human confirmation** before consequential actions: purchases, sends, deletes, logins. Gemini's computer-use tool returns a `safety_decision` (`require_confirmation`) that the client must honor, and has a per-step safety service plus opt-in prompt-injection scanning of screenshots (https://ai.google.dev/gemini-api/docs/computer-use).
- **Takeover** for credentials, payment, and CAPTCHA. Operator shipped a takeover mode plus user confirmations, watch mode on sensitive sites, and a monitor model (https://openai.com/index/introducing-operator/). Atlas's agent mode can't run code in the browser, download files, or install extensions, and pauses on sensitive sites (https://openai.com/index/introducing-chatgpt-atlas/).
- **Least privilege and logging**: separate browser profiles, no stored secrets in context, every action logged, and a kill switch.
- **Evaluation**: AgentDojo is the benchmark for injection attacks and defenses on tool-using agents (https://arxiv.org/abs/2406.13352), and browser-agent security evals are following the same shape.

The practical rule for users: treat the agent as an untrusted user with your session, not as you. The practical rule for builders: never put page content in the instruction channel, and require confirmation for state-changing actions.

## Building one

A minimal browser agent is small; the harness around it is where the work is.

```python
for step in range(max_steps):
    obs = env.observe()                         # screenshot + pruned a11y tree
    reply = model(messages, tools=[computer])    # plan and ground in one call
    act = reply.tool_call                        # click(bid=12) or click(x, y)
    env.execute(act)                            # Playwright / pyautogui
    messages += [obs, act, env.result()]         # clip old observations
    if env.task_done():                         # check state, not the model's word
        break
```

Practical notes:

- **Pick the observation first.** A pruned accessibility tree with ids plus a screenshot covers most cases; add OCR or a screen parser when the tree is empty (canvas, games, remote desktops).
- **Fix a resolution.** 1024×768 is the common default for computer use; if you scale the image, scale the returned coordinates back.
- **Re-snapshot after every action.** Element refs are scoped to a snapshot and go stale after navigation or even a DOM update.
- **Wait for the page.** Clicking before the network settles produces actions on the old screen.
- **Bound the run.** Max steps, max time, and a task check that reads real state.
- **Evaluate honestly.** Run a public benchmark (WebArena or OSWorld) before believing a demo, and prefer execution-based checks over the agent's own "done".

## Products and frameworks (2024–2026)

- **Anthropic**: computer-use tool (beta, October 2024) with a Docker reference implementation; a browser-use tool; Claude in Chrome.
- **OpenAI**: Operator with the Computer-Using Agent model (January 2025), which reported 38.1% on OSWorld, 58.1% on WebArena and 87.0% on WebVoyager at launch (https://openai.com/index/computer-using-agent/); folded into ChatGPT agent (July 2025); ChatGPT Atlas browser (October 2025).
- **Google**: Gemini computer use, with normalized 1000×1000 coordinates and a safety service (https://ai.google.dev/gemini-api/docs/computer-use).
- **Open source**: BrowserGym (harness), Browser Use (agent library), Playwright (automation), OmniParser (screen parsing), UI-TARS (end-to-end model), Agent S (agent framework).

## Open problems

- **Long-horizon reliability.** Success falls sharply with step count; recovery from one wrong click is weak.
- **Grounding on dense UIs.** Small icons, canvas apps, and custom widgets defeat tree-based approaches.
- **Context management.** Pages are bigger than budgets; deciding what to keep is an open design question.
- **Cost and latency.** One model call per step, hundreds of steps, each with an image.
- **Evaluation.** Judges disagree, live sites drift, and self-hosted benchmarks can be overfit.
- **Safety.** Prompt injection is unsolved; permissions, confirmations, and sandboxing are mitigations, not proofs.
- **Generalization.** A harness tuned for a browser does not automatically work on a phone or a desktop app.

## Sources

- WebArena: https://arxiv.org/abs/2307.13854
- VisualWebArena: https://arxiv.org/abs/2401.13649
- Mind2Web: https://arxiv.org/abs/2306.06070
- WebVoyager: https://arxiv.org/abs/2401.13919
- WebLINX: https://arxiv.org/abs/2402.05930
- SeeAct: https://arxiv.org/abs/2401.01614
- Set-of-Mark: https://arxiv.org/abs/2310.11441
- SeeClick: https://arxiv.org/abs/2401.10935
- OmniParser: https://arxiv.org/abs/2408.00203
- UI-TARS: https://arxiv.org/abs/2501.12326
- Agent S: https://arxiv.org/abs/2410.08164
- OSWorld: https://arxiv.org/abs/2404.07972
- OSWorld 2.0: https://osworld-v2.xlang.ai/
- AndroidWorld: https://arxiv.org/abs/2405.14573
- WindowsAgentArena: https://arxiv.org/abs/2409.08264
- TheAgentCompany: https://arxiv.org/abs/2412.14161
- WorkArena: https://arxiv.org/abs/2403.07718
- BrowserGym: https://arxiv.org/abs/2412.05467
- AgentDojo: https://arxiv.org/abs/2406.13352
- GUI agents survey: https://arxiv.org/abs/2411.18279
- Anthropic computer use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool
- Anthropic browser use: https://platform.claude.com/docs/en/agents-and-tools/tool-use/browser-use-tool
- Anthropic computer-use demo: https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo
- Anthropic prompt-injection research: https://www.anthropic.com/research/prompt-injection-defenses
- OpenAI Operator: https://openai.com/index/introducing-operator/
- OpenAI CUA: https://openai.com/index/computer-using-agent/
- ChatGPT Atlas: https://openai.com/index/introducing-chatgpt-atlas/
- Gemini computer use: https://ai.google.dev/gemini-api/docs/computer-use
- Playwright aria snapshots: https://playwright.dev/docs/aria-snapshots
- Browser Use: https://github.com/browser-use/browser-use
- The lethal trifecta: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
