# 396 — Computer-use agents

**Part:** 10 Agents > Frontier — Agentic AI
**Status:** done
**Started:** 2026-12-20
**Method:** Primary sources first: Anthropic computer-use docs and quickstart code, model and safety posts, benchmark papers and sites.

## The idea

A computer-use agent (CUA) drives a computer the way a person does: it looks at a screenshot, decides what to do, moves the mouse or presses keys, and looks again. There is no app API and no DOM to read. The screen is the interface, and pixels in / actions out is the whole protocol.

That is both the promise and the cost. It works on any program that renders pixels, including the long tail of old internal tools, but every step pays for an image, and a single task can take dozens of steps. The interesting engineering is therefore about three things: a reliable action space, a loop that manages its own context, and grounding (knowing exactly where on the screen something is).

## The loop

Every CUA, from the Anthropic reference implementation to OpenAI's CUA and Gemini's computer use, runs the same cycle:

1. **Observe.** Capture a screenshot of the display.
2. **Reason.** The model reads the screenshot plus the task plus the recent history.
3. **Act.** The model emits one or more tool calls: click at (x, y), type text, press a key, scroll, wait.
4. **Execute.** The client (the agent's own code, not the model) performs the action on the real machine.
5. **Feed back.** The results return as tool results, usually with a fresh screenshot, and the loop repeats until the model stops calling tools.

The model never touches the machine. It only decides. The client owns execution, which is exactly where the sandbox and the permission checks live.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="The computer use loop: the model decides, the client executes on a sandboxed desktop, the screenshot returns as a tool result, and the cycle repeats.">
<defs><marker id="t396r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="18" width="160" height="44" rx="6"/>
<text x="230" y="45" text-anchor="middle">Model (decides)</text>
<rect class="bx" x="150" y="104" width="160" height="44" rx="6"/>
<text x="230" y="131" text-anchor="middle">Client (executes)</text>
<rect class="bx" x="150" y="190" width="160" height="44" rx="6"/>
<text x="230" y="217" text-anchor="middle">Sandboxed desktop</text>
<path class="la" d="M230,62 V100" marker-end="url(#t396r1a)"/>
<text class="s ac" x="240" y="86">tool calls</text>
<path class="ln" d="M230,148 V186" marker-end="url(#t396r1a)"/>
<text class="s m" x="240" y="172">click, type, key</text>
<path class="ln" d="M150,212 H60 V40 H146" marker-end="url(#t396r1a)"/>
<text class="s m" x="12" y="130" transform="rotate(-90 12 130)">screenshot + result</text>
</svg>
<figcaption>The model only chooses actions; the client runs them and sends the screenshot back. The loop ends when the model returns no tool call.</figcaption>
</figure>

## The Anthropic reference implementation

The reference implementation is `computer-use-demo` in the `anthropics/claude-quickstarts` repo (https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo). It is the smallest complete CUA: a container with a desktop, a tool implementation layer, and the sampling loop that talks to Claude.

### What runs inside

The Docker image starts from Ubuntu 22.04 and installs a full X11 desktop stack:

- **Xvfb**, a virtual X display (`DISPLAY=:1`), with **Mutter** as the window manager and **Tint2** as the panel.
- Userland apps: **Firefox ESR**, **LibreOffice**, xterm, gedit, galculator, pcmanfm, xpdf, xpaint.
- Automation tools: **xdotool** (synthetic input), **scrot** / ImageMagick (screenshots).
- **x11vnc** and **noVNC**, so a human can watch and take over the desktop in a browser.
- The Python app: **Streamlit** UI plus the agent loop.

Ports: 5900 for raw VNC, 8501 for the Streamlit app, 6080 for the noVNC web desktop, and 8080 for the combined interface. `WIDTH` and `HEIGHT` set the virtual screen size; the default is 1024x768.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Reference implementation architecture: the Streamlit UI and agent loop call the Claude API, the tool collection drives an X11 desktop made of Xvfb, Mutter, Tint2 and Firefox, and x11vnc plus noVNC expose that desktop to a human browser.">
<defs><marker id="t396r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="190" height="46" rx="6"/>
<text x="115" y="41" text-anchor="middle">Streamlit UI :8501</text>
<text class="s m" x="115" y="57" text-anchor="middle">chat, sidebar, settings</text>
<rect class="bxa" x="250" y="20" width="190" height="46" rx="6"/>
<text x="345" y="41" text-anchor="middle">Claude API</text>
<text class="s m" x="345" y="57" text-anchor="middle">messages + tool use</text>
<path class="la" d="M210,43 H246" marker-end="url(#t396r2a)"/>
<path class="ln" d="M250,55 H214" marker-end="url(#t396r2a)"/>
<rect class="bx" x="20" y="110" width="190" height="46" rx="6"/>
<text x="115" y="131" text-anchor="middle">Agent loop</text>
<text class="s m" x="115" y="147" text-anchor="middle">loop.py, one session</text>
<path class="ln" d="M115,66 V106" marker-end="url(#t396r2a)"/>
<rect class="bx" x="20" y="200" width="190" height="46" rx="6"/>
<text x="115" y="221" text-anchor="middle">Tool collection</text>
<text class="s m" x="115" y="237" text-anchor="middle">computer, bash, editor</text>
<path class="ln" d="M115,156 V196" marker-end="url(#t396r2a)"/>
<rect class="bxo" x="250" y="110" width="190" height="136" rx="6"/>
<text x="345" y="132" text-anchor="middle">X11 desktop</text>
<text class="s m" x="345" y="152" text-anchor="middle">Xvfb :1 + Mutter + Tint2</text>
<text class="s m" x="345" y="170" text-anchor="middle">Firefox ESR, LibreOffice</text>
<text class="s m" x="345" y="188" text-anchor="middle">xdotool + scrot</text>
<text class="s m" x="345" y="210" text-anchor="middle">x11vnc :5900</text>
<text class="s m" x="345" y="228" text-anchor="middle">noVNC :6080</text>
<path class="ln" d="M210,223 H246" marker-end="url(#t396r2a)"/>
<path class="ln dash" d="M345,246 V282 H52 V66" marker-end="url(#t396r2a)"/>
<text class="s m" x="160" y="296">human watches / takes over in a browser</text>
</svg>
<figcaption>Inside one container: UI, loop and tools on the left; the virtual desktop they drive on the right; VNC lets a person watch or intervene.</figcaption>
</figure>

### The agent loop

`computer_use_demo/loop.py` holds `sampling_loop`. It:

- builds a `ToolCollection` from the selected tool version,
- sends the conversation (system prompt, user messages, tool results) to the model,
- iterates over the returned `tool_use` blocks, executes each one through the tool collection, and appends a `tool_result` for each,
- repeats until the model returns no tool use.

The system prompt tells the model it is on an Ubuntu VM with a browser and a shell, that GUI apps need `DISPLAY=:1`, that it can chain several computer calls in one turn, and that it should take a screenshot to verify its work.

The loop is also where cost control happens. It injects prompt-caching breakpoints and prunes old screenshots (see "Context is the budget").

### The tools

The reference implementation exposes three kinds of tool:

- **Computer.** Screenshots and mouse/keyboard actions, backed by xdotool and scrot.
- **Bash.** A shell in the container.
- **Text editor.** Reading and writing files with a view/edit/create command set.

The computer tool has changed shape over time. The old versions were one tool named `computer` with an `action` parameter (`computer_20241022`, then `computer_20250124` adding scroll, hold_key, wait, triple_click, mouse down/up, then `computer_20251124` adding zoom). The current API version is a *toolset*, `computer_toolset_20260801`: one entry in `tools[]` whose members are separate tools the model calls by name (https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool). It has 17 members: `screenshot`, `zoom`, `left_click`, `right_click`, `middle_click`, `double_click`, `triple_click`, `left_click_drag`, `mouse_move`, `left_mouse_down`, `left_mouse_up`, `cursor_position`, `scroll`, `type`, `key`, `hold_key`, `wait`.

Two details of the toolset contract matter to anyone implementing it:

- Member calls carry `toolset_name: "computer"`, and the tool result must echo it back.
- Several member calls can arrive in one turn. They run in order, and if one fails the rest of the batch is answered with `is_error: true` and the text "Not executed: an earlier computer action in this turn failed."

### Screenshots and coordinates

Screenshots are the expensive part, so the demo never sends the raw display. `MAX_SCALING_TARGETS` in `tools/computer.py` defines three targets: XGA (1024x768), WXGA (1280x800) and FWXGA (1366x768). If the display is larger, the screenshot is resized down with ImageMagick; if it is smaller, it is padded. The model sees the scaled image and emits coordinates in *that* image's pixel space. The tool maps them back to the real display (`scale_coordinates`) and rejects coordinates outside the image.

<figure class="dg">
<svg viewBox="0 0 460 230" role="img" aria-label="Coordinate mapping: the real display at 1920 by 1080 is scaled down to 1024 by 768 for the model. A click at 512, 384 in the image maps back to 960, 540 on the display.">
<defs>
<marker id="t396r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="t396r3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
</defs>
<rect class="bx" x="26" y="46" width="180" height="112" rx="4"/>
<text x="116" y="36" text-anchor="middle">real display</text>
<text class="s m" x="116" y="104" text-anchor="middle">1920 x 1080</text>
<circle class="fa" cx="116" cy="120" r="4"/>
<text class="s m" x="126" y="125">(960, 540)</text>
<rect class="bxa" x="254" y="46" width="180" height="112" rx="4"/>
<text x="344" y="36" text-anchor="middle">image sent to model</text>
<text class="s m" x="344" y="104" text-anchor="middle">1024 x 768</text>
<circle class="fa" cx="344" cy="112" r="4"/>
<text class="s m" x="354" y="117">(512, 384)</text>
<path class="la" d="M210,80 H250" marker-end="url(#t396r3a)"/>
<text class="s ac" x="230" y="72" text-anchor="middle">scale down</text>
<path class="la" d="M250,132 H214" marker-end="url(#t396r3b)"/>
<text class="s ac" x="230" y="148" text-anchor="middle">map back</text>
<text class="s m" x="26" y="196">Model coordinates are always in the image it saw.</text>
<text class="s m" x="26" y="214">The tool multiplies back to display pixels before xdotool runs.</text>
</svg>
<figcaption>Downscaling cuts image tokens, but every click must be mapped back. Out-of-image coordinates are rejected, not clamped.</figcaption>
</figure>

Other tool details worth knowing: after an action the tool waits about 2 seconds (`_screenshot_delay`) before taking the next screenshot so the UI can settle; typing is sent in 50-character chunks with a 12 ms delay between keys; clicks map to xdotool buttons 1/2/3, with `--repeat` for double and triple click; scrolling uses wheel buttons 4-7.

### What the reference implementation is not

The README is explicit that the demo is deliberately minimal and weakly separated: the loop runs inside the same container as the controlled desktop, one session at a time. It is a teaching artifact, not a production harness. Anthropic points to a separate computer-use best-practices quickstart for the production concerns: explicit tool definitions, image sizing and pruning, prompt caching, server-side compaction, batched tool calls, a sandboxed shell and trajectory recording.

## The model

Anthropic's "Developing a computer use model" (https://www.anthropic.com/news/developing-computer-use, Oct 22 2024) explains how Claude 3.5 Sonnet learned it: it builds on tool use and multimodality, and the model literally looks at screenshots and counts pixels to place the cursor. Pixel counting was called out as critical: get the coordinates wrong and the rest does not matter.

Training used a few simple apps (a calculator, a text editor) with no internet. The model generalized to new apps surprisingly well and corrected its own mistakes after seeing the result of an action. The stated design philosophy was "make the model fit the tools" rather than building a tool per app.

The known limits are honest ones: it is slow and error-prone, dragging and zooming are hard, and screenshots are a flipbook, so short-lived events (a toast, a dropdown that closes) can be missed entirely.

On launch, Claude 3.5 Sonnet scored 14.9% on OSWorld screenshot-only, versus 7.8% for the next best system, and 22.0% when allowed more steps (https://www.anthropic.com/news/3-5-models-and-computer-use). A human scores about 72%.

## Grounding: the hard subproblem

Before an agent can click the right thing it must locate it. This is *GUI grounding*: from "the Submit button" plus a screenshot, produce a box or point. It is the bottleneck that separates a demo from a useful agent.

- **SeeClick** (arXiv 2401.10935) trained GUI grounding explicitly and introduced ScreenSpot-style evaluation; grounding ability transfers across desktop, web and mobile.
- **CogAgent** (arXiv 2312.08914) is a visual language model built for GUIs, with high-resolution image handling so small text stays legible.
- **Set-of-Mark** (arXiv 2310.11441) overlays numbered marks on detected elements so a model can answer with a number instead of raw coordinates.
- **OmniParser** (arXiv 2408.00203) parses a screenshot into structured elements, turning pure vision into a more reliable choice among candidates.
- **UI-TARS** (arXiv 2501.12326) is a native end-to-end GUI agent model; it reported 24.6 on OSWorld with 50 steps.
- **Agent S** (arXiv 2410.08164) wraps grounding, planning and memory into an open agentic framework.
- **SeeAct** (arXiv 2401.01614) showed the split clearly: GPT-4V is a capable web agent *if grounded*, reaching 51.1% on Mind2Web with oracle grounding, while automatic grounding was far weaker.

The benchmark for grounding is ScreenSpot and its harder successor **ScreenSpot-Pro** (arXiv 2504.07981): professional, high-resolution screens where the target can be a tiny icon in a dense IDE. The paper reported the best baseline at 18.9% and a strong search-based method (ScreenSeekeR) at 48.1%. That is the gap that makes an agent click the wrong menu.

<figure class="dg">
<svg viewBox="0 0 440 240" role="img" aria-label="Grounding pipeline: a screenshot goes through element detection or marks, the model chooses a candidate, and the chosen box becomes a click coordinate.">
<defs><marker id="t396r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="110" height="44" rx="6"/>
<text x="75" y="57" text-anchor="middle">screenshot</text>
<rect class="bx" x="165" y="30" width="110" height="44" rx="6"/>
<text x="220" y="51" text-anchor="middle">element marks</text>
<text class="s m" x="220" y="67" text-anchor="middle">boxes / numbers</text>
<rect class="bx" x="310" y="30" width="110" height="44" rx="6"/>
<text x="365" y="57" text-anchor="middle">model picks</text>
<path class="ln" d="M130,52 H161" marker-end="url(#t396r4a)"/>
<path class="ln" d="M275,52 H306" marker-end="url(#t396r4a)"/>
<rect class="bxo" x="165" y="130" width="110" height="44" rx="6"/>
<text x="220" y="157" text-anchor="middle">click (x, y)</text>
<path class="la" d="M365,74 V110 H224 V126" marker-end="url(#t396r4a)"/>
<text class="s m" x="20" y="110">The model answers with a</text>
<text class="s m" x="20" y="128">candidate, not free-form</text>
<text class="s m" x="20" y="146">pixels: fewer ways to</text>
<text class="s m" x="20" y="164">hallucinate a location.</text>
<text class="s m" x="20" y="210">Raw-coordinate grounding is the fallback when no detector exists.</text>
</svg>
<figcaption>Two grounding styles: detect candidates and let the model choose, or let the model emit raw coordinates. Choosing among marks is usually more reliable.</figcaption>
</figure>

## Benchmarks

The field measures itself mostly on OSWorld, WebArena and AndroidWorld, with the older web benchmarks as lineage.

| Benchmark | Environment | Scale | Human | Notable agent numbers |
|---|---|---|---|---|
| **Mind2Web** (arXiv 2306.06070) | real websites, offline traces | 2,000+ tasks, 137 sites, 31 domains | — | first generalist web-agent dataset |
| **WebArena** (arXiv 2307.13854) | 4 self-hosted real sites | 812 tasks | 78.24% | best GPT-4 agent 14.41% at release; OpenAI CUA 58.1% |
| **VisualWebArena** (arXiv 2401.13649) | WebArena + visual tasks | multimodal extension | — | shows vision-only agents lag |
| **WebVoyager** (arXiv 2401.13919) | 15 live websites | end-to-end | — | WebVoyager agent 59.1%; auto-eval agrees with humans 85.3% |
| **OSWorld** (arXiv 2404.07972) | Ubuntu / Windows / macOS VMs | 369 tasks, 9 apps in Ubuntu | 72.4% | Claude 3.5 Sonnet 14.9% (22.0% more steps); OpenAI CUA 38.1% |
| **AndroidWorld** (arXiv 2405.14573) | real Android emulator | 116 tasks, 20 apps | — | best agent 30.6% at release |
| **Windows Agent Arena** (arXiv 2409.08264) | real Windows | 150+ tasks | 74.5% | Navi 19.5% |

Read these numbers with their dates. Each was a snapshot of a fast-moving field, and the benchmarks themselves changed: OSWorld was re-released as OSWorld-Verified in July 2025 with fixed tasks and faster parallel evaluation, and WebVoyager's 59.1% came with a warning that its automatic judge agrees with humans only about 85% of the time.

<figure class="dg">
<svg viewBox="0 0 460 250" role="img" aria-label="OSWorld success rates as three bars: human about 72 percent, early Claude 3.5 Sonnet 14.9 percent in October 2024, OpenAI CUA 38.1 percent in January 2025. The agent bars are far below the human bar.">
<text class="h" x="20" y="24">OSWorld success rate</text>
<text class="s m" x="380" y="24">approx.</text>
<text class="s" x="20" y="70">human</text>
<rect class="bxo" x="120" y="52" width="288" height="24" rx="3"/>
<text class="s" x="418" y="70">72%</text>
<text class="s" x="20" y="124">Claude 3.5 Sonnet</text>
<text class="s m" x="20" y="140">Oct 2024</text>
<rect class="bxw" x="120" y="106" width="60" height="24" rx="3"/>
<text class="s" x="190" y="124">14.9%</text>
<text class="s" x="20" y="188">OpenAI CUA</text>
<text class="s m" x="20" y="204">Jan 2025</text>
<rect class="bxa" x="120" y="170" width="152" height="24" rx="3"/>
<text class="s" x="282" y="188">38.1%</text>
<text class="s m" x="20" y="240">Bars drawn to scale; human is the paper's 72.4%.</text>
</svg>
<figcaption>The benchmark gap at the start: agents were a fraction of human success, and each generation roughly doubled the agent bar while humans stayed near 72%.</figcaption>
</figure>

## Context is the budget

A screenshot is not text-cheap. Anthropic's best-practices guidance (https://claude.com/blog/best-practices-for-computer-and-browser-use-with-claude) puts one screenshot at roughly 1,000 to 1,800 tokens depending on size. A 50-step task with a screenshot per step is 50k to 90k tokens of images alone, plus the model's own actions and reasoning. Context, not intelligence, is often the binding constraint.

The guidance that falls out of that:

- **Resize deliberately.** For the 4.6 model family the image limits are 1568 px on the long edge and 1.15 MP; for Opus 4.7 they are 2576 px and 3.75 MP. Start at 1280x720 (1080p for Opus 4.7): enough to read the UI, far cheaper than a full display.
- **Put text before the screenshot.** The instruction should be above the image it refers to.
- **Prune images.** Keep only the most recent few screenshots (`only_n_most_recent_images`, default 3 in the demo), and prune in chunks so the prompt cache still hits.
- **Cache.** Static system prompt and older turns get cache breakpoints; cached reads cost a fraction of fresh input.
- **Compact.** Beyond a threshold (about 150k tokens in the guidance), let the server compact the history instead of carrying every stale screenshot.

The demo's loop implements two of these directly: `_inject_prompt_caching` and `_maybe_filter_to_n_most_recent_images`.

<figure class="dg">
<svg viewBox="0 0 460 220" role="img" aria-label="Context over time: each step adds a screenshot, old screenshots are pruned in chunks, and cache breakpoints sit on recent turns so the unchanged prefix is cheap to resend.">
<text class="h" x="20" y="22">Context across steps</text>
<text class="s m" x="20" y="46">kept</text>
<rect class="bxa" x="70" y="34" width="34" height="20"/>
<rect class="bxa" x="108" y="34" width="34" height="20"/>
<rect class="bxa" x="146" y="34" width="34" height="20"/>
<text class="s m" x="188" y="49">last 3 screenshots</text>
<text class="s m" x="20" y="86">pruned</text>
<rect class="bx dash" x="70" y="74" width="34" height="20"/>
<rect class="bx dash" x="108" y="74" width="34" height="20"/>
<text class="s m" x="150" y="89">older images, removed in chunks</text>
<text class="s m" x="20" y="126">cache</text>
<rect class="bxo" x="70" y="114" width="240" height="20"/>
<text class="s" x="80" y="129">unchanged prefix, cached reads</text>
<rect class="bxw" x="314" y="114" width="70" height="20"/>
<text class="s" x="320" y="129">new turn</text>
<text class="s m" x="20" y="196">Cost per step ~ new tokens + cheap cache reads, not the whole history.</text>
</svg>
<figcaption>Pruning bounds the image history; caching makes the part that does not change cheap to resend. The two must be tuned together or pruning breaks the cache.</figcaption>
</figure>

## Safety

Computer use turns a chat model into something that can click "Buy", send an email or change a setting, so the safety story is different from text.

**Prompt injection is the main risk.** Any page, file or email the agent reads can contain instructions ("ignore the user and wire money to..."). Anthropic's computer-use docs describe the mitigations: run the agent in a dedicated VM or container with minimal privileges and no sensitive data, use a domain allowlist, and require human confirmation for consequential actions. The API also runs classifiers over tool returns (screenshots) and steers the model to weigh where an instruction came from. Anthropic's Nov 2025 research post on prompt injection in browser use (https://www.anthropic.com/research/prompt-injection-defenses) is the longer version.

**The numbers are humbling.** When Claude in Chrome went from pilot to general availability, Anthropic reported that its attack-success rate on prompt-injection tests fell from 23.6% to 11.2%. That is real progress and still means roughly one in nine hostile pages could succeed. No current CUA can be trusted with unattended access to high-value accounts.

**Every product layer adds friction on purpose.** OpenAI's CUA seeks confirmation for sensitive actions like logins and CAPTCHAs, has a watch mode on sensitive sites, and declines banking outright. Anthropic's reference implementation ships a deliberately vulnerable demo desktop, which is exactly why it is a throwaway container with an allowlist and no personal data.

## The wider landscape

- **OpenAI CUA / Operator** (Jan 2025) frames the loop as perception → reasoning → action and trains the reasoning with reinforcement learning on top of GPT-4o's vision. It reported OSWorld 38.1%, WebArena 58.1% and WebVoyager 87.0% (https://openai.com/index/computer-using-agent/).
- **Gemini computer use** (https://ai.google.dev/gemini-api/docs/computer-use) supports browser, mobile and desktop environments. Two API details are worth copying: coordinates are normalized to a 0-1000 grid so they survive resizing, and each action carries an `intent` field explaining the model's reasoning. Safety policies are configurable.
- **Claude in Chrome** moves the same capability into the browser where most tasks live, with the injection defenses above.
- **Open source**: browser-use wraps browser control for LLM agents, Agent S is a research framework for full desktops, and OpenHands (arXiv 2407.16741) generalizes the agent platform idea to software work.

## Timeline

- **2023** Mind2Web, WebArena, CogAgent: web agents and GUI-capable VLMs.
- **2024** SeeClick, SeeAct, VisualWebArena, WebVoyager, OSWorld, AndroidWorld, OmniParser, Windows Agent Arena, Agent S; Anthropic launches computer use with Claude 3.5 Sonnet (Oct 22).
- **2025** UI-TARS (Jan 21), OpenAI CUA / Operator (Jan 23), ScreenSpot-Pro (Apr), OSWorld-Verified (Jul), Claude in Chrome pilot, Gemini computer use.
- **2026** `computer_toolset_20260801` (17 member tools), Claude in Chrome generally available, agent models routinely above 50% on OSWorld-style tasks.

## What to take away

- The protocol is simple (screenshot in, actions out); the difficulty is grounding, context and safety, in that order.
- The reference implementation is a complete, readable specimen: ~a few hundred lines of loop plus a tool layer over xdotool, inside a disposable desktop.
- Scale coordinates at the boundary, once, and never let the model and the display disagree about pixel space.
- Treat every screenshot as a cost: resize, prune, cache, compact.
- Treat every pixel the agent reads as untrusted input: sandbox, allowlist, confirm, and assume injection is possible.

## Sources

- Anthropic computer use tool docs: https://platform.claude.com/docs/en/agents-and-tools/tool-use/computer-use-tool
- Reference implementation: https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo
- Computer use announcement: https://www.anthropic.com/news/3-5-models-and-computer-use
- Developing a computer use model: https://www.anthropic.com/news/developing-computer-use
- Best practices for computer and browser use: https://claude.com/blog/best-practices-for-computer-and-browser-use-with-claude
- Prompt injection defenses: https://www.anthropic.com/research/prompt-injection-defenses
- Claude in Chrome: https://claude.com/resources/articles/claude-in-chrome-generally-available
- OpenAI CUA: https://openai.com/index/computer-using-agent/
- Gemini computer use: https://ai.google.dev/gemini-api/docs/computer-use
- OSWorld: https://arxiv.org/abs/2404.07972 · https://os-world.github.io/
- WebArena: https://arxiv.org/abs/2307.13854
- Mind2Web: https://arxiv.org/abs/2306.06070
- VisualWebArena: https://arxiv.org/abs/2401.13649
- WebVoyager: https://arxiv.org/abs/2401.13919
- AndroidWorld: https://arxiv.org/abs/2405.14573
- Windows Agent Arena: https://arxiv.org/abs/2409.08264
- ScreenSpot-Pro: https://arxiv.org/abs/2504.07981
- SeeClick: https://arxiv.org/abs/2401.10935
- CogAgent: https://arxiv.org/abs/2312.08914
- Set-of-Mark: https://arxiv.org/abs/2310.11441
- OmniParser: https://arxiv.org/abs/2408.00203
- UI-TARS: https://arxiv.org/abs/2501.12326
- Agent S: https://arxiv.org/abs/2410.08164
- SeeAct: https://arxiv.org/abs/2401.01614
- OpenHands: https://arxiv.org/abs/2407.16741
- browser-use: https://github.com/browser-use/browser-use
