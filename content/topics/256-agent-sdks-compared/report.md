# 256 — Agent SDKs compared (2026)

**Part:** 10 Agents > Agent Frameworks
**Status:** done
**Started:** 2026-12-21
**Method:** Official docs for each SDK -> the same job in each -> compare what the SDK owns

## What we are looking at

By 2026 every model vendor and several Python shops ship an "agent SDK", and a hello-world in any of them is about five lines: make an agent, give it a tool, run it. That surface similarity hides a real difference. One SDK is a graph runtime, one is a thin turn loop, one is the whole Claude Code harness as a library, one is a typed agent library, one is a deliberately tiny code-agent library, and one models a team of roles.

The useful question is not "which is best" but **which layer do you want to own**: the loop, the orchestration, or the harness around it. This report compares six:

- **LangGraph** (LangChain) - a runtime for stateful graphs
- **OpenAI Agents SDK** - a small agent-and-runner loop with handoffs
- **Claude Agent SDK** (Anthropic) - Claude Code's loop and tools as a library
- **PydanticAI** - a typed agent loop with dependency injection
- **smolagents** (Hugging Face) - a minimal agent whose actions are code
- **CrewAI** - role-based crews plus deterministic flows

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Six SDKs grouped by level: agent loop (smolagents, PydanticAI, OpenAI Agents SDK), orchestration (LangGraph, CrewAI), harness (Claude Agent SDK).">
<text class="h" x="20" y="22">Six SDKs, three levels</text>
<rect class="bx" x="20" y="40" width="140" height="180" rx="6"/>
<rect class="bx" x="170" y="40" width="140" height="180" rx="6"/>
<rect class="bx" x="320" y="40" width="140" height="180" rx="6"/>
<text class="h" x="90" y="66" text-anchor="middle">Agent loop</text>
<text class="s m" x="90" y="86" text-anchor="middle">one agent, tools</text>
<text class="s" x="90" y="118" text-anchor="middle">smolagents</text>
<text class="s" x="90" y="142" text-anchor="middle">PydanticAI</text>
<text class="s" x="90" y="166" text-anchor="middle">OpenAI Agents SDK</text>
<text class="h" x="240" y="66" text-anchor="middle">Orchestration</text>
<text class="s m" x="240" y="86" text-anchor="middle">many agents, state</text>
<text class="s" x="240" y="118" text-anchor="middle">LangGraph</text>
<text class="s" x="240" y="142" text-anchor="middle">CrewAI</text>
<text class="h" x="390" y="66" text-anchor="middle">Harness</text>
<text class="s m" x="390" y="86" text-anchor="middle">batteries included</text>
<text class="s" x="390" y="118" text-anchor="middle">Claude Agent SDK</text>
<text class="s m" x="240" y="252" text-anchor="middle">more of the loop is yours  ←  →  more is the SDK's</text>
</svg>
<figcaption>The three levels: a loop library, an orchestration layer, or a full harness.</figcaption>
</figure>

## LangGraph: a graph runtime, not an agent

LangGraph is described by its own docs as a "low-level orchestration framework and runtime for long-running, stateful agents". It does not prescribe prompts or agent architecture. You define:

- a **state** schema (a `TypedDict` or similar),
- **nodes** (functions that read state and return updates),
- **edges** (fixed or conditional) that decide what runs next.

That is the whole mental model. The power is in the runtime around it: a **checkpointer** saves state at every step so a run can resume, replay, or wait for a human (`interrupt`), plus streaming and durable execution. `Send` fans work out to many nodes and `Command` both updates state and routes to the next node.

The fit: when the control flow is the hard part - cycles, branches, retries, a long-running process that must survive a restart or pause for approval - and you want to see it as a graph. The cost: you write the agent loop yourself, including the model call and tool dispatch, or bring LangChain's higher-level pieces.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A LangGraph graph: START goes to plan; plan goes to a tool node when a tool is needed, the tool returns an observation to plan, and plan goes to answer when done. A checkpointer saves state at every step.">
<defs><marker id="r594ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LangGraph: shared state, explicit edges</text>
<text class="s m" x="20" y="42">START</text>
<rect class="bxa" x="40" y="52" width="130" height="40" rx="6"/>
<text x="105" y="77" text-anchor="middle">plan</text>
<rect class="bx" x="310" y="52" width="120" height="40" rx="6"/>
<text x="370" y="77" text-anchor="middle">tool node</text>
<rect class="bx" x="175" y="160" width="130" height="40" rx="6"/>
<text x="240" y="185" text-anchor="middle">answer</text>
<path class="ln" d="M20,64 H36" marker-end="url(#r594ba)"/>
<path class="ln" d="M170,72 H306" marker-end="url(#r594ba)"/>
<text class="s m" x="238" y="64" text-anchor="middle">tool call</text>
<path class="ln" d="M310,86 V112 H105 V96" marker-end="url(#r594ba)"/>
<text class="s m" x="205" y="130">observation</text>
<path class="ln" d="M80,92 V156 H171" marker-end="url(#r594ba)"/>
<text class="s m" x="86" y="148">done</text>
<path class="ln" d="M305,180 H340" marker-end="url(#r594ba)"/>
<text class="s m" x="344" y="184">END</text>
<path class="ln dash" d="M240,200 V210"/>
<rect class="bx" x="40" y="212" width="400" height="44" rx="6"/>
<text class="h" x="240" y="232" text-anchor="middle">checkpointer</text>
<text class="s m" x="240" y="248" text-anchor="middle">state saved every step: resume, replay, human-in-the-loop</text>
</svg>
<figcaption>Nodes update shared state; edges decide what runs next; the checkpointer makes the run durable.</figcaption>
</figure>

Minimal graph:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    answer: str

def answer(state: State) -> dict:
    return {"answer": llm.invoke(state["question"])}  # your model call

graph = StateGraph(State)
graph.add_node("answer", answer)
graph.add_edge(START, "answer")
graph.add_edge("answer", END)
app = graph.compile()
app.invoke({"question": "What is an agent?"})
```

## OpenAI Agents SDK: the turn loop, made small

The OpenAI Agents SDK centers on two objects:

- **`Agent`** - an LLM plus `instructions`, `tools`, optional `handoffs`, guardrails and an `output_type`.
- **`Runner`** - the thing that runs turns, executes tools, follows handoffs, applies guardrails and keeps a session.

The SDK's own docs draw the line clearly: for OpenAI models it uses the Responses API by default, but the point of the SDK is orchestration - `Agent` plus `Runner` manages turns, tools, guardrails, handoffs and sessions for you. If you want to own that loop, use the Responses API directly.

Two multi-agent shapes are first-class: the **manager** pattern (agents exposed as tools, one agent keeps the conversation) and **handoffs** (a peer agent takes over the conversation with all its history). Sessions persist message history; tracing records the run; MCP servers plug in as tool sources. It is the production successor to OpenAI's earlier Swarm experiment, and the API still feels like it: small, readable, mostly dataclasses.

The fit: you are building on OpenAI models or an OpenAI-compatible endpoint and want a clean loop with handoffs and tracing without adopting a graph framework.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="OpenAI Agents SDK: an Agent runs a turn on the model and tools, receives the result, can hand off to a specialist agent, and keeps history in a Session.">
<defs><marker id="r594ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">OpenAI Agents SDK: Agent plus Runner</text>
<rect class="bx" x="30" y="56" width="100" height="44" rx="6"/>
<text class="h" x="80" y="76" text-anchor="middle">Session</text>
<text class="s m" x="80" y="92" text-anchor="middle">history</text>
<rect class="bxa" x="150" y="50" width="180" height="56" rx="6"/>
<text class="h" x="240" y="72" text-anchor="middle">Agent</text>
<text class="s m" x="240" y="90" text-anchor="middle">instructions + tools</text>
<rect class="bx" x="280" y="170" width="160" height="50" rx="6"/>
<text class="h" x="360" y="190" text-anchor="middle">model + tools</text>
<text class="s m" x="360" y="207" text-anchor="middle">one turn</text>
<rect class="bx" x="40" y="170" width="160" height="50" rx="6"/>
<text class="h" x="120" y="190" text-anchor="middle">handoff</text>
<text class="s m" x="120" y="207" text-anchor="middle">specialist takes over</text>
<path class="ln" d="M130,78 H146" marker-end="url(#r594ca)"/>
<path class="ln" d="M330,78 C370,100 370,140 362,166" marker-end="url(#r594ca)"/>
<text class="s m" x="374" y="120" text-anchor="middle">turn</text>
<path class="ln" d="M310,170 C260,140 240,120 220,108" marker-end="url(#r594ca)"/>
<text class="s m" x="256" y="148" text-anchor="middle">result</text>
<path class="ln" d="M170,106 C150,135 140,150 126,166" marker-end="url(#r594ca)"/>
<text class="s m" x="134" y="140" text-anchor="middle">delegate</text>
<text class="s m" x="240" y="252" text-anchor="middle">guardrails check input and output; tracing records every step</text>
</svg>
<figcaption>The Runner owns the turn loop; you declare agents, tools, handoffs and guardrails.</figcaption>
</figure>

```python
from agents import Agent, Runner

billing = Agent(name="billing", instructions="Handle refunds.")
triage = Agent(
    name="triage",
    instructions="Answer briefly, or hand off to billing.",
    handoffs=[billing],
)
result = await Runner.run(triage, "I was charged twice")
print(result.final_output)
```

## Claude Agent SDK: the harness, not just the loop

The Claude Agent SDK is the odd one out because it is not a loop you assemble - it is **Claude Code as a library**. `query()` starts the same agent loop that powers Claude Code, and the SDK hands you the capabilities that normally live in the CLI:

- built-in tools: read, write, edit files, run commands, search the web;
- permission modes and allow/deny rules for those tools;
- hooks at lifecycle points;
- subagents with their own context;
- MCP servers;
- sessions that can resume or fork;
- skills, slash commands and memory loaded from `.claude/` and `~/.claude/`;
- limits such as `max_turns` and `max_budget_usd`.

The Python package is `claude-agent-sdk`; both SDKs bundle a native Claude Code binary, so there is usually no separate install. The docs are explicit that this is different from the Client SDK: the Client SDK calls the Claude API and you write the tool loop, while the Agent SDK runs the harness for you. It was renamed from the Claude Code SDK to signal that it is for agents beyond coding.

The fit: a coding or computer-use agent, a CI bot, or any agent that needs real file and shell access with permissions. The cost: you are adopting Anthropic's harness and its opinions (and, for models, Anthropic's API).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The Claude Agent SDK: query() runs Claude Code's loop and brings built-in tools, permissions, hooks, subagents, MCP servers and sessions.">
<defs><marker id="r594da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Claude Agent SDK: the whole harness</text>
<rect class="bxa" x="140" y="34" width="200" height="40" rx="6"/>
<text x="240" y="59" text-anchor="middle">query()</text>
<path class="ln" d="M240,74 V96" marker-end="url(#r594da)"/>
<rect class="bx" x="20" y="100" width="440" height="160" rx="6"/>
<text class="s" x="40" y="126">tools: Read, Edit, Bash, Grep, WebSearch, MCP</text>
<line class="gr" x1="40" y1="140" x2="440" y2="140"/>
<text class="s" x="40" y="160">control: permissions, hooks, subagents</text>
<line class="gr" x1="40" y1="174" x2="440" y2="174"/>
<text class="s" x="40" y="194">context: sessions, skills, memory, plugins</text>
<line class="gr" x1="40" y1="208" x2="440" y2="208"/>
<text class="s" x="40" y="228">bounds: max_turns, max_budget_usd</text>
<text class="s m" x="240" y="286" text-anchor="middle">you get the harness, not only the loop</text>
</svg>
<figcaption>query() is the entry point; the SDK already owns tools, permissions, context and limits.</figcaption>
</figure>

```python
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def main():
    async for message in query(
        prompt="Fix the failing test in tests/test_api.py",
        options=ClaudeAgentOptions(allowed_tools=["Read", "Edit", "Bash"]),
    ):
        print(message)

asyncio.run(main())
```

## PydanticAI: a typed agent loop

PydanticAI starts from one generic class: `Agent[Deps, Output]`. Three things are typed end to end:

- **Dependencies** (`deps_type`): your database connection, config or user object, passed in at run time and available to instructions and tools through `RunContext`.
- **Tools**: plain functions whose signature and docstring become the schema; arguments are validated before your code runs.
- **Output** (`output_type`): a Pydantic model (or any type a `TypeAdapter` can handle). Validation failure is fed back to the model as a retry, and a successful run returns that type.

The model is just a string - `"openai:gpt-6.1-sol"`, `"anthropic:..."`, a local server - so switching providers is one argument, and no flagship feature is locked to one vendor. Around the core, PydanticAI 2026 ships **capabilities** (reusable bundles of tools, instructions, hooks and settings), a Harness of ready-made pieces, `pydantic-graph` for typed control flow when one loop is not enough, Pydantic Evals, and durable execution on ten engines (Temporal, DBOS, Prefect, Restate, AWS Lambda, Hatchet, Airflow, Absurd, pgtask, Azure Durable Task). Instrumentation is plain OpenTelemetry, with Logfire as the easy viewer.

The fit: Python teams that want type safety, testability and provider freedom, and that like the agent to be an ordinary object they call `run()` on. The cost: you compose the orchestration yourself (or reach for pydantic-graph / Harness).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="PydanticAI: dependencies flow into tools and the Agent, which calls any model and returns a validated, typed Output.">
<defs><marker id="r594ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PydanticAI: types at every edge</text>
<rect class="bx" x="20" y="40" width="130" height="44" rx="6"/>
<text class="h" x="85" y="60" text-anchor="middle">Deps</text>
<text class="s m" x="85" y="76" text-anchor="middle">DB, config, user</text>
<rect class="bxa" x="180" y="38" width="120" height="50" rx="6"/>
<text class="h" x="240" y="58" text-anchor="middle">Agent</text>
<text class="s m" x="240" y="76" text-anchor="middle">[Deps, Output]</text>
<rect class="bxo" x="330" y="40" width="130" height="44" rx="6"/>
<text class="h" x="395" y="60" text-anchor="middle">Output</text>
<text class="s m" x="395" y="76" text-anchor="middle">typed and validated</text>
<rect class="bx" x="20" y="140" width="130" height="44" rx="6"/>
<text class="h" x="85" y="160" text-anchor="middle">Tools</text>
<text class="s m" x="85" y="176" text-anchor="middle">get RunContext</text>
<rect class="bx" x="180" y="140" width="120" height="44" rx="6"/>
<text class="h" x="240" y="160" text-anchor="middle">any model</text>
<text class="s m" x="240" y="176" text-anchor="middle">one string swap</text>
<path class="ln" d="M150,62 H176" marker-end="url(#r594ea)"/>
<path class="ln" d="M300,63 H326" marker-end="url(#r594ea)"/>
<path class="ln" d="M85,84 V136" marker-end="url(#r594ea)"/>
<path class="ln" d="M150,162 H200 V92" marker-end="url(#r594ea)"/>
<path class="ln" d="M230,88 V136" marker-end="url(#r594ea)"/>
<path class="ln dash" d="M260,140 V92" marker-end="url(#r594ea)"/>
<text class="s m" x="240" y="208" text-anchor="middle">validation failures go back to the model as a retry</text>
</svg>
<figcaption>Dependencies are injected, tools are typed, and the result is guaranteed to match the output type.</figcaption>
</figure>

```python
from pydantic_ai import Agent

agent = Agent("openai:gpt-6.1-sol", instructions="Be brief.")

@agent.tool_plain
def word_count(text: str) -> int:
    return len(text.split())

result = agent.run_sync("Count the words: one two three")
print(result.output)
```

## smolagents: the smallest agent

smolagents is a pointedly small library: its docs say the agent logic fits in about a thousand lines, with abstractions kept to "their minimal shape above raw code". It offers two agent types, and the choice is the whole philosophy:

- **`CodeAgent`** - the model writes its actions as Python code, so it can loop, nest calls and transform results in one step. Tools are exposed as Python functions.
- **`ToolCallingAgent`** - the model emits JSON tool calls, the format most APIs use. More predictable and safer, less expressive.

`CodeAgent` executes generated code, so the executor matters. By default it runs locally with restricted imports; the docs offer Docker, E2B, Modal and Blaxel executors for real isolation. Models plug in through `InferenceClientModel` (HF Inference Providers), `LiteLLMModel` (100+ providers), `TransformersModel`, `OpenAIModel`, Azure, Bedrock, MLX and Ollama. Agents can manage other agents (`managed_agents`), push to and load from the HF Hub, and get a Gradio UI in two lines.

The fit: quick experiments, local models, teaching what an agent loop actually is, and code-action agents where you can sandbox. The cost: fewer batteries - you build memory, guardrails and orchestration patterns yourself.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="smolagents: the task goes to the LLM, which writes Python, an executor runs it, the observation goes back to the LLM, and the loop repeats. The executor can be local or a sandbox.">
<defs><marker id="r594fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">smolagents: actions are Python code</text>
<rect class="bx" x="20" y="40" width="120" height="40" rx="6"/>
<text x="80" y="65" text-anchor="middle">task</text>
<rect class="bxa" x="170" y="40" width="140" height="40" rx="6"/>
<text x="240" y="65" text-anchor="middle">LLM writes code</text>
<rect class="bx" x="340" y="40" width="120" height="40" rx="6"/>
<text x="400" y="65" text-anchor="middle">executor</text>
<rect class="bx" x="170" y="140" width="150" height="40" rx="6"/>
<text x="245" y="165" text-anchor="middle">observation</text>
<rect class="bx" x="340" y="140" width="120" height="58" rx="6"/>
<text class="h" x="400" y="160" text-anchor="middle">sandbox</text>
<text class="s m" x="400" y="176" text-anchor="middle">Docker, E2B,</text>
<text class="s m" x="400" y="190" text-anchor="middle">Modal, Blaxel</text>
<path class="ln" d="M140,60 H166" marker-end="url(#r594fa)"/>
<path class="ln" d="M310,60 H336" marker-end="url(#r594fa)"/>
<path class="ln" d="M400,80 V105 H245 V136" marker-end="url(#r594fa)"/>
<path class="ln" d="M280,140 V84" marker-end="url(#r594fa)"/>
<path class="ln dash" d="M450,80 V136"/>
<text class="s m" x="240" y="228" text-anchor="middle">local execution is the default; sandbox untrusted work</text>
</svg>
<figcaption>The CodeAgent turns tool use into code, runs it, and feeds the result back as the next observation.</figcaption>
</figure>

```python
from smolagents import CodeAgent, InferenceClientModel

agent = CodeAgent(tools=[], model=InferenceClientModel())
agent.run("What is the 118th Fibonacci number?")
```

## CrewAI: a team of roles

CrewAI models an agent system as an organisation. An **`Agent`** carries a `role`, a `goal` and a `backstory`; a **`Task`** is a unit of work with an expected output and an assignee; a **`Crew`** runs the tasks with a **process**:

- **sequential** - tasks run in order, each output available to the next;
- **hierarchical** - a manager agent (`manager_llm` or `manager_agent`) plans, delegates, reviews and validates.

Around the crew, **Flows** provide deterministic, event-driven orchestration with state - the docs position Flows as the backbone that decides *when* crews run, and Crews as the collaborative intelligence inside. New projects in 2026 are JSON-first (`agents/*.jsonc`, `crew.jsonc`), while the classic Python API remains supported.

The fit: business processes that naturally decompose into roles - researcher, writer, reviewer - or a quick multi-agent prototype where you want the role metaphor to do the design work. The cost: the role metaphor can hide the actual control flow, and token use grows with every agent turn.

```python
from crewai import Agent, Crew, Process, Task

researcher = Agent(role="Researcher", goal="Find the facts", backstory="Careful analyst.")
task = Task(description="List three facts about the agent loop.",
            expected_output="Three bullets.", agent=researcher)
crew = Crew(agents=[researcher], tasks=[task], process=Process.sequential)
print(crew.kickoff())
```

## Side by side

| SDK | Core object | What you get | Best fit | Watch out |
| --- | --- | --- | --- | --- |
| LangGraph | `StateGraph` | Durable graph runtime, checkpointers, interrupts, streaming | Explicit state machines, long runs, HITL | You write the agent loop |
| OpenAI Agents SDK | `Agent` + `Runner` | Turn loop, handoffs, guardrails, sessions, tracing | OpenAI-native apps, triage/experts | Smaller ecosystem of patterns |
| Claude Agent SDK | `query()` | Full coding harness: tools, permissions, hooks, subagents, MCP, sessions | Coding agents, file and shell work | Anthropic harness and models |
| PydanticAI | `Agent[Deps, Output]` | Typed deps, validated output, tools, capabilities, durable execution | Typed Python backends, provider freedom | Orchestration is yours to compose |
| smolagents | `CodeAgent` | Tiny loop, code actions, sandboxes, HF Hub | Experiments, local models, code actions | Code execution needs a sandbox |
| CrewAI | `Agent` + `Task` + `Crew` | Role teams, sequential or hierarchical process, Flows | Role-shaped business workflows | Role metaphor can hide control flow |

## How to choose

1. **The control flow is the problem** (cycles, branches, resume, approval) -> LangGraph.
2. **You want a clean single-agent loop with handoffs on OpenAI models** -> OpenAI Agents SDK.
3. **The agent must read, edit and run things on a machine** -> Claude Agent SDK; bring permissions, not just tools.
4. **You care about types, tests, dependency injection and swapping providers** -> PydanticAI.
5. **You want to see the whole loop and run it with a local model** -> smolagents.
6. **The work is a team of roles with a manager** -> CrewAI, and use Flows for the parts that must be deterministic.

Two rules that survive the list:

- **Pick the layer you want to own.** Every SDK can do "one agent with a tool"; they differ in what they hand you for free and what they hide.
- **Check the escape hatch.** Can you drop to the raw model API, add your own tool, and read the trace? A framework you cannot leave is a framework you will regret.

## What they share

Under the branding, all six implement the same loop: send messages and tool schemas to a model, run the tools it asks for, append the results, repeat until a final answer. All six also grew the same second layer: sessions or checkpointing, tracing or hooks, and some form of human approval. That is why demos look identical across them - and why the differences that matter are about ownership, not capability.

## Where they really differ

- **Unit of composition.** Graph node (LangGraph), conversation turn (OpenAI SDK), workspace task (Claude SDK), typed function (PydanticAI), code action (smolagents), role team (CrewAI).
- **Durability.** LangGraph and PydanticAI make it a first-class runtime concern; the others lean on sessions or the host process.
- **Model freedom.** PydanticAI and smolagents are explicitly model-agnostic; Claude Agent SDK is Anthropic-shaped; OpenAI SDK is OpenAI-first but goes through Responses-compatible endpoints.
- **What you inherit.** Claude Agent SDK is the only one where file tools, permissions and a coding harness arrive together.
- **Size.** smolagents optimises for a loop you can read in an afternoon; LangGraph optimises for production state management.

## Gotchas

- "Agent SDK" is not "API": the OpenAI Responses API and the Claude Client SDK are the raw layers; the agent SDKs are the orchestration on top.
- Names moved: Swarm became the OpenAI Agents SDK, and the Claude Code SDK became the Claude Agent SDK.
- A framework demo is not a production architecture: check restart, retry, cost limits and permissions before you commit.
- `CodeAgent`-style execution is a security boundary; use a sandbox whenever the model did not write the code you would trust.
- Model strings in examples age fast; the abstraction (provider:model) is the stable part.

## Sources

- LangGraph overview: https://docs.langchain.com/oss/python/langgraph/overview
- LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- OpenAI Agents SDK intro: https://openai.github.io/openai-agents-python/
- OpenAI Agents SDK agents: https://openai.github.io/openai-agents-python/agents/
- OpenAI Agents SDK orchestration: https://openai.github.io/openai-agents-python/multi_agent/
- OpenAI Agents SDK sessions: https://openai.github.io/openai-agents-python/sessions/
- Claude Agent SDK overview: https://code.claude.com/docs/en/agent-sdk/overview
- Claude Agent SDK agent loop: https://code.claude.com/docs/en/agent-sdk/agent-loop
- Claude Agent SDK quickstart: https://code.claude.com/docs/en/agent-sdk/quickstart
- Claude Agent SDK subagents: https://code.claude.com/docs/en/agent-sdk/subagents
- Claude Agent SDK migration guide: https://code.claude.com/docs/en/agent-sdk/migration-guide
- PydanticAI overview: https://pydantic.dev/docs/ai/overview/
- PydanticAI agents: https://pydantic.dev/docs/ai/core-concepts/agent/
- PydanticAI comparisons: https://pydantic.dev/docs/ai/comparisons/overview/
- smolagents introduction: https://huggingface.co/docs/smolagents/index
- smolagents guided tour: https://huggingface.co/docs/smolagents/guided_tour
- CrewAI introduction: https://docs.crewai.com/en/introduction
- CrewAI agents: https://docs.crewai.com/en/concepts/agents
- CrewAI processes: https://docs.crewai.com/en/concepts/processes
