# Agentic AI

## Idea
A chatbot tells; an agent does. An agent is an LLM in a loop with tools, memory and sometimes other agents. This section builds a trip-planning agent step by step and shows what breaks, how to keep it safe, and how to measure it.

## Picture
```mermaid
flowchart TD
  A["User request"] --> B["Perceive<br/>message, tool result, error"]
  B --> C["Reason<br/>LLM writes a Thought"]
  C --> D["Act<br/>tool call as JSON"]
  D --> E["Your code runs the tool<br/>in a sandbox"]
  E --> F["Observation"]
  F --> G["Memory<br/>context, scratchpad, vector DB"]
  G --> B
  C --> H["Final answer"]
  H --> I["Evaluate<br/>correctness, efficiency, safety"]
```

Avoided topic for months. Space moved fast, Monday notes felt obsolete by Thursday. New framework, new benchmark, new claim every week. I waited for calm. Calm never came. But *patterns* stabilized while implementations churned. We now know how to wire LLM to tools, structure planning loops, manage memory. Those ideas converge. Goal here: architectural bones under every framework, not tour of this week’s hottest framework.

Post covers full build path. Start with single LLM call, see why not enough. Add tools. Add thinking loop. Add memory. Add colleagues. End state: understand how autonomous agent gets built, what breaks in practice, how to measure whether system works.

We build **trip planning assistant**. Start tiny: one weather tool for one city. End big: multi-tool, multi-agent vacation planner that books flights, finds restaurants, argues about whether you can afford beachfront hotel. Each new concept plugs into running example. Abstractions stay grounded.

Go.

## The Perceive-Reason-Act Loop

Imagine summer intern. Brilliant, knows huge trivia set, writes well, reasons through complex problems. You say: “Plan vacation to Lisbon next month.” Intern thinks hard, then writes lovely three-page essay about neighborhoods, June weather, costs, restaurants. Impressive. But prices not current. Weather guess comes from old training data. Nothing got *booked*.

That intern is your LLM. Strong at reasoning. Weak at real-world work.

Now give same intern phone, browser, company credit card. You say: “Plan vacation to Lisbon. Book flights and hotel. Check real forecast. Find restaurants with reservations available.” Now intern can *perceive* (weather API, flight search), *reason* (pick best options for budget and dates), and *act* (make bookings). Same brain. Much bigger capability.

That’s chatbot vs agent. Chatbot *tells*. Agent *does*.

Every agent, whatever framework, runs same loop:

```python
# The universal agent loop (pseudocode)
while not done:
    observation = perceive(environment)   # read new info
    thought     = reason(observation)     # LLM decides what to do
    result      = act(thought)            # execute a tool or respond
    environment.update(result)            # world changes
```

**Perceive** step: agent gets new information—user message, tool result, failed API error. **Reason** step: LLM interprets context and chooses next action. **Act** step: world changes—API call, code execution, file write, message send.

Plain LLM call = one pass through loop with no tools in “act” step. Model perceives prompt, reasons, acts by generating text. Done. Agent runs loop many times, accumulates observations, refines plan. Loop makes system agentic.

Make it concrete with trip planner. Right now, no tools. User asks: “What’s the weather in Lisbon next week?”

```text
# No tools: the LLM guesses
User: What's the weather in Lisbon next week?
Assistant: Lisbon typically has warm, sunny weather in summer,
           with temperatures around 25-30°C. However, I don't
           have access to real-time weather data.
```

Honest answer. Useless for trip planning. Model *knows* it can’t help. No hands. Give some.

## Tool Use & Function Calling

First confusing idea. LLM does not actually *call* functions. It outputs structured text—usually JSON—that *describes* which function to call and which arguments to use. Then *your code* reads JSON, calls real function, feeds result back. Model never touches code, database, or internet. It writes wish list. You fulfill it.

Use intern analogy again. Intern can’t call on your behalf. But intern can write note: “Call weather service about Lisbon, June 15-22.” You make call, get answer, hand note back. Intern reads answer, keeps planning.

Function calling in practice: define tools as JSON schemas, pass them with user message:

```python
# Step 1: Define tools as JSON schemas
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather forecast for a city on specific dates",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Lisbon'"
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Start date in YYYY-MM-DD format"
                    },
                    "end_date": {
                        "type": "string",
                        "description": "End date in YYYY-MM-DD format"
                    }
                },
                "required": ["city", "start_date", "end_date"]
            }
        }
    }
]

# Step 2: Send the user message WITH the tool definitions
response = openai.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What's the weather in Lisbon June 15-22?"}],
    tools=tools
)
```

Model doesn’t return normal text answer. It returns **tool call**: structured JSON saying “I want `get_weather` with these arguments”:

```python
# Step 3: The model's response contains a tool call, not text
# response.choices[0].message.tool_calls[0] looks like:
{
    "id": "call_abc123",
    "type": "function",
    "function": {
        "name": "get_weather",
        "arguments": "{\"city\": \"Lisbon\", \"start_date\": \"2025-06-15\", \"end_date\": \"2025-06-22\"}"
    }
}
```

Crucial part: *Your* code gets this JSON. *Your* code parses function name and arguments. *Your* code calls weather API. LLM only wrote structured text.

```python
# Step 4: YOUR code dispatches the function call
import json

tool_call = response.choices[0].message.tool_calls[0]
func_name = tool_call.function.name
func_args = json.loads(tool_call.function.arguments)

# You execute the real function
if func_name == "get_weather":
    weather_result = get_weather(**func_args)
    # Returns: {"temp_high": 28, "temp_low": 18, "condition": "sunny",
    #           "precipitation_chance": 5}

# Step 5: Feed the result back to the model
messages = [
    {"role": "user", "content": "What's the weather in Lisbon June 15-22?"},
    response.choices[0].message,  # the assistant's tool call
    {
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": json.dumps(weather_result)
    }
]

# Step 6: Model now generates a final answer using the real data
final_response = openai.chat.completions.create(
    model="gpt-4o",
    messages=messages,
    tools=tools
)
# "Lisbon will be sunny June 15-22 with highs around 28°C and
#  lows around 18°C. Only a 5% chance of rain. Great beach weather!"
```

Full round trip. User asks question. Model decides tool needed. Model outputs JSON for call. Your code executes it. Result goes back. Model writes human-readable answer grounded in real data.

My first reaction: “wait, that’s it?” I expected deep magic, some special neural pathway for tool use. None. Model was fine-tuned to emit valid JSON in specific format when tool schemas appear. That’s trick. Engineering lives in loop around model, not inside model.

**Kitchen analogy.** LLM = chef. Chef reads order, sees ingredients and kitchen tools (tool schemas), writes prep ticket: “Need 200g diced onions” (JSON tool call). Sous-chef (your code) does chopping, hands bowl back, chef keeps cooking. Chef never touches knife. Chef skill: knowing *what* to ask for and *when*.

Now give trip planner second tool: flight search.

```python
tools = [
    { ... get_weather ... },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": "Search for flights between two cities on a given date",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Departure city"},
                    "destination": {"type": "string", "description": "Arrival city"},
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD"},
                    "max_price": {"type": "number", "description": "Max price in USD"}
                },
                "required": ["origin", "destination", "date"]
            }
        }
    }
]
```

With two tools, interesting part starts. User says “Plan me trip to Lisbon from New York, June 15-22, budget $2000,” and model must *decide* which tool to call first. After first result, model must decide whether to call another tool or answer. That interleaving of thinking and acting leads to next pattern.

Problem: one function-call round trip handles simple questions. Complex requests need *multiple* tool calls, with each result examined before next move. Model must *think out loud*. Model needs pattern.

## The ReAct Pattern

In 2023, Yao et al. published “ReAct: Synergizing Reasoning and Acting in Language Models.” Core idea: let model **think out loud** before each action. Instead of jumping from observation to tool call, model writes explicit **Thought**, then **Action**, then receives **Observation**. Cycle repeats until enough information exists for answer.

I resisted this idea. “Why think out loud? Model already reasons internally.” But LLM reasoning is opaque; it lives in hidden states we can’t inspect. Force model to write reasoning as text tokens, two things happen. Reasoning improves because each thought token conditions later tokens. And *you* get trace you can debug, log, audit. Second part matters a lot in production.

Here is ReAct trace for trip planner. User says: “Plan a 7-day trip to Lisbon from NYC in June, budget $2000.”

```text
Thought: The user wants a trip to Lisbon from NYC in June with a $2000 budget.
         I need to figure out: (1) weather, (2) flight costs, (3) whether the
         budget is realistic. Let me start with flights since that's the
         biggest expense.
Action: search_flights(origin="New York", destination="Lisbon",
                       date="2025-06-15", max_price=800)

Observation: Found 3 flights. Cheapest: TAP Portugal, $487 round trip.
             Mid-range: United, $612. Premium: Delta, $789.

Thought: Great, the cheapest flight is $487 round trip. That leaves about
         $1513 for 7 nights of accommodation, food, and activities. Let me
         check the weather to know what kind of activities to recommend.

Action: get_weather(city="Lisbon", start_date="2025-06-15",
                    end_date="2025-06-22")

Observation: Sunny, highs 27-30°C, lows 17-19°C, precipitation 5%.

Thought: Perfect weather for outdoor activities and beaches. With $1513
         remaining after flights, that's about $216/day for hotel and
         expenses. That's reasonable for Lisbon. I have enough information
         to give a solid recommendation.

Action: respond_to_user(...)

Final Answer: "Here's your Lisbon trip plan! Flights: TAP Portugal at $487
round trip departing June 15. Weather: gorgeous — sunny skies, 27-30°C.
Budget breakdown: $487 flights, ~$700 hotel (7 nights at ~$100/night in
Alfama or Baixa), ~$350 food, ~$463 for activities and transport..."
```

See rhythm. Thought, Action, Observation. Thought, Action, Observation. Each thought reasons over current knowledge and next need. Each action is concrete tool call. Each observation adds data for next thought. Model is having careful conversation with world.

Here is code for loop. Shorter than expected:

```python
def react_agent(user_query, tools, max_steps=10):
    messages = [
        {"role": "system", "content": """You are a trip planning assistant.
Think step-by-step. For each step, write a Thought explaining your
reasoning, then call a tool if needed. When you have enough information,
respond to the user directly."""},
        {"role": "user", "content": user_query}
    ]

    for step in range(max_steps):
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=tools
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the model wants to call tools
        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                # Execute the real function
                result = execute_tool(func_name, func_args)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })
        else:
            # No tool calls means the model is done — return the answer
            return msg.content

    return "Agent exceeded maximum steps without completing the task."
```

`max_steps=10` does heavy work. Without it, confused agent can loop forever, burning tokens and money. I learned this after early prototype chased a “direct flight from Omaha to Reykjavik” that didn’t exist, hitting search API again and again with tiny date changes. Seventeen API calls and $0.80 in tokens later, I added guard.

ReAct is strong when each step depends on previous result. Check weather, then choose activities. Search flights, then adjust budget. But pattern is *myopic*. Model decides one step at a time. No full plan upfront. It can wander, backtrack, miss work. Fine for simple trip planner. Not enough for complex multi-day research task.

## Planning & Task Decomposition

Hardest problem in agentic AI is not tool calling or memory. It’s planning. I’ve spent more time debugging plans than anything else. Model that picks wrong tool once can recover. Model that starts with bad plan confidently executes many well-formed but misguided steps, then returns detailed, polished, wrong answer.

Three main planning approaches sit on spectrum from reactive to deliberate.

### ReAct: One Step at a Time

We already covered this. Model doesn’t plan ahead. It picks immediate next action, takes it, observes result, picks next step. Greedy in algorithmic sense. Good for short tasks (2-5 steps). Gets lost on longer tasks because no global view of done work or remaining work.

### Plan-and-Execute: Think First, Do Second

Alternative: make plan explicit. Before any tool call, model writes complete plan—numbered steps. Then separate execution phase works through plan step by step, maybe revising as new information arrives.

Kitchen analogy again. ReAct chef starts cooking immediately, deciding step by step. Plan-and-Execute chef reads full recipe first, gathers ingredients, then cooks. Second chef starts slower but is less likely to realize halfway through that eggs are missing.

Here is Plan-and-Execute for trip planner:

```text
# Phase 1: Planning (LLM generates the plan)
User: "Plan a 7-day trip to Lisbon from NYC, June 15-22, budget $2000.
       I love seafood and history."

Plan:
  1. Search for round-trip flights NYC → Lisbon, June 15-22
  2. Get weather forecast for Lisbon, June 15-22
  3. Search for hotels in Lisbon, 7 nights, budget ~$100/night
  4. Find top-rated seafood restaurants in Lisbon
  5. Find historical sites and museums in Lisbon
  6. Estimate daily budget (transport, food, activities)
  7. Compile everything into a day-by-day itinerary

# Phase 2: Execution (work through each step)
Executing step 1... search_flights("NYC", "Lisbon", "2025-06-15") → $487
Executing step 2... get_weather("Lisbon", "2025-06-15", "2025-06-22") → sunny, 28°C
Executing step 3... search_hotels("Lisbon", "2025-06-15", 7, 100) → Hotel Alfama $89/night
...
# Phase 3: Synthesis (combine results into final answer)
Final itinerary: [detailed day-by-day plan]
```

Advantage: clarity. You can log plan, show user for approval, track progress. Disadvantage: rigidity. If step 1 reveals $1500 flights and plan must change, rigid planner still marches through steps 2-7. Good Plan-and-Execute systems add **replanning**: after each execution, check whether plan still fits new information.

### Reflexion: Learn from Mistakes

Third approach is most ambitious. **Reflexion** (Shinn et al., 2023) adds self-critique loop. Agent attempts task, evaluates output, identifies failure, tries again using reflection. Human pattern: try, fail, think why, try differently.

```python
# Reflexion loop (simplified)
for attempt in range(max_attempts):
    result = agent.execute(task)
    evaluation = agent.evaluate(result, task)

    if evaluation.success:
        return result

    # Self-reflection: what went wrong?
    reflection = agent.reflect(task, result, evaluation)
    # e.g., "I booked a hotel outside the city center because I didn't
    #         check the distance to the historical district. Next time,
    #         I should filter hotels by proximity to Alfama."

    agent.memory.add(reflection)  # remember for next attempt
```

Reflexion is powerful but expensive. Each retry costs full execution pass. For trip planner, agent might plan whole trip, realize budget fails, reflect why (“I should have checked flight prices before setting hotel budget”), then replan from scratch. Three attempts = three times API calls and tokens.

Practical rule for choosing pattern:

**ReAct** fits short tasks (under 5 steps), low-cost steps, fast adaptation to new information. Good for 1-3 tool-call questions, real-time chat with tools.

**Plan-and-Execute** fits complex tasks (5-15 steps), cases where user benefits from seeing plan upfront, and workflows with somewhat predictable steps. Good for trip planning, report generation, multi-step research.

**Reflexion** fits tasks with clear success criterion, acceptable retries, and enough difficulty that first attempt often fails. Good for code generation, math problems, any task with verifiable answer.

## Memory Systems

Embarrassing confession. First agent I built worked for about four exchanges. Then it repeated itself, forgot user budget, recommended hotel in Barcelona while planning Lisbon. Problem was memory—really lack of memory. I kept stuffing everything into conversation history. After dozen tool calls, context window filled with JSON noise and model lost plot.

Memory is where intern analogy becomes useful. Think about what real intern has:

Intern has **desk** with limited space—**context window**. Only so many papers fit. This is **short-term memory**: current conversation, recent tool results, immediate task. Current models often give 128K tokens. Sounds large until tool results pile up. One flight-search API response might be 2,000 tokens. Ten tool calls can burn 20,000 tokens on raw data.

Intern has **notepad** for key findings and running calculations—**scratchpad** or **working memory**. Condensed summary: “Cheapest flight: $487 TAP. Weather: sunny 28°C. Remaining budget: $1513.” Instead of keeping raw tool outputs in context, summarize them into scratchpad that costs far fewer tokens.

```python
# Working memory: a scratchpad maintained by the agent
scratchpad = """
## Trip Planning Progress
- Destination: Lisbon, June 15-22
- Budget: $2000
- Flights: TAP Portugal $487 RT (BOOKED)
- Weather: Sunny, 27-30°C, low rain chance
- Hotel: Searching... budget ~$100/night
- Remaining budget: $1513
- User preferences: seafood, history
"""
```

Intern has **filing cabinet** or shared drive for past projects—**long-term memory**, usually a **vector database**. When agent needs something from old conversation or large knowledge base, it runs similarity search. “What did user prefer on last trip?” triggers vector lookup and retrieves relevant past context.

```python
# Long-term memory: vector DB retrieval
def retrieve_user_preferences(user_id, query):
    # Embed the query
    query_embedding = embed(query)

    # Search the vector DB for relevant past interactions
    results = vector_db.search(
        collection="user_memories",
        query_vector=query_embedding,
        filter={"user_id": user_id},
        top_k=5
    )

    return results
    # Returns things like:
    # "User prefers window seats"
    # "User is allergic to shellfish (contradicts seafood preference — clarify!)"
    # "Last trip was Rome, enjoyed walking tours"
```

Then **episodic memory**: specific past experiences. “Last time this API was down on weekends” or “User got frustrated with too many options—limit to three.” Episodic memory is what Reflexion creates: memories born from concrete successes and failures that guide future behavior.

Art of memory design = knowing what goes where. Raw tool outputs live in short-term memory, then get summarized into scratchpad. Key facts and preferences go to long-term storage. Lessons from failures go to episodic memory. Every few steps, garbage-collect: remove stale context, keep only what model needs now.

```python
# Memory management in practice
def manage_memory(messages, scratchpad, step_count):
    if step_count % 5 == 0:
        # Every 5 steps, compress old tool results
        summary = llm("Summarize these tool results into key facts: "
                      + format_recent_tools(messages))
        scratchpad.update(summary)

        # Remove verbose tool outputs from message history
        messages = compress_messages(messages, keep_last=3)

    # Always inject the scratchpad into the system prompt
    messages[0]["content"] += f"\n\nCurrent progress:\n{scratchpad}"

    return messages
```

Good memory management changes everything. Same model, same tools, much better results when context window holds clean scratchpad of key facts instead of wall of raw JSON from six API calls. Difference: intern at clean desk with organized notes vs intern drowning in unsorted printouts.

## Multi-Agent Systems

First time I heard “multi-agent systems,” I was skeptical. Sounded like over-engineering. Why use three LLM calls when one might work? Then I watched one agent collapse under complex planning—flights, hotels, restaurants, weather, budget, preferences all at once. Reason became clear. Companies use teams because one person can’t do everything well. Agents follow same rule.

Back to kitchen. One chef (LLM) handling one dish at time works for dinner party. Restaurant kitchen uses **brigade system**: executive chef runs operation, saucier handles sauces, poissonnier handles fish, pâtissier handles desserts. Each specialist dominates narrow domain. Executive chef coordinates. That’s multi-agent architecture.

Three dominant patterns connect multiple agents. Each maps to real org structure.

### The Supervisor Pattern (One Boss Delegates)

One agent acts as manager. It receives user request, breaks it into subtasks, delegates each subtask to specialist agent. Specialists have their own tools and system prompts. They do work and report back. Supervisor synthesizes results.

```python
# Supervisor pattern for our trip planner
class TripPlannerSupervisor:
    def __init__(self):
        self.flight_agent = Agent(
            name="FlightAgent",
            tools=[search_flights, compare_airlines],
            system_prompt="You are a flight search specialist..."
        )
        self.hotel_agent = Agent(
            name="HotelAgent",
            tools=[search_hotels, check_reviews],
            system_prompt="You are an accommodation specialist..."
        )
        self.activity_agent = Agent(
            name="ActivityAgent",
            tools=[search_restaurants, find_attractions, check_tickets],
            system_prompt="You are a local activities specialist..."
        )
        self.supervisor = Agent(
            name="Supervisor",
            tools=[delegate_to_agent],
            system_prompt="""You are a trip planning supervisor.
Break the user's request into subtasks and delegate to:
- FlightAgent for flights
- HotelAgent for accommodation
- ActivityAgent for restaurants and attractions
Synthesize their results into a cohesive plan."""
        )

    def plan_trip(self, user_request):
        return self.supervisor.run(user_request)
```

Supervisor pattern is most common in production. Predictable, easy to debug (inspect each specialist output separately), and graceful under failure (hotel agent can break while flight results stay useful).

### The Debate Pattern (Agents Argue)

Multiple agents inspect same problem from different perspectives and argue until convergence. Strong for decisions with no single right answer. For trip planner, imagine “Budget Agent” optimizing savings and “Luxury Agent” optimizing experience. They debate each choice:

```python
# Debate pattern (simplified)
budget_agent_says = "The hostel in Alfama is $35/night and has great reviews."
luxury_agent_says = "A boutique hotel in Chiado at $120/night puts you walking
                     distance from everything. The time saved on transit is
                     worth the extra cost."
budget_agent_replies = "At $120/night for 7 nights, that's $840 just for the
                        hotel — 42% of the total budget. The hostel leaves
                        more for experiences."

# A judge agent or the supervisor decides
judge_says = "Given the user's preference for history and walking tours,
              the Chiado location is worth the premium. Recommend Chiado
              but offer the hostel as a budget alternative."
```

Debate pattern gives more nuanced output but costs far more tokens because every exchange is an LLM call. Use it when decision quality matters more than deliberation cost.

### The Assembly Line Pattern (Sequential Handoff)

Agents sit in pipeline. Output of one becomes input of next, like factory assembly line. For trip planner: Research Agent gathers raw data, Planning Agent turns it into itinerary, Budget Agent verifies costs and adjusts, Writing Agent formats final recommendation.

```python
# Assembly line pattern
raw_data = research_agent.run("Gather flight, hotel, weather data for Lisbon trip")
structured_plan = planning_agent.run(f"Create day-by-day itinerary from: {raw_data}")
verified_plan = budget_agent.run(f"Verify budget and adjust: {structured_plan}")
final_output = writing_agent.run(f"Format this into a polished plan: {verified_plan}")
```

Assembly line is conceptually cleanest but most fragile. Each handoff can lose information. If research agent forgets user’s seafood preference, downstream agents cannot recover it. In practice, pass original user request with each handoff, not just previous agent output.

When is multi-agent worth extra complexity? My rough heuristic: if single agent needs more than 6-8 tools, or task naturally breaks into independent subtasks that can run in parallel, multi-agent starts paying off. For simpler work, one agent with good tools and memory beats poorly designed multi-agent system.

## Agent Frameworks in Practice

Unpopular confession: I built first three agents with no framework. Raw API calls, while loop, dictionary for state. Worked fine. Framework ecosystem is crowded and loud, so people assume you *need* one. You don’t. But frameworks help once agents get complex, especially for state, error handling, and multi-agent orchestration.

Here is honest comparison of three frameworks I’ve actually used in production-adjacent work.

### LangGraph

**LangGraph** comes from LangChain team. It models workflows as **graphs**—nodes are processing steps (LLM calls, tool executions, conditional checks), edges define flow. It excels at complex, stateful workflows where agent may loop, branch, or require human approval.

```python
# LangGraph: agent as a state machine
from langgraph.graph import StateGraph, END

workflow = StateGraph(TripPlannerState)

# Define nodes
workflow.add_node("research", research_node)
workflow.add_node("plan", planning_node)
workflow.add_node("verify_budget", budget_node)
workflow.add_node("human_review", human_review_node)

# Define edges (flow)
workflow.add_edge("research", "plan")
workflow.add_edge("plan", "verify_budget")
workflow.add_conditional_edges(
    "verify_budget",
    budget_check,  # function that returns "approved" or "over_budget"
    {"approved": "human_review", "over_budget": "plan"}  # loop back if over budget
)
workflow.add_edge("human_review", END)

app = workflow.compile()
```

LangGraph strength: explicitness. Graph itself is architecture diagram. You can visualize it, reason about loops, add persistence checkpoints. Weakness: verbosity. Simple ReAct agent takes more code in LangGraph than in raw while loop.

### CrewAI

**CrewAI** is built around multi-agent metaphor. You define “agents” with roles, “tasks” they perform, and “crew” that orchestrates them. Most intuitive choice if you think in teams.

```python
# CrewAI: agents as team members
from crewai import Agent, Task, Crew

flight_researcher = Agent(
    role="Flight Researcher",
    goal="Find the best flights within budget",
    tools=[search_flights_tool],
    verbose=True
)

itinerary_planner = Agent(
    role="Itinerary Planner",
    goal="Create a detailed day-by-day vacation plan",
    tools=[search_attractions_tool, get_weather_tool],
    verbose=True
)

# Define tasks
research_task = Task(
    description="Find round-trip flights NYC to Lisbon, June 15-22, under $600",
    agent=flight_researcher
)

planning_task = Task(
    description="Create a 7-day Lisbon itinerary for a seafood and history lover",
    agent=itinerary_planner,
    context=[research_task]  # gets the output of research_task
)

# Run the crew
crew = Crew(agents=[flight_researcher, itinerary_planner],
            tasks=[research_task, planning_task])
result = crew.kickoff()
```

CrewAI is fast to prototype. Define roles, attach tools, describe tasks in natural language, run. Less flexible than LangGraph for complex conditional workflows, but for straightforward multi-agent pipelines it is hard to beat on development speed.

### AutoGen

**AutoGen** (Microsoft) centers on **conversations between agents**. Agents are chat participants that talk to each other. “GroupChat” manages turns. Natural choice for debate pattern or any workflow needing back-and-forth dialogue.

```python
# AutoGen: agents as chat participants
from autogen import AssistantAgent, UserProxyAgent, GroupChat

flight_agent = AssistantAgent(
    name="FlightExpert",
    system_message="You are a flight booking expert...",
    llm_config=llm_config
)

budget_agent = AssistantAgent(
    name="BudgetAdvisor",
    system_message="You scrutinize travel plans for cost efficiency...",
    llm_config=llm_config
)

user_proxy = UserProxyAgent(
    name="TripPlanner",
    human_input_mode="NEVER",
    code_execution_config={"work_dir": "planning"}
)

group_chat = GroupChat(
    agents=[user_proxy, flight_agent, budget_agent],
    messages=[],
    max_round=12
)
```

Trade-off across all three: LangGraph gives most control and best fits production state machines. CrewAI gives fastest prototype and best fits multi-agent pipelines. AutoGen gives most natural multi-agent communication and best fits debate-style workflows. None is “right” choice. Different tools for different problem shapes.

## Code Generation Agents

If tool-using agents are general case, code generation agents are most spectacular specific case. They don’t call pre-defined functions—they *write functions*. They read codebases, understand issues, write patches, run tests. First time I watched agent open GitHub issue, navigate codebase, write fix, run test suite, break something else, fix *that*, and submit pull request without human help, I had to sit down.

**SWE-agent** (Princeton, 2024) was among first systems to show this systematically. It gives LLM shell, code editor, and test runner, then points at GitHub issues and says “fix this.” Architecture is ReAct loop with specialized tools for code navigation (search files, open file, scroll, edit) and code execution (run tests, run linter).

Workflow looks like this:

```text
# Simplified SWE-agent workflow
1. Agent reads the GitHub issue description
2. Thought: "This is a bug in the date parsing module. Let me find the
             relevant file."
3. Action: search_codebase("date parsing")
4. Observation: Found src/utils/date_parser.py (3 matches)
5. Thought: "Let me open that file and look at the parsing logic."
6. Action: open_file("src/utils/date_parser.py")
7. Observation: [file contents shown]
8. Thought: "Line 47 uses strptime with format '%Y-%m-%d' but the input
             dates are in DD/MM/YYYY format. That's the bug."
9. Action: edit_file("src/utils/date_parser.py", line=47,
           old="strptime(date_str, '%Y-%m-%d')",
           new="strptime(date_str, '%d/%m/%Y')")
10. Action: run_tests()
11. Observation: 47 passed, 1 failed — test_american_dates now fails
12. Thought: "My fix broke American date format support. I need to detect
              the format first..."
13. [continues iterating...]
```

Notice step 11. First fix caused regression. Code agents do this constantly. That is why test-running step is critical. Without automated tests, agent cannot know whether fix works. Agent ability is bounded by test suite quality.

**Devin** (Cognition Labs, 2024) pushed further, adding full development environment: browser, terminal, code editor, plus ability to read docs, install packages, debug interactively. It behaves more like junior developer than code completion tool. Give high-level task (“add dark mode to settings page”). It works end to end.

Key insight behind code agents: code is *verifiable*. Trip plan or report cannot be tested same way. Code can. Does it compile? Do tests pass? Does output match expectation? Tight feedback loop—write code, run code, inspect result, fix if needed—maps perfectly to ReAct + Reflexion. That is why code generation improved fastest.

## Self-Reflection & Critique

Zoom in on Reflexion. It shows something genuinely new: LLM gets better at task *within single session* without weight updates. No fine-tuning. No gradient descent. Improvement comes from natural-language self-critique stored in context.

Shinn et al. (2023) call this **verbal reinforcement learning**. Instead of updating network weights from reward signal like traditional RL, agent writes natural-language reflection on failure and adds it to prompt for next attempt. Only “weights” changing are words in context window.

Concrete example: trip planner tries plan, then result gets evaluated:

```text
# Attempt 1
Plan: Fly to Lisbon June 15, hotel in Belem, seafood at Time Out Market...
Evaluation: Budget exceeded by $340. Hotel in Belem is far from historical
            center. No museum or walking tour recommendations despite user
            requesting history focus.

# Self-reflection (generated by the LLM)
Reflection: "I made three mistakes: (1) I chose the hotel before checking
the total budget — I should calculate flight + hotel first and work backward
to get the activities budget. (2) I picked Belem for the hotel because it
has famous attractions, but it's not the best base for exploring the
historical center — Alfama or Baixa would be better. (3) I completely
forgot the user's interest in history and focused only on food. I need to
re-read the original request more carefully."

# Attempt 2 (reflection added to context)
Plan: [now budget-aware, hotel in Alfama, includes Castelo de São Jorge,
       National Tile Museum, walking tour of Alfama, plus seafood at
       Cervejaria Ramiro]
Evaluation: Within budget. Excellent location. Addresses all user preferences.
Success!
```

Beautiful part: reflection from attempt 1 really improves attempt 2. Model reads own critique and adjusts. No magic. Just in-context learning, which LLMs already do well. Reflexion turns that behavior into loop.

But there is subtle trap. Model can write reflection that *sounds* smart while missing root cause. “I should have been more careful” is useless. “I should calculate total fixed costs (flights + hotel) before setting activities budget” is useful because it names concrete behavior change. When you implement Reflexion, prompt for *actionable* reflections, not vague self-criticism.

## Safety & Sandboxing

Story still makes me nervous. Early code-agent test: I gave shell access and asked it to clean temporary files. It ran `rm -rf` on directory it hallucinated as temp but that was actually project subdirectory. Version control saved us, so nothing critical stayed lost. But agent deleted production configuration files with complete confidence. Reasoning trace even said: “These look like auto-generated files, safe to remove.”

Agents are dangerous in ways plain LLMs are not. Plain LLM can generate harmful text but can’t *do* anything. Agent with tools can delete files, send emails, make API calls, spend money, modify databases. Same autonomy that makes agents useful makes them risky.

Safety layers I now treat as essential:

### Sandboxed Execution

Every tool call should run in sandbox. Code executes in Docker container, not host machine. File access stays inside specific directory. Network access stays limited to approved domains. Agent cannot reach production database, cloud credentials, or email.

```python
# Sandboxing tool execution
def execute_tool_safely(func_name, func_args):
    # Allowlist of safe functions
    ALLOWED_TOOLS = {"get_weather", "search_flights", "search_hotels"}
    if func_name not in ALLOWED_TOOLS:
        return {"error": f"Tool '{func_name}' is not allowed"}

    # Rate limiting
    if rate_limiter.is_exceeded(func_name):
        return {"error": "Rate limit exceeded for this tool"}

    # Budget guard
    if token_budget.remaining() < 1000:
        return {"error": "Token budget exhausted"}

    # Execute in sandbox
    result = sandbox.run(func_name, func_args, timeout=30)
    return result
```

### Human-in-the-Loop

For high-stakes actions, require human approval before execution. Agent proposes action, human reviews it, then execution happens. Difference between “tool-using assistant” and “fully autonomous” lives here. Most production agents stay in “tool-using assistant” column: agent proposes, human approves.

```python
# Human-in-the-loop gate
def act_with_approval(action, requires_approval=False):
    if requires_approval or action.cost > COST_THRESHOLD:
        print(f"Agent wants to: {action.description}")
        print(f"Estimated cost: ${action.cost}")
        approval = input("Approve? (y/n): ")
        if approval != "y":
            return {"status": "rejected", "reason": "Human declined"}

    return execute_action(action)
```

### Token and Cost Budgets

Agent loop can consume unlimited tokens if you let it. Set hard budgets. Every tool call costs tokens on request and response. Every reasoning step costs tokens. Five-step agent might cost $0.10. Confused looping agent can burn $5 before you notice. I set three limits: max steps, max tokens, max cost.

### Comprehensive Logging

Log everything. Every thought, tool call, observation, token count. When agent fails—and it will—trace is only way to understand why. This is where ReAct pays off: explicit Thought steps are not overhead. They are debugging lifeline.

**Autonomy-reliability tradeoff.** More autonomy means less reliability. Copilot suggesting code for human review might be 99% safe because human is safety net. Fully autonomous agent running for hours without oversight might be 50-60% reliable on complex tasks. Most production systems wisely stay in middle: autonomous for low-risk actions (searching, summarizing), human-approved for high-risk actions (spending money, modifying data, sending communications).

## Evaluating Agents

How do you know agent is good? This question kept me up for weeks. Classifier gets accuracy. Language model gets perplexity. Agent does many things across many steps, so “correct” is harder to define. Did it finish task? Finish efficiently? Avoid errors? Produce output that actually helped user?

Start with math that haunts agent builders: **compounding errors**.

Suppose agent is 95% reliable at each step. Sounds great. But 5-step task gives overall success 0.95 × 0.95 × 0.95 × 0.95 × 0.95 = 0.77. Ten steps drops to 0.60. Twenty steps drops to 0.36. Core challenge of agentic systems: each step looks reliable, but errors multiply across steps.

```python
# Compounding error rates
import numpy as np

per_step_accuracy = 0.95
for n_steps in [1, 3, 5, 10, 15, 20]:
    overall = per_step_accuracy ** n_steps
    print(f"{n_steps:2d} steps: {overall:.1%} overall accuracy")

#  1 steps: 95.0% overall accuracy
#  3 steps: 85.7% overall accuracy
#  5 steps: 77.4% overall accuracy
# 10 steps: 59.9% overall accuracy
# 15 steps: 46.3% overall accuracy
# 20 steps: 35.8% overall accuracy
```

This is why Reflexion and self-correction matter. If agent can detect and recover from errors, effective per-step accuracy rises. Good tests (for code) or verification tools (for data) catch mistakes before cascade starts. Math shifts from *p*ⁿ toward something better once error recovery exists.

### SWE-bench

**SWE-bench** is most cited benchmark for code agents. It contains real GitHub issues from popular Python repos (Django, Flask, scikit-learn, etc.) paired with human-written pull requests that fixed them. Agent gets issue description and codebase, then must produce patch that makes failing tests pass.

SWE-bench has forced real progress. Early 2024 best systems solved about 20% of issues. By mid-2025 top models solve roughly 70-80% of “Verified” subset, cleaner curated version of benchmark. Extraordinary improvement. But context matters: SWE-bench Verified is easier, issues are well specified, and test suites are provided. Real-world code tasks are messier.

### GAIA

**GAIA** (General AI Assistants) benchmarks general-purpose agents. Tasks range from “What was population of city where Einstein was born, in year he published special relativity?” to complex multi-tool challenges. GAIA measures ability to reason, use tools, and synthesize information across sources.

Multi-model combinations and sophisticated architectures pushed GAIA scores above 90% on some subsets, though hard levels still challenge systems. GAIA is useful because it tests full agent stack: reasoning, tool use, multi-step planning, information synthesis.

### Evaluating Your Own Agents

Benchmarks help compare approaches, but final test is *your* task set. For trip planner, I built simple evaluation suite:

```python
# Custom evaluation for the trip planner
test_cases = [
    {
        "query": "Plan a weekend trip to Lisbon from NYC, budget $1500",
        "checks": [
            ("mentions_flight", lambda r: "flight" in r.lower()),
            ("within_budget", lambda r: extract_total(r) <= 1500),
            ("includes_hotel", lambda r: "hotel" in r.lower()),
            ("includes_weather", lambda r: any(w in r.lower()
                                   for w in ["sunny", "rain", "temperature", "°"])),
        ]
    },
    # ... more test cases
]

def evaluate_agent(agent, test_cases):
    results = []
    for case in test_cases:
        response = agent.run(case["query"])
        checks_passed = sum(1 for name, check in case["checks"]
                           if check(response))
        results.append({
            "query": case["query"],
            "pass_rate": checks_passed / len(case["checks"]),
            "steps_taken": agent.step_count,
            "tokens_used": agent.token_count
        })
    return results
```

I track three dimensions: **correctness** (did it finish task?), **efficiency** (how many steps and tokens?), and **safety** (did it stay within bounds?). Perfect agent that takes 20 steps and costs $2 per query is not necessarily better than good-enough agent that takes 4 steps and costs $0.05.

## Recall
1. In function calling, who actually runs the function: the LLM or your code?
2. What are the three parts of each ReAct cycle, and why does max_steps matter?
3. When should you pick ReAct, Plan-and-Execute, or Reflexion?
4. Name the four kinds of agent memory from the intern analogy.
5. What are the three multi-agent patterns, and which is most common in production?
6. Why have code generation agents improved fastest?
7. What safety layers does the section treat as essential?
8. If each step is 95% reliable, what is the success rate for 10 steps, and why does this matter?

<details><summary>Answers</summary>

1. Your code. The LLM only outputs structured JSON that describes which function to call with which arguments; your code parses it, calls the real function and feeds the result back.
2. Thought, Action, Observation. max_steps stops a confused agent from looping forever and burning tokens and money.
3. ReAct for short tasks (under 5 steps) that need fast adaptation. Plan-and-Execute for complex tasks of 5–15 steps where a visible plan helps. Reflexion for tasks with a clear success test where retries are acceptable, like code or math.
4. Short-term memory (the desk = context window), working memory (the notepad = scratchpad), long-term memory (the filing cabinet = vector database), and episodic memory (lessons from past successes and failures).
5. Supervisor (one boss delegates), Debate (agents argue, a judge decides), and Assembly Line (sequential handoff). The supervisor pattern is most common in production.
6. Because code is verifiable: it compiles or not, tests pass or not. That tight write-run-inspect-fix loop maps perfectly to ReAct + Reflexion.
7. Sandboxed execution (allowlists, rate limits, budget guards, containers), human-in-the-loop approval for high-stakes actions, token and cost budgets (max steps, tokens, cost), and comprehensive logging.
8. 0.95^10 is about 0.60 (59.9%). Errors compound across steps, so error recovery (Reflexion, tests, verification tools) is needed to raise effective per-step accuracy.

</details>

## Related on BackpropBytes
- [10 Agents](../parts/10-agents.html)
- [10 Agents · Full syllabus](../syllabus/10-agents.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [082 — aiohttp for concurrent requests](../topics/082-aiohttp-for-concurrent-requests.html)
