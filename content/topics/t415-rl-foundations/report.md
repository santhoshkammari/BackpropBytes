# RL foundations

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Reinforcement Learning, Simulation & Embodied AI
**Status:** done
**Method:** primary sources first (Sutton & Barto, Auer et al., Bubeck & Cesa-Bianchi, the X long read), cross-checked against the product page of each idea

This is the foundation the rest of the reinforcement-learning material stands on: the problem, the bandit as the smallest case, the MDP as the model, value functions and the Bellman equations as the language, dynamic programming as the exact solution when the model is known, and Monte Carlo / temporal-difference methods as the solution when it is not.

## The RL problem

Reinforcement learning (RL) is learning by interacting: the learner (the **agent**) takes an action, the world (the **environment**) answers with a new situation and a scalar reward, and the agent adjusts its behaviour to get more reward. This is the agent-environment interface of Sutton & Barto (2018, §3.1):

- **state** `S_t ∈ S` - what the agent sees now;
- **action** `A_t ∈ A(s)` - what it can do;
- **reward** `R_{t+1} ∈ R ⊂ ℝ` - the number it gets next;
- **policy** `π(a|s)` - the probability of each action in each state (deterministic `a = π(s)` is the special case).

One time step later the agent is in `S_{t+1}` and has `R_{t+1}`. The trajectory is `S_0, A_0, R_1, S_1, A_1, R_2, ...`.

<figure class="dg">
<svg viewBox="0 0 480 184" role="img" aria-label="The agent-environment loop. The agent sends an action to the environment, which returns the next state and a reward. The goal is to maximize the discounted return G.">
<defs><marker id="r415a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="40" y="48" width="140" height="56" rx="8"/>
<text x="110" y="74" text-anchor="middle">agent</text>
<text class="s m" x="110" y="92" text-anchor="middle">policy π(a|s)</text>
<rect class="bx" x="300" y="48" width="140" height="56" rx="8"/>
<text x="370" y="74" text-anchor="middle">environment</text>
<text class="s m" x="370" y="92" text-anchor="middle">dynamics p(s′, r | s, a)</text>
<path class="la" d="M180,64 H298" marker-end="url(#r415a)"/>
<text class="s" x="240" y="56" text-anchor="middle">action aₜ</text>
<path class="ln" d="M300,88 H182" marker-end="url(#r415a)"/>
<text class="s" x="240" y="108" text-anchor="middle">state sₜ₊₁, reward rₜ₊₁</text>
<text class="s m" x="240" y="146" text-anchor="middle">return Gₜ = rₜ₊₁ + γrₜ₊₂ + γ²rₜ₊₃ + ···</text>
<text class="s ok" x="240" y="170" text-anchor="middle">the only training signal is the reward</text>
</svg>
<figcaption>The whole problem in one picture: the agent's policy produces actions, the environment produces states and rewards, and the policy must improve from that feedback.</figcaption>
</figure>

### Return and the reward hypothesis

A single reward is not the goal; the goal is the **return**, the accumulated reward. For a finite horizon `T`, the undiscounted return is `G_t = R_{t+1} + R_{t+2} + ... + R_T`. For continuing tasks, or to value near rewards more, we use the **discounted return**

`G_t = R_{t+1} + γR_{t+2} + γ²R_{t+3} + ... = Σ_{k=0}^{∞} γᵏ R_{t+k+1}`, with `0 ≤ γ ≤ 1`.

`γ < 1` makes the sum finite for bounded rewards, and it encodes "a reward now is worth more than the same reward later." `γ = 0` is myopic, `γ → 1` is far-sighted.

Sutton & Barto state the **reward hypothesis**: "That all of what we mean by goals and purposes can be well thought of as the maximization of the expected value of the cumulative sum of a received scalar signal (called reward)." The reward is how we say *what* we want, not *how* to do it - rewarding subgoals invites reward hacking (the chess agent that takes pieces but loses the game).

### Why RL is its own problem

| | supervised learning | reinforcement learning |
|---|---|---|
| feedback | the correct label for every input | a scalar reward, often delayed |
| data | fixed i.i.d. dataset | the agent generates its own, and the distribution shifts as the policy changes |
| goal | minimize prediction error | maximize cumulative reward |
| exploration | not needed | essential - the agent must try things to learn |

Three difficulties make RL hard beyond supervised learning:

1. **Credit assignment** - was the loss due to move 12 or move 37? Rewards can arrive long after the actions that caused them.
2. **Exploration vs exploitation** - the agent must balance playing the best-known action with trying actions that might be better. This is the whole subject of the bandit sections.
3. **Non-stationary data** - the policy changes while learning, so the data distribution changes with it.

The objective is a policy `π` that maximizes expected return, `J(π) = E_π[G_0]`. Under the reward hypothesis, this is the general statement of the RL problem.

Pramod Goyal's X long read "Reinforcement Learning from scratch #1" builds the same picture from a maze: states, actions, rewards, the Markov property, then value functions and the Bellman equation. It is a useful informal companion to Sutton & Barto.

## Bandit algorithms: UCB, Thompson sampling, regret

The **multi-armed bandit** is the smallest RL problem: `K` arms, no state, no transitions. Arm `i` returns a reward drawn i.i.d. from a distribution `ν_i` with mean `μ_i`. The agent pulls one arm per round and wants the most total reward.

Everything that matters is already here: exploration, exploitation, and how to measure a policy.

### Regret

Let `μ* = max_i μ_i`, `Δ_i = μ* - μ_i`, and `T_i(n)` be the number of pulls of arm `i` in `n` rounds. The **expected regret** is

`R_n = nμ* - E[Σ_{t=1}^n X_t] = Σ_i Δ_i E[T_i(n)]`.

The **pseudo-regret** replaces the random reward by the mean of the chosen arm: `R̄_n = Σ_i Δ_i E[T_i(n)]`. Regret is the price of not knowing which arm is best; a policy is good if regret grows slowly.

### Simple strategies

- **ε-greedy** - with probability `1-ε` play the best empirical mean, otherwise a random arm. With fixed `ε` it never stops exploring, so its regret is linear. With `ε_t = K/(d²t)` Auer et al. (2002) prove logarithmic regret `O(K ln n / d²)` for `d < min_i Δ_i` - but the constant depends on a gap the agent does not know.
- **Optimistic initial values** - start every arm's estimate high; the agent explores because everything looks worse than it expected. Simple, good for stationary problems only.
- **Softmax / gradient bandits** - play arm `i` with probability proportional to `exp(H_i)` and update the preferences `H_i` by gradient ascent on expected reward.

### UCB1

The **upper confidence bound** idea: be optimistic. Each arm's plausible mean is `x̄_i + c√(ln t / n_i)`, where `x̄_i` is its average, `n_i` its pull count, and `t` the total pulls so far. Pull the arm with the largest upper bound:

`A_t = argmax_i [ x̄_i(t) + √(2 ln t / n_i(t)) ]`.

An arm with few pulls has a wide interval, so it gets tried even if its mean looks low; a well-sampled arm gets a narrow interval and has to compete on its mean. This is "optimism in the face of uncertainty."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three arms drawn as bars with a mean dot and an upper confidence cap. Arm 1 has many pulls and a narrow cap, arm 2 a moderate cap, arm 3 few pulls and a wide cap. UCB picks arm 3 because its upper bound is highest, even though its mean is not.">
<text class="h" x="24" y="22">UCB: pick the highest upper bound</text>
<path class="ln" d="M40,200 H450"/>
<rect class="bx" x="90" y="120" width="40" height="80"/>
<circle class="fa" cx="110" cy="120" r="4"/>
<path class="ln" d="M110,120 V112"/>
<path class="ln" d="M102,112 H118"/>
<text class="s m" x="84" y="124" text-anchor="end">x̄₁</text>
<rect class="bx" x="220" y="96" width="40" height="104"/>
<circle class="fa" cx="240" cy="96" r="4"/>
<path class="ln" d="M240,96 V84"/>
<path class="ln" d="M232,84 H248"/>
<text class="s m" x="214" y="100" text-anchor="end">x̄₂</text>
<rect class="bx" x="350" y="128" width="40" height="72"/>
<circle class="fa" cx="370" cy="128" r="4"/>
<path class="ln" d="M370,128 V72"/>
<path class="ln" d="M362,72 H378"/>
<text class="s m" x="344" y="132" text-anchor="end">x̄₃</text>
<text class="s ac" x="370" y="62" text-anchor="middle">largest bound → play</text>
<text class="s m" x="110" y="220" text-anchor="middle">arm 1</text>
<text class="s m" x="240" y="220" text-anchor="middle">arm 2</text>
<text class="s m" x="370" y="220" text-anchor="middle">arm 3</text>
<text class="s m" x="110" y="238" text-anchor="middle">many pulls, narrow</text>
<text class="s m" x="370" y="238" text-anchor="middle">few pulls, wide</text>
</svg>
<figcaption>The whisker is the confidence bonus √(2 ln t / nᵢ). Arm 3 has the highest upper bound even though its mean is not the highest, so UCB explores it.</figcaption>
</figure>

**Theorem (Auer, Cesa-Bianchi & Fischer 2002, UCB1).** For `K` arms with rewards in `[0,1]` and any `n`,

`E[R_n] ≤ 8 Σ_{i: μ_i < μ*} (ln n)/Δ_i + (1 + π²/3) Σ_{i=1}^{K} Δ_i`.

So UCB1 has logarithmic instance-dependent regret, and therefore `O(√(nK ln n))` worst-case regret. UCB2 and `α`-UCB tune the leading constant closer to the optimal `1/KL`; MOSS (Audibert & Bubeck 2009) removes the extra `ln n` and attains the minimax rate.

### Thompson sampling

**Thompson sampling** (Thompson 1933) is Bayesian: keep a posterior over each arm's mean, draw one sample from each posterior, and play the arm with the highest sample:

`θ_i ~ posterior_i`, then `A_t = argmax_i θ_i`.

For Bernoulli arms with a `Beta(1,1)` prior, arm `i` with `a_i` successes and `b_i` failures has posterior `Beta(a_i + 1, b_i + 1)`; sampling is two lines of NumPy. It is "probability matching": the chance of playing an arm equals the posterior probability that it is the best arm. Exploration happens automatically, and it is very hard to beat in practice.

```python
import numpy as np
rng = np.random.default_rng(0)
a = np.ones(K); b = np.ones(K)          # Beta(1,1) prior per arm
for t in range(T):
    theta = rng.beta(a, b)              # one sample per arm
    i = int(np.argmax(theta))           # play the best sample
    r = rng.binomial(1, p[i])           # Bernoulli reward with true mean p[i]
    a[i] += r; b[i] += 1 - r            # posterior update
```

Regret:

- Agrawal & Goyal (2012) proved the first logarithmic bound: for Bernoulli bandits `O((Σ_i 1/Δ_i²) ln T)`.
- Kaufmann, Korda & Munos (2012) showed it is asymptotically optimal: it matches the Lai-Robbins lower bound, the same limit any consistent policy must pay.
- There is no free lunch in the worst case: any policy has an instance with regret `Ω(√(nK))` (Bubeck & Cesa-Bianchi 2012, Chapter 3).

### Regret bounds in one place

| setting | result |
|---|---|
| any consistent policy (stochastic) | `lim inf R_n / ln n ≥ Σ_{i: Δ_i>0} Δ_i / KL(ν_i ‖ ν*)` (Lai & Robbins 1985) |
| UCB1 | `O(Σ ln n/Δ_i)` and `O(√(nK ln n))` (Auer et al. 2002) |
| MOSS | `O(√(nK))` - minimax optimal (Audibert & Bubeck 2009) |
| Thompson sampling | `O(Σ ln T/Δ_i²)`, asymptotically the Lai-Robbins bound |
| adversarial bandits, EXP3 | `O(√(nK ln K))` (Auer et al. 2002b) |

The two regimes matter: instance-dependent bounds (`ln n`) say "learn the best arm fast on an easy instance"; minimax bounds (`√(nK)`) say "do not blow up on the hard ones."

A different, optimal Bayesian answer exists for the discounted infinite-horizon bandit: the **Gittins index** (Gittins 1979) gives each arm an index based on its posterior and the optimal policy is to play the arm with the highest index. It is optimal for discounted Bayesian bandits, but it is not optimal for finite-horizon problems, and the index can be expensive to compute.

## Markov decision processes

The **Markov decision process (MDP)** adds state and transitions to the bandit. A finite MDP is `(S, A, p, γ)` (some texts write `(S, A, P, R, γ)`):

- `S` - state set;
- `A` - action set (or `A(s)` per state);
- `p(s′, r | s, a)` - the dynamics: probability of next state `s′` and reward `r` given state `s` and action `a`;
- `γ ∈ [0,1]` - the discount factor.

**The Markov property:** `P(S_{t+1} | S_t, A_t, S_{t-1}, A_{t-1}, ...) = P(S_{t+1} | S_t, A_t)`. The present state is enough to predict the future; the history adds nothing. This is a property of the *state representation*, not of the world - if the state is not Markov, stack enough history (e.g., four Atari frames) until it is.

The dynamics function `p` is the whole model. Everything else - transition probabilities `p(s′|s,a) = Σ_r p(s′,r|s,a)`, expected rewards `r(s,a) = Σ_{s′,r} r p(s′,r|s,a)` - is derived from it.

MDPs come in two flavours: **episodic** (the interaction ends in a terminal state, and the return is finite) and **continuing** (it goes on forever, and discounting keeps the return finite). A terminal state can be written as an absorbing state with zero reward, which lets one notation handle both.

If the agent does not observe the full state, the problem is a **partially observable MDP (POMDP)**: it sees observations `o` that depend on the hidden state. The Markov machinery still applies to a *belief* over states, at the cost of a much bigger state space.

The MDP is the standard formalization because it is general (everything from a game to a robot to an LLM sequence is framed as one) and because it makes the Bellman structure exact.

## Value functions

How good is it to be in a state? **Value functions** answer that question under a policy.

- **State value:** `v_π(s) = E_π[G_t | S_t = s]` - the expected return starting from `s` and following `π` forever.
- **Action value:** `q_π(s,a) = E_π[G_t | S_t = s, A_t = a]` - take `a` first, then follow `π`.
- **Advantage:** `A_π(s,a) = q_π(s,a) - v_π(s)` - how much better `a` is than the policy's average action in `s`. This is the signal policy-gradient methods use.

The two are connected by `v_π(s) = Σ_a π(a|s) q_π(s,a)`.

The **optimal** value functions are the best over all policies:

`v*(s) = max_π v_π(s)`, `q*(s,a) = max_π q_π(s,a)`.

For finite MDPs with `γ < 1` (or episodic tasks) there is always at least one **optimal policy** `π*`, and there is always a *deterministic* one. Knowing `q*` is enough to act optimally: `π*(s) = argmax_a q*(s,a)`. That is why so much of RL is about estimating `q*` - the policy is then free.

Value functions are expectations over many episodes, so they can be estimated by averaging returns (Monte Carlo), by bootstrapping from estimates (TD), or by solving the Bellman equations exactly when the model is known (DP).

## Bellman equations: expectation and optimality

The key property that makes RL tractable: the value of a state can be written recursively in terms of the values of successor states. No need to unroll infinitely many trajectories.

### The expectation equation (evaluate a policy)

`v_π(s) = Σ_a π(a|s) Σ_{s′,r} p(s′,r | s,a) [ r + γ v_π(s′) ]`.

In words: the value of `s` is the average over the policy's actions and the environment's transitions of the immediate reward plus the discounted value of where you land.

For the action value:

`q_π(s,a) = Σ_{s′,r} p(s′,r | s,a) [ r + γ Σ_{a′} π(a′|s′) q_π(s′,a′) ]`.

### The optimality equation (find the best policy)

`v*(s) = max_a Σ_{s′,r} p(s′,r | s,a) [ r + γ v*(s′) ]`,

`q*(s,a) = Σ_{s′,r} p(s′,r | s,a) [ r + γ max_{a′} q*(s′,a′) ]`.

The only change is `Σ_a π(a|s)` → `max_a`: whenever the agent chooses, it chooses the best action.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The Bellman backup tree for a state s. The policy picks action a1 or a2 with probability pi, each action leads to next states s-prime with probability p, and each leaf contributes reward plus gamma times its value. The values are averaged back to s.">
<defs><marker id="r415b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bxa" cx="240" cy="36" r="16"/>
<text x="240" y="41" text-anchor="middle">s</text>
<path class="ln" d="M240,52 L140,103" marker-end="url(#r415b)"/>
<path class="ln" d="M240,52 L340,103" marker-end="url(#r415b)"/>
<circle class="fa" cx="140" cy="110" r="7"/>
<circle class="fa" cx="340" cy="110" r="7"/>
<text class="s" x="126" y="114" text-anchor="end">a₁</text>
<text class="s" x="354" y="114">a₂</text>
<text class="s m" x="128" y="76" text-anchor="end">π(a|s)</text>
<path class="ln" d="M140,117 L90,176" marker-end="url(#r415b)"/>
<path class="ln" d="M140,117 L190,176" marker-end="url(#r415b)"/>
<path class="ln" d="M340,117 L290,176" marker-end="url(#r415b)"/>
<path class="ln" d="M340,117 L390,176" marker-end="url(#r415b)"/>
<circle class="bx" cx="90" cy="190" r="14"/>
<circle class="bx" cx="190" cy="190" r="14"/>
<circle class="bx" cx="290" cy="190" r="14"/>
<circle class="bx" cx="390" cy="190" r="14"/>
<text x="90" y="195" text-anchor="middle">s′</text>
<text x="190" y="195" text-anchor="middle">s′</text>
<text x="290" y="195" text-anchor="middle">s′</text>
<text x="390" y="195" text-anchor="middle">s′</text>
<text class="s m" x="104" y="150" text-anchor="end">P(s′|s,a)</text>
<text class="s" x="90" y="226" text-anchor="middle">r + γV(s′)</text>
<text class="s" x="190" y="226" text-anchor="middle">r + γV(s′)</text>
<text class="s" x="290" y="226" text-anchor="middle">r + γV(s′)</text>
<text class="s" x="390" y="226" text-anchor="middle">r + γV(s′)</text>
<text class="s ac" x="240" y="262" text-anchor="middle">V(s) = Σₐ π(a|s) Σₛ′ P(s′|s,a) [r + γV(s′)]</text>
<text class="s m" x="240" y="286" text-anchor="middle">optimality: replace Σₐ π(a|s) with maxₐ</text>
</svg>
<figcaption>A Bellman backup: average the reward plus discounted next value over actions (weighted by the policy) and transitions (weighted by the model). Optimality replaces the policy average with a max.</figcaption>
</figure>

### Why the equations have exactly one solution

Define the Bellman operator `𝓑` by the right-hand side. For two value functions `V, W`:

`‖𝓑V - 𝓑W‖∞ ≤ γ‖V - W‖∞`.

The max is 1-Lipschitz (`|max_a x_a - max_a y_a| ≤ max_a |x_a - y_a|`) and the expectation is an average (it cannot amplify), so the only factor is `γ`. For `γ < 1`, `𝓑` is a **γ-contraction**, and the Banach fixed-point theorem gives: `𝓑` has a unique fixed point, and the iterates `V_{k+1} = 𝓑V_k` converge to it from any starting `V_0`, with `‖V_k - V*‖∞ ≤ γᵏ‖V_0 - V*‖∞`.

That single fact is the engine of dynamic programming, value iteration, TD learning and Q-learning. For `γ = 1` it can fail - which is why continuing tasks need `γ < 1` or an absorbing terminal state.

## Dynamic programming

**Dynamic programming (DP)** is the case where the model `p` is fully known. It computes value functions by turning the Bellman equations into iterative updates.

### Policy evaluation (prediction)

Given `π`, solve the expectation equation by fixed-point iteration:

`V_{k+1}(s) ← Σ_a π(a|s) Σ_{s′,r} p(s′,r | s,a) [ r + γ V_k(s′) ]` for all `s`.

This converges to `v_π` because the expectation operator is a γ-contraction. (Equivalently, `v_π` solves the linear system `(I - γP_π) v_π = r_π`, which can be solved directly in `O(|S|³)` instead of iterating.)

### Policy improvement

Given `v_π`, make the policy greedy:

`π′(s) = argmax_a q_π(s,a) = argmax_a Σ_{s′,r} p(s′,r|s,a)[r + γv_π(s′)]`.

**Policy improvement theorem:** if `q_π(s, π′(s)) ≥ v_π(s)` for all `s`, then `v_{π′}(s) ≥ v_π(s)` for all `s` (and strictly if the first inequality is strict somewhere). The proof unrolls the definition: `v_π(s) ≤ q_π(s,π′(s)) = E[r + γv_π(S_{t+1})] ≤ E[r + γq_π(S_{t+1},π′(S_{t+1}))] ≤ ··· = v_{π′}(s)`.

If the greedy policy is no better than the old one, then `v_π` satisfies the Bellman optimality equation, so `π` is already optimal.

## Policy iteration and value iteration

The two classical ways to combine evaluation and improvement.

### Policy iteration

1. **Evaluate** `π` until `V ≈ v_π`.
2. **Improve** `π′(s) = argmax_a q_π(s,a)`.
3. Stop if `π′ = π`; otherwise repeat with `π′`.

Each new policy is strictly better unless it is optimal. A finite MDP has finitely many deterministic policies, so policy iteration terminates in finitely many steps, and it returns `π*` exactly. Each iteration is expensive because evaluation may take many sweeps (or a linear solve).

```python
def policy_iteration(P, R, gamma=0.99):
    pi = np.zeros(len(P), dtype=int)          # start with action 0 everywhere
    while True:
        V = np.zeros(len(P))
        for _ in range(100):                  # policy evaluation
            V = R[np.arange(len(P)), pi] + gamma * P[np.arange(len(P)), pi] @ V
        Q = R + gamma * P @ V                 # q_pi for every (s, a)
        new = Q.argmax(axis=1)                # policy improvement
        if (new == pi).all():
            return pi, V
        pi = new
```

### Value iteration

Skip the separate evaluation: apply the optimality equation directly, one sweep at a time.

`V_{k+1}(s) ← max_a Σ_{s′,r} p(s′,r|s,a) [ r + γV_k(s′) ]` for all `s`.

This is exactly `V_{k+1} = 𝓑V_k`, so it converges geometrically to `V*` at rate `γ`. When it stops, the greedy policy `argmax_a q_{V_k}(s,a)` is the answer. It is one loop instead of two, which is why it is the default tabular planner.

```python
V = np.zeros(n_states)
for _ in range(1000):
    Q = R + gamma * (P @ V)      # P[s,a,s'] and R[s,a]
    V = Q.max(axis=1)            # Bellman optimality backup
policy = Q.argmax(axis=1)
```

### Comparing them

| | policy iteration | value iteration |
|---|---|---|
| each step | full policy evaluation, then greedy improvement | one sweep of the optimality backup |
| convergence | finite, exact, often few iterations | geometric in `γ`, many sweeps |
| cost per sweep | `O(|S|²|A|)` for iterative evaluation, `O(|S|³)` for a solve | `O(|S|²|A|)` |
| best when | state space small, actions many | simple and anytime, the default |

Both are instances of **generalized policy iteration (GPI)**: evaluation makes the value consistent with the policy, improvement makes the policy greedy with respect to the value, and the two chase each other toward `(π*, V*)`. **Modified policy iteration** evaluates with a few sweeps instead of full convergence - the whole family interpolates between value iteration (one sweep) and policy iteration (full evaluation).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The generalized policy iteration loop. Policy pi is evaluated into value V-pi, and V-pi is used to greedily improve pi. The loop ends at the optimal pair pi-star and V-star. Policy iteration evaluates fully, value iteration one sweep.">
<defs><marker id="r415c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="50" y="66" width="150" height="50" rx="8"/>
<text x="125" y="96" text-anchor="middle">policy π</text>
<rect class="bx" x="280" y="66" width="150" height="50" rx="8"/>
<text x="355" y="96" text-anchor="middle">value Vπ</text>
<path class="la" d="M202,82 H278" marker-end="url(#r415c)"/>
<text class="s ac" x="240" y="74" text-anchor="middle">evaluate</text>
<text class="s m" x="240" y="112" text-anchor="middle">solve the Bellman expectation equation</text>
<path class="lo" d="M278,116 H204" marker-end="url(#r415c)"/>
<text class="s ok" x="240" y="136" text-anchor="middle">improve</text>
<text class="s m" x="240" y="154" text-anchor="middle">greedy: π′(s) = argmax qπ(s, a)</text>
<text class="s" x="240" y="190" text-anchor="middle">π₀ → Vπ₀ → π₁ → Vπ₁ → ··· → π*, V*</text>
<text class="s m" x="240" y="212" text-anchor="middle">policy iteration: evaluate fully · value iteration: one sweep</text>
</svg>
<figcaption>Generalized policy iteration: the policy and the value chase each other. Both algorithms are the same loop with a different amount of evaluation per turn.</figcaption>
</figure>

### Why DP is not the end

DP needs the full model `p`, and a sweep costs `O(|S|²|A|)` - the curse of dimensionality makes `|S|` astronomically large for images, robots or games. It is exact for the MDP it is given, and that is its role: it is the reference solution the sample-based methods approximate.

## Model-free methods

When the model is unknown - the usual case - the agent only sees transitions `(s, a, r, s′)`. **Model-free** methods learn values (and policies) from those samples, without ever estimating `p`.

### Monte Carlo

The simplest idea: run episodes, and average the returns observed after each state.

`V(s) ← average of G_t over visits to s`.

- **Unbiased** - it uses real returns, not estimates.
- **High variance** - one episode is a noisy sample of the whole future.
- It must wait for the episode to finish, so it only works for episodic tasks.

For control, use the same idea on `Q` with an ε-greedy policy (Monte Carlo control), keeping the policy soft so all pairs are tried.

### Temporal difference learning

TD is the middle ground: update after one step, using the estimate of the next state as part of the target.

`V(S_t) ← V(S_t) + α [ R_{t+1} + γV(S_{t+1}) - V(S_t) ]`.

The bracket is the **TD error** `δ_t = R_{t+1} + γV(S_{t+1}) - V(S_t)`, and `R_{t+1} + γV(S_{t+1})` is the **TD target**.

- DP target: `r + γv_π(s′)` (expectation, needs model).
- Monte Carlo target: `G_t` (sample of the whole return, no bootstrap).
- TD target: `r + γV(s′)` (one sample and one bootstrap).

TD(0) is biased for finite `V` (it bootstraps from an estimate) but has much lower variance than Monte Carlo, and it learns online, from every transition, even in continuing tasks. It converges to `v_π` for fixed `π` under the Robbins-Monro step sizes `Σα_t = ∞, Σα_t² < ∞` (Sutton 1988; Sutton & Barto 2018, §6).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="An episode from s0 to s3 with rewards r1 to r3. The Monte Carlo target for s0 is the whole return G0, bracketed over the full episode. The TD target for s0 is r1 plus gamma times V of s1, bracketed over the first step only.">
<defs><marker id="r415d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bx" cx="60" cy="110" r="16"/>
<circle class="bx" cx="160" cy="110" r="16"/>
<circle class="bx" cx="260" cy="110" r="16"/>
<circle class="bx" cx="360" cy="110" r="16"/>
<text x="60" y="115" text-anchor="middle">s₀</text>
<text x="160" y="115" text-anchor="middle">s₁</text>
<text x="260" y="115" text-anchor="middle">s₂</text>
<text x="360" y="115" text-anchor="middle">s₃</text>
<path class="ln" d="M76,110 H142" marker-end="url(#r415d)"/>
<path class="ln" d="M176,110 H242" marker-end="url(#r415d)"/>
<path class="ln" d="M276,110 H342" marker-end="url(#r415d)"/>
<text class="s" x="109" y="102" text-anchor="middle">r₁</text>
<text class="s" x="209" y="102" text-anchor="middle">r₂</text>
<text class="s" x="309" y="102" text-anchor="middle">r₃</text>
<path class="la" d="M60,86 V70 H360 V86"/>
<text class="s ac" x="210" y="60" text-anchor="middle">Monte Carlo target: G₀ = r₁ + γr₂ + γ²r₃ + ···</text>
<path class="lo" d="M60,134 V152 H160 V134"/>
<text class="s ok" x="110" y="172" text-anchor="middle">TD target: r₁ + γV(s₁)</text>
<text class="s m" x="110" y="190" text-anchor="middle">TD error δ = target − V(s₀)</text>
<text class="s m" x="240" y="216" text-anchor="middle">Monte Carlo waits for the episode to end; TD updates after one step</text>
</svg>
<figcaption>Monte Carlo uses the real return of the rest of the episode; TD(0) uses one real reward plus its own estimate of the next state. TD(λ) and n-step returns interpolate between the two.</figcaption>
</figure>

### TD control: SARSA and Q-learning

For control we learn `Q(s,a)` and act from it. Two updates that differ in one word:

- **SARSA** (on-policy): `Q(S,A) ← Q(S,A) + α [ R + γ Q(S′,A′) - Q(S,A) ]`, where `A′` is the action the agent *actually* takes next (e.g., ε-greedy).
- **Q-learning** (off-policy): `Q(S,A) ← Q(S,A) + α [ R + γ max_{a′} Q(S′,a′) - Q(S,A) ]`, where the target uses the *best* next action regardless of what the agent does.

The names: SARSA updates from the quintuple `(S, A, R, S′, A′)`; Q-learning learns the optimal action-value function directly.

| | Q-learning | SARSA |
|---|---|---|
| target | `max_{a′} Q(S′,a′)` | `Q(S′,A′)` for the action actually taken |
| policy type | off-policy | on-policy |
| what it learns | `q*`, the optimal policy | `q_π`, the value of the ε-greedy policy being followed |
| cliff walking | shortest path along the cliff edge | safer path away from the edge |

On the classic cliff-walking task Q-learning learns the risky optimal path, while SARSA - which knows it will sometimes take a random step - learns a safer path that is better *under its own behaviour*. Neither is wrong; they answer different questions.

Exploration conditions for convergence:

- **Q-learning:** every state-action pair must be visited infinitely often, and the step sizes must satisfy `Σα_t = ∞, Σα_t² < ∞`; then `Q → q*` with probability 1 (Watkins & Dayan 1992 for tabular `γ < 1`; Tsitsiklis 1994 for the asynchronous case).
- **SARSA:** converges under the same step-size conditions if the policy is **GLIE** - greedy in the limit with infinite exploration, e.g., ε-greedy with `ε_t = 1/t` (Singh et al. 2000).

A practical gotcha: the `max` in Q-learning makes it overestimate values in noisy environments (**maximization bias**). **Double Q-learning** splits the selection and evaluation into two estimators to fix it.

### Function approximation and the deadly triad

Tabular methods need one entry per state-action pair - fine for a 4×4 grid, hopeless for pixels or continuous control. The fix is **function approximation**: `Q(s,a; θ)` with a neural network or a linear model in features. It generalizes, but it breaks the convergence guarantees.

Sutton & Barto name the **deadly triad** - the combination that can diverge:

1. **function approximation** (a compact, generalizing model),
2. **bootstrapping** (targets that contain estimates, as in TD or DP),
3. **off-policy training** (learning about a policy other than the one generating data).

Any two are safe; all three can be unstable (Baird's counterexample, 1995). DQN's replay buffer and target network, and PPO's on-policy design, are engineering answers to this instability. The theoretical answer is more subtle: on-policy linear TD converges (Sutton 1988), off-policy TD does not in general.

### Past the foundations

From here the field splits:

- **value-based deep RL** - DQN, Double DQN, prioritized replay, distributional RL;
- **policy gradients** - REINFORCE (Williams 1992), actor-critic, A2C/A3C, PPO (Schulman et al. 2017);
- **model-based RL** - learn `p` and plan with it (Dyna, MCTS, MuZero);
- **RL for LLMs** - PPO/GRPO with a reward model or verifier, the direct descendant of the policy-gradient line, covered by the long read in this section and the RLHF topics.

The long read in this section, `content/book/ch10/07-reinforcement-learning.md`, continues with deep RL (DQN, actor-critic, PPO, GAE, RLHF), and the topic page for 415 is the short version of this report.

## Sources

Primary:

- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press 2018 - http://incompleteideas.net/book/the-book-2nd.html (Ch. 2 bandits, 3 MDPs, 4 DP, 5 Monte Carlo, 6 TD, 11 the deadly triad).
- P. Goyal, "Reinforcement Learning from scratch #1", X long-form article, October 2026 - https://x.com/goyal__pramod/status/2106244243727507733
- P. Auer, N. Cesa-Bianchi and P. Fischer, "Finite-time Analysis of the Multiarmed Bandit Problem", *Machine Learning* 47, 2002 - https://doi.org/10.1023/A:1013689704352
- S. Agrawal and N. Goyal, "Analysis of Thompson Sampling for the multi-armed bandit problem", arXiv:1111.1797 - https://arxiv.org/abs/1111.1797
- S. Bubeck and N. Cesa-Bianchi, "Regret Analysis of Stochastic and Nonstochastic Multi-armed Bandit Problems", arXiv:1204.5721 - https://arxiv.org/abs/1204.5721
- W. R. Thompson, "On the likelihood that one unknown probability exceeds another in view of the evidence of two samples", *Biometrika* 25, 1933.
- T. L. Lai and H. Robbins, "Asymptotically efficient adaptive allocation rules", *Advances in Applied Mathematics* 6, 1985.
- J. C. Gittins, "Bandit processes and dynamic allocation indices", *JRSS B* 41, 1979.
- R. Bellman, *Dynamic Programming*, Princeton University Press, 1957; "A Markovian Decision Process", *J. Math. Mech.* 6, 1957.
- R. A. Howard, *Dynamic Programming and Markov Processes*, MIT Press, 1960 (policy iteration).
- M. L. Puterman, *Markov Decision Processes: Discrete Stochastic Dynamic Programming*, Wiley, 1994.
- C. J. C. H. Watkins, *Learning from Delayed Rewards*, PhD thesis, Cambridge, 1989; C. J. C. H. Watkins and P. Dayan, "Q-learning", *Machine Learning* 8, 1992.
- G. A. Rummery and M. Niranjan, "On-line Q-learning using connectionist systems", Cambridge TR 166, 1994 (SARSA).
- R. S. Sutton, "Learning to predict by the methods of temporal differences", *Machine Learning* 3, 1988.
- R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning", *Machine Learning* 8, 1992 (REINFORCE).
- J. N. Tsitsiklis, "Asynchronous stochastic approximation and Q-learning", *Machine Learning* 16, 1994.
- S. Singh, T. Jaakkola, M. L. Littman and C. Szepesvári, "Convergence results for single-step on-policy reinforcement-learning algorithms", *Machine Learning* 39, 2000.
- J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.

Secondary (cross-checks):

- Wikipedia: Markov decision process, Multi-armed bandit, Thompson sampling, Q-learning, Bellman equation.
- OpenAI Spinning Up, "Part 1: Key Concepts in RL", "Part 2: Kinds of RL Algorithms" - https://spinningup.openai.com/en/latest/spinningup/rl_intro.html
- Sutton & Barto chapter summaries and the discussions above in the primary text.
