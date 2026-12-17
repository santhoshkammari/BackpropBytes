# Reinforcement Learning

## Idea
In reinforcement learning an agent learns from rewards, not from labeled answers. This section goes from MDPs and Bellman equations, through Q-learning and DQN, to policy gradients and PPO, which is the engine of RLHF for LLMs.

## Picture
```mermaid
flowchart LR
  A["Agent"] -->|"action a"| B["Environment"]
  B -->|"state s, reward r"| A
  A --> C["MDP + Bellman equations"]
  C --> D["Dynamic programming: model known"]
  C --> E["Model-free: Monte Carlo, TD"]
  E --> F["Q-learning and SARSA"]
  F --> G["DQN: replay buffer + target network"]
  E --> H["Policy gradients, actor-critic"]
  H --> I["PPO: clipped ratio"]
  I --> J["RLHF: SFT, reward model, PPO + KL"]
```

**TL;DR:** RL = learning to make decisions by trial and error. Agent takes actions, receives rewards, learns policy — mapping from states to actions — that maximizes cumulative reward. Mathematical backbone: Markov Decision Process. Tabular methods (Q-learning, SARSA) solve small problems exactly. Deep RL (DQN, policy gradients, PPO) scales to massive state spaces. PPO powers RLHF, which aligns LLMs with human preferences.

Supervised learning = "learning from answers." RL = "learning from consequences." Think how you learned to ride bike. Nobody handed you dataset of 10,000 labeled bike-riding examples. You got on, wobbled, fell, adjusted, figured it out through raw interaction. Goal: don't fall. Actions: lean left, pedal harder. Feedback: pain, balance, speed. Over time developed *policy* — mapping from "what I see and feel" to "what I should do next."

That's RL. Framework behind game-playing AIs that beat world champions, robots that learn to walk, and — most relevant now — alignment of LLMs through RLHF.

## The RL Problem

Supervised learning: "Here's right answer, learn to predict it." RL: "Won't tell you right answer. Will tell you how good or bad consequences of your action were. Figure it out."

Fundamentally different setup. Supervised learning: immediate, exact feedback for every prediction. RL: take 100 actions before finding out if sequence was good or bad. Lose chess game because of move 37 or move 12? That's the **credit assignment problem** — what makes RL genuinely hard.

### The Cast of Characters

Every RL problem has same core components:

- **Agent** — the learner and decision-maker. This is your algorithm.
- **Environment** — everything the agent interacts with. A game board, a physical world, a simulated system.
- **State (s)** — a description of the current situation. The board position, the robot's joint angles, the pixels on screen.
- **Action (a)** — what the agent can do. Move left, accelerate, output a token.
- **Reward (r)** — a scalar signal after each action. +1 for scoring, -1 for dying, 0 for everything in between.
- **Policy (π)** — the agent's strategy. A mapping from states to actions (or a probability distribution over actions).

Loop: agent observes state, picks action per policy, environment transitions to new state and emits reward, cycle repeats. Goal: find policy that maximizes *cumulative* reward over time — not just immediate reward.

**RL ≠ Unsupervised Learning.** RL has clear objective (maximize reward). Unsupervised learning has no reward signal. RL differs from supervised learning: "labels" (rewards) are delayed, sparse, depend on agent's own actions. Third paradigm.

### Supervised vs Reinforcement Learning

| **Aspect** | **Supervised Learning** | **Reinforcement Learning** |
|---|---|---|
| Feedback | Correct label for every input | Scalar reward, often delayed |
| Data | Fixed dataset, i.i.d. samples | Agent generates its own data |
| Goal | Minimize prediction error | Maximize cumulative reward |
| Exploration | Not needed — labels are given | Critical — must try things to learn |
| Credit Assignment | Trivial — one label per input | Hard — reward might be delayed by many steps |
| Stationarity | Training distribution is fixed | Distribution shifts as policy changes |

## Markov Decision Processes

MDP is mathematical language of RL. Nearly every RL algorithm assumes (or approximates) an MDP. Understand MDPs = understand skeleton all RL hangs on.

### Formal Definition

An MDP is a tuple **(S, A, P, R, γ)**:

- **S** — a set of states
- **A** — a set of actions
- **P(s'|s, a)** — transition probabilities. Given state s and action a, the probability of landing in state s'.
- **R(s, a, s')** — reward function. The immediate reward for transitioning from s to s' via action a.
- **γ∈[0, 1)** — discount factor. How much we value future rewards relative to immediate ones.

### The Markov Property

"Markov" means: *future depends only on present state, not history of how you got there.* Formally: P(s\_{t+1} | s\_t, a\_t, s\_{t-1}, a\_{t-1}, ...) = P(s\_{t+1} | s\_t, a\_t).

Chess: current board position tells you everything for next move — no need for full move history. Most environments aren't perfectly Markov, but states can be constructed to capture enough history to be approximately Markov (e.g., stack last 4 frames in Atari).

### The Discount Factor γ

Why discount? Two reasons. **Mathematical**: without discounting, sum of rewards over infinite horizon can diverge. Discounting guarantees finite sum. **Intuitive**: dollar today worth more than dollar next year. Reward now more certain than reward in 100 steps — agent might die, environment might change, estimate might be wrong.

γ = 0: agent completely myopic — only cares about next reward. γ = 0.99: very far-sighted. Most systems use γ between 0.95 and 0.999.

```python
import numpy as np

# A simple 4x4 grid world MDP
class GridWorld:
    """
    4x4 grid. Agent starts at (0,0), goal at (3,3).
    Actions: 0=up, 1=right, 2=down, 3=left.
    Reward: +1 at goal, -0.01 per step (encourages efficiency).
    """
    def __init__(self, size=4):
        self.size = size
        self.goal = (size - 1, size - 1)
        self.reset()
    def reset(self):
        self.state = (0, 0)
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0: r = max(r - 1, 0)            # up
        elif action == 1: c = min(c + 1, self.size-1)  # right
        elif action == 2: r = min(r + 1, self.size-1)  # down
        elif action == 3: c = max(c - 1, 0)            # left

        self.state = (r, c)
        done = (self.state == self.goal)
        reward = 1.0 if done else -0.01
        return self.state, reward, done

# Demo: random agent in grid world
env = GridWorld()
state = env.reset()
total_reward = 0

for step in range(200):
    action = np.random.randint(4)  # random policy
    state, reward, done = env.step(action)
    total_reward += reward
    if done:
        print(f"Random agent reached goal in {step+1} steps, reward: {total_reward:.2f}")
        break
else:
    print(f"Random agent failed after 200 steps, reward: {total_reward:.2f}")
```

Random agent stumbles around grid. Point of RL: replace random policy with intelligent one.

## Value Functions

Core question of RL: how good is it to be in given state, or take given action? Value functions answer this.

### State-Value Function V(s)

V^π(s) = expected cumulative discounted reward starting from state s, following policy π thereafter:

`V^π(s) = E_π[ Σ_{t=0}^{∞} γ^t · r_{t+1} | s_0 = s ]`

In words: "In state s, following π forever — how much total (discounted) reward expected?"

### Action-Value Function Q(s, a)

Q^π(s, a) adds one degree of freedom — expected return of taking action a in state s, *then* following policy π:

`Q^π(s, a) = E_π[ Σ_{t=0}^{∞} γ^t · r_{t+1} | s_0 = s, a_0 = a ]`

Know Q for every (state, action) pair → optimal policy trivial: pick action with highest Q-value in every state. That's why Q-learning is popular — learn Q, implicitly learn policy.

### The Advantage Function A(s, a)

The advantage function measures how much better action a is compared to the average action in state s:

`A^π(s, a) = Q^π(s, a) - V^π(s)`

A(s, a) > 0: action better than average. A(s, a) &lt; 0: worse. Advantage function crucial for policy gradients — reduces variance by centering reward signal. Reappears in PPO.

### The Bellman Equations

Key insight that makes RL tractable: value of state expressed *recursively* in terms of successor state values:

`V^π(s) = Σ_a π(a|s) · Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · V^π(s') ]`

Value of s = expected immediate reward + discounted value of where you end up. Recursive structure is engine of RL. Every algorithm — DP, TD learning, Q-learning — is different way to solve or approximate this equation.

The **Bellman optimality equation** describes the value under the *best possible* policy:

`V*(s) = max_a Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · V*(s') ]`

And for Q:

`Q*(s, a) = Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · max_{a'} Q*(s', a') ]`

**Why Bellman matters.** Recursive structure means no need to simulate infinite trajectories. Compute values iteratively, bootstrapping from estimates. Mathematical foundation for every RL algorithm, from value iteration to PPO.

## Dynamic Programming

Know full MDP — all transition probabilities, all rewards — solve for optimal policy exactly using dynamic programming. God's-eye view scenario.

### Policy Evaluation

Given fixed policy π, compute V^π(s) for all states by iteratively applying Bellman equation until convergence:

```python
def policy_evaluation(env_size, policy, P, R, gamma=0.99, theta=1e-8):
    """Evaluate a policy by iteratively solving the Bellman equation.

    Args:
        env_size: number of states
        policy: array of shape [n_states, n_actions] (probability of each action)
        P: transition probabilities P[s][a] = list of (prob, next_state, reward, done)
        R: reward function (embedded in P here)
        gamma: discount factor
        theta: convergence threshold
    """
    V = np.zeros(env_size)
    while True:
        delta = 0
        for s in range(env_size):
            v = V[s]
            new_v = 0
            for a in range(4):
                for prob, next_s, reward, done in P[s][a]:
                    new_v += policy[s][a] * prob * (reward + gamma * V[next_s] * (1 - done))
            V[s] = new_v
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V
```

### Policy Iteration

Alternate between evaluating current policy and improving it greedily. Guaranteed to converge to optimal policy in finite steps.

1. **Evaluate:** compute V^π for current policy π.
2. **Improve:** for each state, set new policy to action that maximizes expected value.
3. **Repeat** until policy stops changing.

### Value Iteration

Skip separate evaluation step. Directly apply Bellman optimality equation as update rule:

`V(s) ← max_a Σ_{s'} P(s'|s,a) · [ R(s,a,s') + γ · V(s') ]`

Repeat until convergence, extract optimal policy from final V.

**DP requires a known model.** DP needs complete knowledge of P(s'|s,a) and R. Most real-world problems don't have this. Can't write down transition probabilities of robot walking on uneven terrain. That's why model-free methods exist.

## Model-Free Methods

Real world: no transition probabilities. Can't solve Bellman equation directly without P. Learn from experience — actual interactions with environment.

### Monte Carlo Methods

Simplest idea: play out complete episodes, observe total return, average. Visit state s, get total return G → V(s) ≈ average of all G's seen from s.

**Pros:** No bias — using actual returns, not estimates. No bootstrapping. Works for any environment, including non-Markov ones.

**Cons:** High variance — one episode might give +50, next -30, just due to randomness. Must wait until episode ends — Monte Carlo doesn't work for continuing (non-episodic) tasks.

```python
def monte_carlo_evaluation(env, policy_fn, n_episodes=5000, gamma=0.99):
    """First-visit Monte Carlo policy evaluation."""
    returns = {}  # state -> list of observed returns
    V = {}

    for _ in range(n_episodes):
        episode = []
        state = env.reset()
        done = False
        while not done:
            action = policy_fn(state)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            state = next_state

        # Calculate returns backwards
        G = 0
        visited = set()
        for state, action, reward in reversed(episode):
            G = reward + gamma * G
            if state not in visited:  # first-visit
                visited.add(state)
                if state not in returns:
                    returns[state] = []
                returns[state].append(G)
                V[state] = np.mean(returns[state])
    return V
```

### Temporal Difference (TD) Learning

TD learning: brilliant middle ground. Instead of waiting for episode to end (Monte Carlo), update estimate after *every single step*, using next state's value as bootstrap:

`V(s) ← V(s) + α · [ r + γ · V(s') - V(s) ]`

`r + γ · V(s')` = **TD target**. `r + γ · V(s') - V(s)` = **TD error** (δ). TD error positive: state better than expected. TD error negative: worse.

TD learning: lower variance than Monte Carlo (bootstraps, no noisy full returns) but introduces bias (V(s') is estimate, not truth). Tradeoff usually favorable — TD methods converge faster.

**The bias-variance tradeoff of RL.** Monte Carlo: zero bias, high variance. TD(0): some bias, lower variance. TD(λ) and n-step methods interpolate between the two. GAE (Generalized Advantage Estimation) in PPO applies this idea to advantage function.

### Q-Learning

Most important tabular RL algorithm. Q-learning directly estimates optimal Q-function without needing to know policy being followed. **Off-policy**: agent can explore with any strategy (e.g., ε-greedy) while still learning optimal policy.

The update rule:

`Q(s, a) ← Q(s, a) + α · [ r + γ · max_{a'} Q(s', a') - Q(s, a) ]`

Key insight: `max` over next actions. Agent doesn't update toward what it actually did next — updates toward best thing it *could* do next. Makes Q-learning off-policy: learns optimal policy regardless of behavior policy used for exploration.

```python
def q_learning(env, n_episodes=10000, alpha=0.1, gamma=0.99,
               epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01):
    """Tabular Q-learning with ε-greedy exploration."""
    Q = {}

    def get_q(state, action):
        return Q.get((state, action), 0.0)

    def get_best_action(state):
        q_values = [get_q(state, a) for a in range(4)]
        return int(np.argmax(q_values))

    rewards_per_episode = []

    for episode in range(n_episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            # ε-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.randint(4)
            else:
                action = get_best_action(state)

            next_state, reward, done = env.step(action)

            # Q-learning update: use max over next state
            best_next_q = max(get_q(next_state, a) for a in range(4))
            td_target = reward + gamma * best_next_q * (1 - done)
            td_error = td_target - get_q(state, action)
            Q[(state, action)] = get_q(state, action) + alpha * td_error

            state = next_state
            total_reward += reward

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode

# Train on our grid world
env = GridWorld()
Q, rewards = q_learning(env)

# Extract learned policy
print("Learned policy (0=↑, 1=→, 2=↓, 3=←):")
actions = {0: '↑', 1: '→', 2: '↓', 3: '←'}
for r in range(4):
    row = []
    for c in range(4):
        if (r, c) == (3, 3):
            row.append('★')
        else:
            best_a = max(range(4), key=lambda a: Q.get(((r,c), a), 0))
            row.append(actions[best_a])
    print(' '.join(row))

# Show learning curve
avg_last_100 = np.mean(rewards[-100:])
print(f"\nAvg reward (last 100 episodes): {avg_last_100:.3f}")
```

### SARSA — On-Policy TD Control

SARSA: Q-learning's on-policy cousin. Name describes update: **S**tate, **A**ction, **R**eward, next **S**tate, next **A**ction.

`Q(s, a) ← Q(s, a) + α · [ r + γ · Q(s', a') - Q(s, a) ]`

Difference from Q-learning: instead of `max_{a'} Q(s', a')`, SARSA uses `Q(s', a')` where a' is action agent *actually takes* next. Makes SARSA on-policy — evaluates and improves policy it's actually following.

| **Feature** | **Q-Learning** | **SARSA** |
|---|---|---|
| Update target | max\_{a'} Q(s', a') | Q(s', a') — actual next action |
| Policy type | Off-policy | On-policy |
| Exploration effect | Learns optimal policy despite exploration | Learns about the policy being followed (including exploration) |
| Cliff-walking behavior | Learns the optimal (risky) path | Learns a safe path that accounts for ε-random missteps |
| Convergence | To Q\* under mild conditions | To Q^π for the ε-greedy policy |

Classic "cliff walking": Q-learning learns shortest path along cliff edge (optimal but dangerous under exploration). SARSA learns safer path farther from cliff (accounts for ε-greedy occasionally stepping off edge).

## Deep Reinforcement Learning

Everything so far: tables — Q-value for every (state, action) pair. Works for 4×4 grid (64 entries). Not Atari (210×160×3 pixels), Go (10^170 board states), or continuous control with real-valued joint angles.

Tables can't scale. Need function approximation — neural networks that generalize across similar states. Deep RL: more powerful and more unstable.

### DQN — Deep Q-Networks

2013/2015 DeepMind breakthrough: played Atari from raw pixels. Idea: replace Q-table with neural network Q(s, a; θ) that takes state (image) and outputs Q-values for all actions.

Naive deep Q-learning diverges. Network tries to hit moving target while standing on moving platform. Two tricks stabilize it:

**1. Experience Replay.** Instead of learning from consecutive transitions (highly correlated), store transitions in replay buffer and sample random mini-batches. Breaks temporal correlations, reuses data efficiently.

**2. Target Network.** Separate "target" network (frozen weights θ⁻) computes TD target. Update target network periodically by copying main network weights. Prevents catastrophic feedback loop where target shifts with every gradient step.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

class DQN(nn.Module):
    """Deep Q-Network for discrete action spaces."""
    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (torch.FloatTensor(states), torch.LongTensor(actions),
                torch.FloatTensor(rewards), torch.FloatTensor(next_states),
                torch.FloatTensor(dones))

    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99,
                 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01,
                 target_update_freq=100):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.target_update_freq = target_update_freq
        self.q_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer()
        self.steps = 0

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            q_values = self.q_net(torch.FloatTensor(state).unsqueeze(0))
            return q_values.argmax(dim=1).item()

    def train_step(self, batch_size=64):
        if len(self.buffer) < batch_size:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        # Current Q-values
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        # Target Q-values from frozen target network
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1)[0]
            targets = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss()(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Periodic target network update
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
```

**Why naive deep Q-learning diverges.** Three correlated problems: (1) consecutive samples highly correlated, violating i.i.d. assumption of SGD; (2) target Q-values shift with every weight update, creating non-stationary regression; (3) Q-value overestimation compounds through max operator. Experience replay fixes #1. Target network fixes #2. Double DQN addresses #3 by decoupling action selection from evaluation.

### Policy Gradient Methods

DQN learns value function, derives policy from it. Policy gradient methods cut out middleman: directly parameterize and optimize policy π(a|s; θ).

Three reasons:

1. **Continuous actions.** DQN outputs Q-values for discrete actions. Robotic arm has continuous joint torques. Policy gradients naturally handle continuous action spaces.
2. **Stochastic policies.** Optimal policy sometimes stochastic (rock-paper-scissors). Value-based methods give deterministic policies.
3. **Better convergence.** Small changes in θ → small changes in policy, smoother optimization landscape.

Key insight: gradient of expected reward w.r.t. policy parameters computable even without knowing environment dynamics. **Policy gradient theorem**:

`∇_θ J(θ) = E_π[ ∇_θ log π(a|s; θ) · Q^π(s, a) ]`

Adjust θ to make actions with high Q-values more likely. Gradient of log-probability: direction in parameter space that makes action more probable. Q-value: how much to push.

Simplest policy gradient. Replace Q^π(s, a) with actual sampled return G\_t from that point forward:

```python
class REINFORCE:
    """Monte Carlo policy gradient (REINFORCE) with baseline."""
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99):
        self.gamma = gamma
        # Policy network: outputs action probabilities
        self.policy = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        # Baseline network: estimates V(s) to reduce variance
        self.baseline = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.baseline_optimizer = optim.Adam(self.baseline.parameters(), lr=lr)

    def select_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        probs = self.policy(state_t)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def update(self, log_probs, rewards, states):
        # Compute discounted returns
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns = torch.FloatTensor(returns)

        # Normalize returns for stability
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Baseline values
        states_t = torch.FloatTensor(states)
        baselines = self.baseline(states_t).squeeze()

        # Advantage = return - baseline
        advantages = returns - baselines.detach()

        # Policy loss: -log π(a|s) · A(s,a)
        policy_loss = 0
        for log_prob, advantage in zip(log_probs, advantages):
            policy_loss -= log_prob * advantage
        # Baseline loss: MSE(V(s), G)
        baseline_loss = nn.MSELoss()(baselines, returns)

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        self.baseline_optimizer.zero_grad()
        baseline_loss.backward()
        self.baseline_optimizer.step()
```

**The variance problem.** Vanilla REINFORCE: extremely high variance. One lucky episode dominates gradient. Baseline V(s) fixes this by centering reward signal: instead of "was this return good?" ask "was it better than average?" This is advantage function: A(s,a) = G\_t - V(s). Reducing variance without adding bias = central engineering challenge of policy gradients.

### Actor-Critic Methods

REINFORCE uses full episode returns (Monte Carlo). Actor-critic methods bootstrap like TD — replace full return G\_t with TD target r + γ·V(s').

Two components:

- **Actor** — the policy network π(a|s; θ). Decides what to do.
- **Critic** — the value network V(s; w). Evaluates how good the situation is.

Critic provides advantage estimate: δ = r + γ·V(s') - V(s). Actor uses this to update policy. Critic updates by minimizing TD error. Both train simultaneously, improving each other.

```python
class ActorCritic(nn.Module):
    """Combined actor-critic network with shared feature extraction."""
    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        # Shared feature layers
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU()
        )
        # Actor head: action probabilities
        self.actor = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Softmax(dim=-1)
        )
        # Critic head: state value
        self.critic = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, state):
        features = self.shared(state)
        action_probs = self.actor(features)
        state_value = self.critic(features)
        return action_probs, state_value

    def get_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        probs, value = self.forward(state_t)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze()

def train_actor_critic(model, optimizer, log_probs, values, rewards,
                       next_value, gamma=0.99, entropy_coef=0.01):
    """A2C-style update using TD advantages."""
    returns = []
    R = next_value.detach()
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    returns = torch.FloatTensor(returns)

    log_probs = torch.stack(log_probs)
    values = torch.stack(values)
    advantages = returns - values.detach()

    # Actor loss: policy gradient with advantage
    actor_loss = -(log_probs * advantages).mean()

    # Critic loss: value function regression
    critic_loss = nn.MSELoss()(values, returns)

    # Entropy bonus: encourage exploration
    entropy = -(torch.exp(log_probs) * log_probs).mean()

    loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    optimizer.step()
```

**A2C** (Advantage Actor-Critic) runs multiple environments synchronously in parallel. **A3C** (Asynchronous) runs them asynchronously, each worker updating shared model. A2C now preferred — synchronous updates simpler and GPUs handle batched operations efficiently.

### PPO — Proximal Policy Optimization

PPO is *the* workhorse of modern RL. OpenAI 2017. Default algorithm for continuous control, game playing, and — critically — RLHF for LLM alignment. Learn one deep RL algorithm: make it this one.

Policy gradients have fundamental tension. Big steps learn fast but can catastrophically change policy — overshoot, policy collapses, never recover. Standard policy gradient gives direction but no sense of how far to go.

**TRPO** solved this by constraining KL divergence between old and new policies. Works brilliantly but requires second-order derivatives — expensive and complex. PPO achieves similar stability with first-order method.

PPO's key idea. Define probability ratio:

`r_t(θ) = π_θ(a_t | s_t) / π_{θ_old}(a_t | s_t)`

r\_t > 1: new policy more likely to take a\_t than old. r\_t &lt; 1: less likely. Clipped surrogate objective:

`L(θ) = E[ min( r_t(θ) · A_t, clip(r_t(θ), 1-ε, 1+ε) · A_t ) ]`

ε typically 0.1 or 0.2. What this does:

- A\_t > 0 (good action): objective increases as r\_t increases — but only up to (1+ε). Gradient clipped to zero beyond. Can't make good action *too much* more likely in one step.

- A\_t &lt; 0 (bad action): objective increases as r\_t decreases — but only down to (1-ε). Can't make bad action *too much* less likely in one step.

Effect: "trust region" via clipping, not constrained optimization. No Hessians, no conjugate gradients. Simple clamp on probability ratio. Embarrassingly simple, works astonishingly well.

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class PPOAgent(nn.Module):
    """Proximal Policy Optimization with clipped surrogate objective."""
    def __init__(self, state_dim, action_dim, hidden=256,
                 lr=3e-4, gamma=0.99, lam=0.95,
                 clip_eps=0.2, epochs=10, batch_size=64):
        super().__init__()
        self.gamma = gamma
        self.lam = lam          # GAE lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size

        # Shared backbone
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh()
        )
        self.actor_head = nn.Linear(hidden, action_dim)
        self.critic_head = nn.Linear(hidden, 1)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)

    def forward(self, state):
        features = self.features(state)
        logits = self.actor_head(features)
        value = self.critic_head(features)
        return logits, value.squeeze(-1)

    def get_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        logits, value = self.forward(state_t)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()
    def compute_gae(self, rewards, values, dones, next_value):
        """Generalized Advantage Estimation (GAE).

        GAE-lambda interpolates between TD(0) (lambda=0, low variance,
        more bias) and Monte Carlo (lambda=1, high variance, no bias).
        lambda=0.95 is the standard choice.
        """
        advantages = []
        gae = 0
        values = values + [next_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def update(self, states, actions, old_log_probs, advantages, returns):
        """PPO clipped surrogate update."""
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        old_log_probs = torch.FloatTensor(old_log_probs)
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.epochs):
            # Mini-batch updates
            indices = torch.randperm(len(states))
            for start in range(0, len(states), self.batch_size):
                idx = indices[start:start + self.batch_size]
                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]

                # Current policy evaluation
                logits, values = self.forward(mb_states)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Probability ratio
                ratio = torch.exp(new_log_probs - mb_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                critic_loss = nn.MSELoss()(values, mb_returns)

                # Total loss
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 0.5)
                self.optimizer.step()

def ppo_training_loop(env_fn, agent, total_steps=100_000, rollout_len=2048):
    """Standard PPO training loop: collect rollouts, then update."""
    env = env_fn()
    state = env.reset()
    episode_reward = 0
    episode_rewards = []

    for step in range(0, total_steps, rollout_len):
        states, actions, rewards, dones = [], [], [], []
        log_probs, values = [], []

        # Collect rollout
        for _ in range(rollout_len):
            action, log_prob, value = agent.get_action(state)
            next_state, reward, done = env.step(action)

            states.append(state)
            actions.append(action)
            rewards.append(reward)
            dones.append(float(done))
            log_probs.append(log_prob)
            values.append(value)

            episode_reward += reward
            state = next_state

            if done:
                episode_rewards.append(episode_reward)
                episode_reward = 0
                state = env.reset()
        # Compute advantages using GAE
        _, _, next_value = agent.get_action(state)
        advantages, returns = agent.compute_gae(rewards, values, dones, next_value)

        # PPO update
        agent.update(states, actions, log_probs, advantages, returns)

        if episode_rewards:
            avg = sum(episode_rewards[-10:]) / min(10, len(episode_rewards))
            print(f"Step {step + rollout_len}, Avg Reward (last 10): {avg:.2f}")

    return episode_rewards
```

**Why PPO dominates.** PPO combines: (1) stability of trust-region methods (via clipping), (2) simplicity of first-order optimization (no Hessians), (3) sample efficiency from multiple epochs of mini-batch updates. Not most sample-efficient, but reliable, scalable, hard to break. That's why it's go-to for RLHF.

| **Hyperparameter** | **Typical Value** | **Effect** |
|---|---|---|
| clip\_eps (ε) | 0.1–0.2 | Size of the trust region. Smaller = more conservative updates. |
| GAE λ | 0.95 | Bias-variance tradeoff for advantage estimation. λ=0 → TD(0), λ=1 → Monte Carlo. |
| γ (discount) | 0.99 | How far-sighted the agent is. |
| Epochs per rollout | 3–10 | How many times to reuse collected data. Too many → overfitting to old data. |
| Mini-batch size | 64–4096 | Larger batches reduce variance but cost more compute. |
| Entropy coefficient | 0.01 | Encourages exploration. Critical early in training. |
| Value loss coefficient | 0.5 | Relative weight of critic vs actor loss. |
| Gradient clip norm | 0.5 | Prevents destructive large gradient steps. |

## RLHF — Reinforcement Learning from Human Feedback

Why RL matters now. RLHF is how ChatGPT, Claude, and other LLMs align with human preferences. At core: PPO applied to language generation.

### The Three-Stage Pipeline

**Stage 1: Supervised Fine-Tuning (SFT).** Take pretrained LM, fine-tune on high-quality demonstration data (human-written responses). Gives decent starting policy π_SFT.

**Stage 2: Reward Model Training.** Show SFT model outputs to human raters who rank by preference. Train reward model R(prompt, response) to predict preferences. Typically initialized from SFT model with scalar output head replacing LM head.

**Stage 3: PPO Optimization.** Language model = RL *policy*. "State" = prompt + tokens so far. "Action" = next token. "Reward" = reward model score on complete response. PPO maximizes this reward while staying close to SFT policy (KL penalty).

```python
# Simplified RLHF training loop (pseudocode)
def rlhf_step(policy_model, ref_model, reward_model, prompts,
              kl_coef=0.1, clip_eps=0.2):
    """One PPO step of RLHF training.

    policy_model: the LLM being optimized
    ref_model: frozen copy of the SFT model (KL anchor)
    reward_model: predicts human preference scores
    """
    # 1. Generate responses from current policy
    responses = policy_model.generate(prompts)

    # 2. Score responses with reward model
    rewards = reward_model.score(prompts, responses)

    # 3. Compute KL penalty to stay close to reference
    log_probs_policy = policy_model.log_probs(prompts, responses)
    log_probs_ref = ref_model.log_probs(prompts, responses)
    kl_penalty = log_probs_policy - log_probs_ref  # per-token KL

    # 4. Adjusted reward: original reward minus KL penalty
    adjusted_rewards = rewards - kl_coef * kl_penalty.sum(dim=-1)

    # 5. PPO update on the policy model
    advantages = compute_gae(adjusted_rewards, values)
    ppo_update(policy_model, log_probs_policy, advantages, clip_eps)

    return {
        'mean_reward': rewards.mean().item(),
        'mean_kl': kl_penalty.mean().item()
    }
```

**The KL penalty is critical.** Without KL, policy quickly learns to exploit reward model — generates adversarial gibberish that scores high but is meaningless. This is **reward hacking**. KL term anchors policy near SFT model, preventing collapse. Tuning kl\_coef: one of most important RLHF decisions.

**DPO** (Direct Preference Optimization) skips reward model, optimizes preferences directly. Reformulates RLHF objective so optimal policy expressed in closed form — turns RL problem into supervised learning on preference pairs. Simpler and increasingly popular, though PPO-based RLHF remains established approach.

## Model-Based Reinforcement Learning

Everything above is **model-free**: agent learns directly from interactions, no understanding of environment mechanics. Model-based RL: learn *model* of environment (transition dynamics and rewards), use that model to plan.

Advantage: sample efficiency. Predict what happens on each action, "imagine" thousands of trajectories without real environment interaction. Disadvantage: model errors compound — small mistakes snowball into catastrophically wrong plans.

### Key Approaches

**Dyna.** Classic hybrid: real interactions AND imaginary rollouts through learned model. After every real transition, model generates simulated transitions, update Q-values on those too. Simple, effective, bolts onto any model-free algorithm.

**World Models.** Learn compressed representation of environment dynamics (VAEs or recurrent networks), train policy entirely inside "dream." Ha & Schmidhuber 2018: trained agents to play car racing by dreaming.

**MuZero (2020).** DeepMind's pinnacle of model-based RL. Learns model predicting rewards, values, policies — never reconstructs observations. Plans via MCTS over learned latent model. Superhuman in Go, Chess, Shogi, Atari — single algorithm, *without being told rules of game*.

| **Approach** | **Model-Free** | **Model-Based** |
|---|---|---|
| Sample efficiency | Low — needs many interactions | High — can plan in imagination |
| Computation per step | Low | High — planning is expensive |
| Robustness | High — no model to be wrong | Lower — model errors compound |
| Examples | DQN, PPO, SAC | Dyna, MBPO, MuZero, Dreamer |

## Key Challenges in RL

RL is powerful but fragile. Practical challenges that make real-world deployment hard.

### Sparse Rewards

Many environments: agent gets reward 0 for almost everything, +1 only when stumbling onto goal. Chess with only "won" or "lost" at end — no intermediate feedback. With random exploration, agent may never reach goal. Solutions: **reward shaping** (engineer intermediate rewards), **curiosity-driven exploration** (intrinsic motivation to visit novel states), **hindsight experience replay** (relabel failed trajectories as successful by changing goal).

### Exploration vs Exploitation

Eternal dilemma: exploit what works, or explore for something better? Too much exploitation → stuck in local optima. Too much exploration → wasted time on bad actions. ε-greedy is simplest but scales poorly to large state spaces. Better methods: **UCB** (Upper Confidence Bound), **Thompson Sampling**, **count-based exploration bonuses** that reward under-explored states.

### Sim-to-Real Transfer

Training robots in real world is slow, expensive, dangerous. Train in simulation — but simulation policies often fail in reality because simulation doesn't capture friction, latency, sensor noise, other messiness. **Domain randomization** (randomize simulation parameters during training) and **system identification** (calibrate simulator to match reality) help bridge gap, but remains one of hardest problems in robotics.

### Reproducibility and Hyperparameter Sensitivity

Deep RL notoriously sensitive to hyperparameters, random seeds, implementation details. Same algorithm can vary 2x in performance across seeds. Small choices (how to normalize advantages, initialize weights, clip gradients) can matter more than algorithm itself. Hard to reproduce, engineering-intensive to deploy.

**The RL practitioner's mantra.** Doubt: use PPO. Set clip\_eps=0.2, GAE λ=0.95, γ=0.99, lr=3e-4 with Adam, normalize observations and advantages, use multiple parallel environments. "ImageNet recipe" of RL — solid starting point across wide range of problems. Deviate only with specific reason.

## The RL Algorithm Landscape

Map of major algorithms:

| **Algorithm** | **Type** | **On/Off-Policy** | **Action Space** | **Key Idea** |
|---|---|---|---|---|
| Q-Learning | Value-based | Off-policy | Discrete | Learn Q-table via Bellman update |
| SARSA | Value-based | On-policy | Discrete | Learn Q from actual actions taken |
| DQN | Value-based | Off-policy | Discrete | Q-learning + neural nets + replay buffer |
| REINFORCE | Policy gradient | On-policy | Both | Monte Carlo policy gradient |
| A2C/A3C | Actor-critic | On-policy | Both | TD-based advantage + policy gradient |
| PPO | Actor-critic | On-policy | Both | Clipped surrogate objective |
| SAC | Actor-critic | Off-policy | Continuous | Maximum entropy framework |
| TD3 | Actor-critic | Off-policy | Continuous | Twin critics + delayed updates |
| MuZero | Model-based | Off-policy | Discrete | Learned model + MCTS planning |

## Recall
1. How is the feedback in RL different from supervised learning?
2. What does the Bellman equation say?
3. What is the difference between Q-learning and SARSA?
4. Which two tricks make DQN stable?
5. How does PPO keep updates safe, and why does RLHF add a KL penalty?

<details><summary>Answers</summary>

1. RL gets a scalar reward that is often delayed, and the agent generates its own data. Finding which earlier action caused the result (credit assignment) is hard.
2. The value of a state equals the expected immediate reward plus the discounted value of the next state. This recursive form lets us compute values by bootstrapping.
3. Q-learning updates toward max over next actions, so it is off-policy and learns the optimal (risky) cliff path. SARSA uses the action it actually takes next, so it is on-policy and learns a safer path.
4. Experience replay (sample random past transitions to break correlation) and a target network (frozen copy that computes the TD target and is updated only periodically).
5. PPO clips the probability ratio to [1 − ε, 1 + ε], so one step cannot change the policy too much. The KL penalty keeps the LLM close to the SFT model, which stops reward hacking.

</details>

## Related on BackpropBytes
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
