# Sequential Models & Probabilistic Programming Languages

*HMMs · Kalman Filters · Particle Filters · PPLs · Bayesian Neural Networks*

## Idea
Sequential models track a hidden state that changes over time, using noisy observations: predict, observe, correct, repeat. Probabilistic programming languages let you write the model as code and let the computer do the inference.

## Picture
```mermaid
flowchart LR
    accTitle: Sequential Models & Probabilistic Programming Languages
    accDescr: Flowchart: Predict next state uncertainty grows; Observe noisy data; Correct with Bayes uncertainty shrinks; HMM discrete states forward, Viterbi, Baum-Welch; Kalman filter ...
  P["Predict next state<br/>uncertainty grows"] --> O["Observe noisy data"]
  O --> C["Correct with Bayes<br/>uncertainty shrinks"]
  C -->|"posterior becomes next prior"| P
  C --> H["HMM<br/>discrete states<br/>forward, Viterbi, Baum-Welch"]
  C --> K["Kalman filter<br/>continuous, Gaussian<br/>EKF, UKF"]
  C --> PF["Particle filter<br/>weighted samples"]
  H --> PPL["PPLs: PyMC, Stan,<br/>NumPyro, Pyro"]
  K --> PPL
  PF --> PPL
  PPL --> U["Uncertainty<br/>aleatoric vs epistemic"]
```

Sequential models — Hidden Markov Models, Kalman filters, particle filters — track hidden state that changes over time from noisy observations. They powered speech recognition, GPS navigation, and robot localization before deep learning. Probabilistic programming languages (PPLs) sit on top: tools that let you specify generative model as code and let computer handle inference. Together, these ideas form backbone of Bayesian reasoning about changing systems.

## The hidden state problem

Real world problem comes up often: something matters, but you can’t observe it directly. You only see noisy, imperfect reflections.

Doctor can’t see disease directly — only symptoms. Self-driving car can’t see exact position — only GPS readings jittering by few meters. Stock trader can’t see market “regime” — only price moves that could mean anything.

Thing you care about = **hidden state**. Thing you measure = **observation**. Question stays same: given observations, what can we say about hidden state?

Answer is loop. Predict next state. Observe what happens. Correct prediction. Repeat. That loop — predict, observe, correct — drives every sequential model in this section. Bayes’ rule applied again and again, one time step at time.

## A tiny weather station

Make this concrete with toy example we’ll reuse through section.

Imagine small ice cream shop in town with unreliable weather forecast. Weather affects sales: sunny days mean more cones, rainy days mean fewer. But you work in back kitchen with no window. You only see cone count each day. From sales, infer weather.

Start tiny. Weather has two states: **Sunny** and **Rainy**. Each day, you observe three sales levels: **Low** (0–10 cones), **Medium** (11–25 cones), or **High** (26+ cones). Two hidden states. Three observations.

We also know town weather dynamics. If today is sunny, 70% chance tomorrow stays sunny, 30% chance rain comes. If today is rainy, 60% chance tomorrow stays rainy, 40% chance sun returns. These are **transition probabilities** — odds of moving from one hidden state to another.

We also know weather affects sales. On sunny days, 60% chance high sales, 30% medium, 10% low. On rainy days, pattern flips: 10% high, 30% medium, 60% low. These are **emission probabilities** — odds of seeing observation given hidden state.

This tiny setup — two states, three observations, transition matrix, emission matrix — is enough for first sequential model. Keep it handy. We’ll use it for every algorithm below.

## Hidden Markov Models — the discrete case

Ice cream shop setup has formal name: **Hidden Markov Model**, or HMM. “Markov” means hidden state tomorrow depends only on hidden state today — not last week, not last month. Weather tomorrow depends on today’s weather alone. That is **Markov property**: future is independent of past, given present. “Hidden” means state is never observed directly.

HMM has three ingredients. First, hidden states — here, Sunny and Rainy. Second, **transition matrix** A, where Aᵢⱼ is probability of moving from state i to state j. Third, **emission matrix** B, where Bᵢⱼ is probability of observing output j in state i. Also **initial distribution** π, which says what state system starts in.

For weather station:

```text
Transition matrix A:          Emission matrix B:
           Sunny  Rainy              Low   Med   High
  Sunny  [ 0.7    0.3  ]    Sunny  [ 0.1   0.3   0.6  ]
  Rainy  [ 0.4    0.6  ]    Rainy  [ 0.6   0.3   0.1  ]

Initial distribution π:  Sunny = 0.5, Rainy = 0.5
```

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="HMM for the shop: hidden states Sunny and Rainy. Sunny stays sunny 0.7 and turns rainy 0.3; Rainy stays rainy 0.6 and turns sunny 0.4. Sunny emits Low 0.1, Medium 0.3, High 0.6; Rainy emits Low 0.6, Medium 0.3, High 0.1."><title>HMM for the shop: hidden states Sunny and Rainy. Sunny stays sunny 0.7 and turns rainy 0.3; Rainy stays rainy 0.6 and turns sunny 0.4. Sunny emits Low 0.1, Medium 0.3, High 0.6; Rainy emits Low 0.6, Medium 0.3, High 0.1.</title><desc>Top: the hidden weather and its transition odds. Bottom: the sales each weather tends to produce.</desc>
<defs><marker id="b1303aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="bxa" cx="130" cy="100" r="40"/>
<circle class="bx" cx="350" cy="100" r="40"/>
<text x="130" y="105" text-anchor="middle">Sunny</text>
<text x="350" y="105" text-anchor="middle">Rainy</text>
<path class="ln" d="M112,64 C92,14 168,14 148,62" marker-end="url(#b1303aa)"/>
<path class="ln" d="M332,64 C312,14 388,14 368,62" marker-end="url(#b1303aa)"/>
<text class="s" x="130" y="26" text-anchor="middle">0.7</text>
<text class="s" x="350" y="26" text-anchor="middle">0.6</text>
<path class="ln" d="M170,90 H308" marker-end="url(#b1303aa)"/>
<path class="ln" d="M310,112 H172" marker-end="url(#b1303aa)"/>
<text class="s" x="240" y="82" text-anchor="middle">0.3</text>
<text class="s" x="240" y="130" text-anchor="middle">0.4</text>
<text class="s m" x="240" y="162" text-anchor="middle">hidden: transition A</text>
<path class="ln dash" d="M130,140 V182"/>
<rect class="bxa" x="60" y="267" width="40" height="15"/>
<text class="s" x="80" y="261" text-anchor="middle">0.1</text>
<text class="s m" x="80" y="300" text-anchor="middle">Low</text>
<rect class="bxa" x="110" y="237" width="40" height="45"/>
<text class="s" x="130" y="231" text-anchor="middle">0.3</text>
<text class="s m" x="130" y="300" text-anchor="middle">Med</text>
<rect class="bxa" x="160" y="192" width="40" height="90"/>
<text class="s" x="180" y="186" text-anchor="middle">0.6</text>
<text class="s m" x="180" y="300" text-anchor="middle">High</text>
<path class="ln dash" d="M350,140 V182"/>
<rect class="bx" x="280" y="192" width="40" height="90"/>
<text class="s" x="300" y="186" text-anchor="middle">0.6</text>
<text class="s m" x="300" y="300" text-anchor="middle">Low</text>
<rect class="bx" x="330" y="237" width="40" height="45"/>
<text class="s" x="350" y="231" text-anchor="middle">0.3</text>
<text class="s m" x="350" y="300" text-anchor="middle">Med</text>
<rect class="bx" x="380" y="267" width="40" height="15"/>
<text class="s" x="400" y="261" text-anchor="middle">0.1</text>
<text class="s m" x="400" y="300" text-anchor="middle">High</text>
<path class="ln" d="M40,282 H440"/>
<text class="s m" x="240" y="322" text-anchor="middle">seen: sales, emission B</text>
</svg>
<figcaption>Top: the hidden weather and its transition odds. Bottom: the sales each weather tends to produce.</figcaption>
</figure>

Now suppose we observe three days of sales: **High, Medium, Low**. What was weather? HMMs answer that question, and there are three distinct answers.

## The forward algorithm

First question: given model, how likely is this observation sequence? How probable is High, Medium, Low under this weather model? This is **evaluation problem**. **Forward algorithm** solves it.

Intuition: sweep through time left to right, accumulating evidence. At each step, ask: what is probability of each hidden state, given everything observed so far?

Trace it by hand for three-day sequence: High, Medium, Low.

**Day 1: We observe High.** Start with initial distribution (50/50) and multiply by emission probability of High from each state. Sunny gives 0.5 × 0.6 = 0.30. Rainy gives 0.5 × 0.1 = 0.05. After day 1, Sunny looks much more likely. These values — 0.30 for Sunny, 0.05 for Rainy — are **forward probabilities** α₁.

**Day 2: We observe Medium.** For each state today, consider every state yesterday, multiply forward probability by transition probability, sum results, then multiply by today’s emission probability. For Sunny today: (0.30 × 0.7 + 0.05 × 0.4) × 0.3 = 0.069. For Rainy today: (0.30 × 0.3 + 0.05 × 0.6) × 0.3 = 0.036. Sunny still leads, but gap narrows.

**Day 3: We observe Low.** Same procedure. Sunny today: (0.069 × 0.7 + 0.036 × 0.4) × 0.1 = 0.006. Rainy today: (0.069 × 0.3 + 0.036 × 0.6) × 0.6 = 0.025. Now Rainy dominates. Low sales shifted balance.

Total probability of observation sequence is sum of final forward probabilities: 0.006 + 0.025 = 0.031. That is likelihood of High, Medium, Low under weather model.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Forward trellis for High, Medium, Low. Sunny: 0.30, 0.069, 0.006. Rainy: 0.05, 0.036, 0.025. Every state feeds every next state."><title>Forward trellis for High, Medium, Low. Sunny: 0.30, 0.069, 0.006. Rainy: 0.05, 0.036, 0.025. Every state feeds every next state.</title><desc>Each box sums the arrows coming in, then multiplies by the chance of that day’s sales; Rainy wins by day 3.</desc>
<defs><marker id="b1303ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="110" y="24" text-anchor="middle">day 1</text>
<text class="h" x="110" y="42" text-anchor="middle">High</text>
<text class="s m" x="240" y="24" text-anchor="middle">day 2</text>
<text class="h" x="240" y="42" text-anchor="middle">Med</text>
<text class="s m" x="370" y="24" text-anchor="middle">day 3</text>
<text class="h" x="370" y="42" text-anchor="middle">Low</text>
<text class="s" x="10" y="95">Sunny</text>
<text class="s" x="10" y="195">Rainy</text>
<path class="ln" d="M150,90 L198,90" marker-end="url(#b1303ba)"/>
<path class="ln" d="M150,90 L198,187" marker-end="url(#b1303ba)"/>
<path class="ln" d="M150,190 L198,93" marker-end="url(#b1303ba)"/>
<path class="ln" d="M150,190 L198,190" marker-end="url(#b1303ba)"/>
<path class="ln" d="M280,90 L328,90" marker-end="url(#b1303ba)"/>
<path class="ln" d="M280,90 L328,187" marker-end="url(#b1303ba)"/>
<path class="ln" d="M280,190 L328,93" marker-end="url(#b1303ba)"/>
<path class="ln" d="M280,190 L328,190" marker-end="url(#b1303ba)"/>
<rect class="bx" x="70" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="110" y="95" text-anchor="middle">0.30</text>
<rect class="bx" x="70" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="110" y="195" text-anchor="middle">0.05</text>
<rect class="bx" x="200" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="240" y="95" text-anchor="middle">0.069</text>
<rect class="bx" x="200" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="240" y="195" text-anchor="middle">0.036</text>
<rect class="bx" x="330" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="370" y="95" text-anchor="middle">0.006</text>
<rect class="bxo" x="330" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="370" y="195" text-anchor="middle">0.025</text>
<text class="s m" x="10" y="252">each box: sum of (prev × transition) × emission</text>
<text class="s ac" x="10" y="272">add the last column: P(High, Med, Low) ≈ 0.03</text>
</svg>
<figcaption>Each box sums the arrows coming in, then multiplies by the chance of that day’s sales; Rainy wins by day 3.</figcaption>
</figure>

Forward algorithm is powerful because runtime is O(T × K²), where T is sequence length and K is number of hidden states. Without it, we must enumerate every possible state sequence — K^T of them — and that explodes fast.

## The backward algorithm and smoothing

Forward algorithm tells us about past: what is probability of each state given everything seen *up to now*? But if we have complete sequence and want state in middle, forward alone can’t use future observations to refine past estimates.

That is where **backward algorithm** comes in. It sweeps right to left, computing probability of seeing *remaining* observations given each possible state at current time. Information flows backward from future.

Multiply forward and backward probabilities, then normalize. Result is **smoothed** posterior: probability of each state at each time step, given *entire* observation sequence. This is **forward-backward smoothing**. HMM inference workhorse.

First time, this feels like magic trick. Information from past meets information from future; overlap gives best guess. Another view: forward pass is reading mystery novel from beginning, backward pass is reading from end. Combine them, get full picture neither direction gives alone.

## The Viterbi algorithm

Forward-backward gives probability of each state at each time step independently. Sometimes we want something else: single most likely *sequence* of states that explains all observations. That is **decoding problem**. **Viterbi algorithm** solves it.

Subtle but important point: most likely state at each time step might not form most likely *sequence*. Maybe state A is most probable at time 2 and state B at time 3, but transition from A to B has zero probability. Individually best states can be globally inconsistent. Viterbi finds globally best path.

Viterbi is dynamic programming, very close to forward algorithm, with one change: instead of summing over previous states, take *maximum*. At each time step, for each state, remember which previous state gives highest-probability path here. At end, trace back from winning final state to recover best path.

Trace weather example with same observations: High, Medium, Low.

**Day 1 (High):** Sunny: 0.5 × 0.6 = 0.30. Rainy: 0.5 × 0.1 = 0.05. Best predecessor: none. Day 1.

**Day 2 (Medium):** Sunny: max(0.30 × 0.7, 0.05 × 0.4) × 0.3 = max(0.21, 0.02) × 0.3 = 0.063. Best predecessor: Sunny. Rainy: max(0.30 × 0.3, 0.05 × 0.6) × 0.3 = max(0.09, 0.03) × 0.3 = 0.027. Best predecessor: Sunny.

**Day 3 (Low):** Sunny: max(0.063 × 0.7, 0.027 × 0.4) × 0.1 = 0.0044. Best predecessor: Sunny. Rainy: max(0.063 × 0.3, 0.027 × 0.6) × 0.6 = max(0.019, 0.016) × 0.6 = 0.011. Best predecessor: Sunny.

**Trace back:** Day 3 winner is Rainy (0.011 > 0.0044). Best predecessor at day 2 was Sunny. Sunny’s best predecessor at day 1 was Sunny. Most likely weather sequence: **Sunny → Sunny → Rainy**.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Viterbi trellis. Sunny: 0.30, 0.063, 0.0044. Rainy: 0.05, 0.027, 0.011. Every best predecessor is Sunny. The best path is Sunny, Sunny, Rainy."><title>Viterbi trellis. Sunny: 0.30, 0.063, 0.0044. Rainy: 0.05, 0.027, 0.011. Every best predecessor is Sunny. The best path is Sunny, Sunny, Rainy.</title><desc>Keep only the best arrow into each box, then trace back from the winner: Sunny → Sunny → Rainy.</desc>
<defs><marker id="b1303ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1303cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="110" y="24" text-anchor="middle">day 1</text>
<text class="h" x="110" y="42" text-anchor="middle">High</text>
<text class="s m" x="240" y="24" text-anchor="middle">day 2</text>
<text class="h" x="240" y="42" text-anchor="middle">Med</text>
<text class="s m" x="370" y="24" text-anchor="middle">day 3</text>
<text class="h" x="370" y="42" text-anchor="middle">Low</text>
<text class="s" x="10" y="95">Sunny</text>
<text class="s" x="10" y="195">Rainy</text>
<path class="la" d="M150,90 L198,90" marker-end="url(#b1303ca)"/>
<path class="ln dash" d="M150,90 L198,187" marker-end="url(#b1303cb)"/>
<path class="ln dash" d="M280,90 L328,90" marker-end="url(#b1303cb)"/>
<path class="la" d="M280,90 L328,187" marker-end="url(#b1303ca)"/>
<rect class="bxa" x="70" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="110" y="95" text-anchor="middle">0.30</text>
<rect class="bx" x="70" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="110" y="195" text-anchor="middle">0.05</text>
<rect class="bxa" x="200" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="240" y="95" text-anchor="middle">0.063</text>
<rect class="bx" x="200" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="240" y="195" text-anchor="middle">0.027</text>
<rect class="bx" x="330" y="70" width="80" height="40" rx="5"/>
<text class="mono" x="370" y="95" text-anchor="middle">0.0044</text>
<rect class="bxo" x="330" y="170" width="80" height="40" rx="5"/>
<text class="mono" x="370" y="195" text-anchor="middle">0.011</text>
<text class="s m" x="10" y="252">each box: max of (prev × transition) × emission</text>
<text class="s ac" x="10" y="272">best path: Sunny → Sunny → Rainy</text>
</svg>
<figcaption>Keep only the best arrow into each box, then trace back from the winner: Sunny → Sunny → Rainy.</figcaption>
</figure>

This makes intuitive sense. High sales on day 1 suggest sun, medium sales on day 2 could go either way but Sunny-to-Sunny is strong transition, and low sales on day 3 finally flips state to Rainy.

This algorithm powered speech recognition for decades — finding most likely word sequence from stream of audio features. It also drives gene finding in bioinformatics, where hidden states are “coding region” and “non-coding region” of DNA.

## Learning the model — Baum-Welch

So far, we assumed transition and emission matrices are known. Usually they aren’t. We have pile of observation sequences and need to *learn* model parameters. That is **learning problem**. **Baum-Welch algorithm** solves it: Expectation-Maximization (EM) specialized for HMMs.

Idea: start with random guesses for A, B, and π. Run forward-backward to estimate which states system was probably in at each time step (E-step). Use those estimates to update transition and emission probabilities (M-step). Repeat until parameters stop changing.

Each iteration is guaranteed to increase, or at least not decrease, likelihood of observed data. But like all EM algorithms, it can get stuck in local optima. In practice, run it multiple times from different starting points and keep best result.

```python
from hmmlearn import hmm
import numpy as np

np.random.seed(42)

# Our ice cream shop: 2 hidden weather states, 3 observation levels
true_model = hmm.CategoricalHMM(n_components=2, n_iter=100)
true_model.startprob_ = np.array([0.5, 0.5])
true_model.transmat_ = np.array([[0.7, 0.3],
                                  [0.4, 0.6]])
true_model.emissionprob_ = np.array([[0.1, 0.3, 0.6],   # Sunny
                                      [0.6, 0.3, 0.1]])  # Rainy

# Generate 500 days of observations
observations, true_states = true_model.sample(500)

# Now pretend we only see the observations.
# Learn the model from scratch.
learned = hmm.CategoricalHMM(n_components=2, n_iter=200, random_state=42)
learned.fit(observations)

print("True transition matrix:")
print(true_model.transmat_.round(2))
print("\nLearned transition matrix:")
print(learned.transmat_.round(2))

# Decode: what weather sequence best explains the sales?
predicted_states = learned.predict(observations)
accuracy = np.mean(predicted_states == true_states)
print(f"\nState recovery accuracy: {accuracy:.1%}")
```

Last block does something remarkable. We gave model 500 days of sales numbers — nothing about weather — and it recovered transition structure almost exactly. State labels might be swapped (Baum-Welch doesn’t know which state is “Sunny”), but structure is there.

## Kalman filters — the continuous case

HMMs assume hidden state jumps between fixed categories. Kalman filters solve same predict-observe-correct problem, but for *continuous* states. Instead of “Sunny or Rainy,” hidden state is number — or vector of numbers — like position and velocity of moving object.

Adapt ice cream scenario. Instead of discrete weather states, hidden state is actual **temperature** outside — continuous number. You still can’t see it from kitchen, but temperature directly affects cone sales. Sales count is noisy temperature measurement. Temperature also evolves smoothly: today’s temperature is roughly yesterday’s temperature plus random variation.

Kalman filter makes two assumptions that give closed-form solution. First, dynamics are **linear**: state at time t is linear function of state at time t-1, plus Gaussian noise. Second, observations are **linear** functions of state, again plus Gaussian noise. Under these assumptions, posterior over hidden state stays Gaussian, and update formulas are exact.

## The predict-update cycle

Kalman filter alternates between two steps. Helpful picture: breathing. Inhale: predict. Exhale: update.

**Predict:** Before new observation, push current estimate forward with dynamics model. “If temperature was 22°C yesterday and drifts slowly, predict about 22°C today.” But uncertainty *grows* during prediction — world had chance to do something unexpected. Gaussian bell curve widens.

**Update:** Now observe today’s ice cream sales. They suggest 25°C. But sales are noisy. Update blends prediction with measurement, weighted by confidence in each. If prediction is very certain, trust it more. If measurement is very precise, trust that more. Blending factor is **Kalman gain**.

Kalman gain, K, is number between 0 and 1 (in 1D case). When K is near 1, trust measurement more than prediction — model is uncertain. When K is near 0, trust prediction more — measurement is noisy. It is trust knob filter adjusts automatically at each time step from relative uncertainties.

After update, uncertainty *shrinks*. Bell curve narrows. Then cycle repeats. Predict (uncertainty grows), update (uncertainty shrinks), predict, update. Same predict-observe-correct loop as HMMs, now in continuous domain.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Kalman update on a temperature axis. Prediction centered at 22 degrees, measurement at 25 degrees, equal spread. With gain K = 0.5 the update lands at 23.5 degrees with a narrower curve."><title>Kalman update on a temperature axis. Prediction centered at 22 degrees, measurement at 25 degrees, equal spread. With gain K = 0.5 the update lands at 23.5 degrees with a narrower curve.</title><desc>The update sits between prediction and measurement and is narrower than both.</desc>
<path class="ln" d="M30,190 H450"/>
<path class="ln" d="M62.3,190 v5"/>
<text class="s m" x="62.3077" y="210" text-anchor="middle">18</text>
<path class="ln" d="M126.9,190 v5"/>
<text class="s m" x="126.923" y="210" text-anchor="middle">20</text>
<path class="ln" d="M191.5,190 v5"/>
<text class="s m" x="191.538" y="210" text-anchor="middle">22</text>
<path class="ln" d="M256.2,190 v5"/>
<text class="s m" x="256.154" y="210" text-anchor="middle">24</text>
<path class="ln" d="M320.8,190 v5"/>
<text class="s m" x="320.769" y="210" text-anchor="middle">26</text>
<path class="ln" d="M385.4,190 v5"/>
<text class="s m" x="385.385" y="210" text-anchor="middle">28</text>
<path class="ln" d="M450.0,190 v5"/>
<text class="s m" x="450" y="210" text-anchor="middle">30</text>
<text class="s m" x="450" y="228" text-anchor="end">°C</text>
<path class="ln dash" d="M30.0,189.8 L33.0,189.8 L36.0,189.8 L39.0,189.7 L42.0,189.6 L45.0,189.5 L48.0,189.4 L51.0,189.3 L54.0,189.1 L57.0,188.9 L60.0,188.7 L63.0,188.4 L66.0,188.1 L69.0,187.7 L72.0,187.2 L75.0,186.7 L78.0,186.1 L81.0,185.4 L84.0,184.6 L87.0,183.7 L90.0,182.7 L93.0,181.5 L96.0,180.2 L99.0,178.8 L102.0,177.1 L105.0,175.4 L108.0,173.4 L111.0,171.3 L114.0,169.0 L117.0,166.5 L120.0,163.9 L123.0,161.1 L126.0,158.1 L129.0,154.9 L132.0,151.7 L135.0,148.3 L138.0,144.7 L141.0,141.2 L144.0,137.5 L147.0,133.8 L150.0,130.2 L153.0,126.6 L156.0,123.0 L159.0,119.6 L162.0,116.3 L165.0,113.2 L168.0,110.4 L171.0,107.7 L174.0,105.4 L177.0,103.4 L180.0,101.7 L183.0,100.4 L186.0,99.5 L189.0,99.0 L192.0,98.8 L195.0,99.1 L198.0,99.7 L201.0,100.8 L204.0,102.2 L207.0,104.0 L210.0,106.1 L213.0,108.5 L216.0,111.2 L219.0,114.2 L222.0,117.3 L225.0,120.6 L228.0,124.1 L231.0,127.7 L234.0,131.3 L237.0,135.0 L240.0,138.6 L243.0,142.3 L246.0,145.8 L249.0,149.3 L252.0,152.7 L255.0,155.9 L258.0,159.0 L261.0,162.0 L264.0,164.7 L267.0,167.3 L270.0,169.7 L273.0,172.0 L276.0,174.1 L279.0,175.9 L282.0,177.7 L285.0,179.2 L288.0,180.6 L291.0,181.9 L294.0,183.0 L297.0,184.0 L300.0,184.9 L303.0,185.6 L306.0,186.3 L309.0,186.9 L312.0,187.4 L315.0,187.8 L318.0,188.2 L321.0,188.5 L324.0,188.7 L327.0,189.0 L330.0,189.2 L333.0,189.3 L336.0,189.4 L339.0,189.6 L342.0,189.6 L345.0,189.7 L348.0,189.8 L351.0,189.8 L354.0,189.9 L357.0,189.9 L360.0,189.9 L363.0,189.9 L366.0,189.9 L369.0,190.0 L372.0,190.0 L375.0,190.0 L378.0,190.0 L381.0,190.0 L384.0,190.0 L387.0,190.0 L390.0,190.0 L393.0,190.0 L396.0,190.0 L399.0,190.0 L402.0,190.0 L405.0,190.0 L408.0,190.0 L411.0,190.0 L414.0,190.0 L417.0,190.0 L420.0,190.0 L423.0,190.0 L426.0,190.0 L429.0,190.0 L432.0,190.0 L435.0,190.0 L438.0,190.0 L441.0,190.0 L444.0,190.0 L447.0,190.0 L450.0,190.0"/>
<path class="lw" d="M30.0,190.0 L33.0,190.0 L36.0,190.0 L39.0,190.0 L42.0,190.0 L45.0,190.0 L48.0,190.0 L51.0,190.0 L54.0,190.0 L57.0,190.0 L60.0,190.0 L63.0,190.0 L66.0,190.0 L69.0,190.0 L72.0,190.0 L75.0,190.0 L78.0,190.0 L81.0,190.0 L84.0,190.0 L87.0,190.0 L90.0,190.0 L93.0,190.0 L96.0,190.0 L99.0,190.0 L102.0,190.0 L105.0,190.0 L108.0,190.0 L111.0,190.0 L114.0,189.9 L117.0,189.9 L120.0,189.9 L123.0,189.9 L126.0,189.9 L129.0,189.8 L132.0,189.8 L135.0,189.7 L138.0,189.6 L141.0,189.6 L144.0,189.4 L147.0,189.3 L150.0,189.2 L153.0,189.0 L156.0,188.7 L159.0,188.5 L162.0,188.2 L165.0,187.8 L168.0,187.4 L171.0,186.9 L174.0,186.3 L177.0,185.6 L180.0,184.9 L183.0,184.0 L186.0,183.0 L189.0,181.9 L192.0,180.6 L195.0,179.2 L198.0,177.7 L201.0,175.9 L204.0,174.1 L207.0,172.0 L210.0,169.7 L213.0,167.3 L216.0,164.7 L219.0,162.0 L222.0,159.0 L225.0,155.9 L228.0,152.7 L231.0,149.3 L234.0,145.8 L237.0,142.3 L240.0,138.6 L243.0,135.0 L246.0,131.3 L249.0,127.7 L252.0,124.1 L255.0,120.6 L258.0,117.3 L261.0,114.2 L264.0,111.2 L267.0,108.5 L270.0,106.1 L273.0,104.0 L276.0,102.2 L279.0,100.8 L282.0,99.7 L285.0,99.1 L288.0,98.8 L291.0,99.0 L294.0,99.5 L297.0,100.4 L300.0,101.7 L303.0,103.4 L306.0,105.4 L309.0,107.7 L312.0,110.4 L315.0,113.2 L318.0,116.3 L321.0,119.6 L324.0,123.0 L327.0,126.6 L330.0,130.2 L333.0,133.8 L336.0,137.5 L339.0,141.2 L342.0,144.7 L345.0,148.3 L348.0,151.7 L351.0,154.9 L354.0,158.1 L357.0,161.1 L360.0,163.9 L363.0,166.5 L366.0,169.0 L369.0,171.3 L372.0,173.4 L375.0,175.4 L378.0,177.1 L381.0,178.8 L384.0,180.2 L387.0,181.5 L390.0,182.7 L393.0,183.7 L396.0,184.6 L399.0,185.4 L402.0,186.1 L405.0,186.7 L408.0,187.2 L411.0,187.7 L414.0,188.1 L417.0,188.4 L420.0,188.7 L423.0,188.9 L426.0,189.1 L429.0,189.3 L432.0,189.4 L435.0,189.5 L438.0,189.6 L441.0,189.7 L444.0,189.8 L447.0,189.8 L450.0,189.8"/>
<path class="lo" d="M30.0,190.0 L33.0,190.0 L36.0,190.0 L39.0,190.0 L42.0,190.0 L45.0,190.0 L48.0,190.0 L51.0,190.0 L54.0,190.0 L57.0,190.0 L60.0,190.0 L63.0,190.0 L66.0,190.0 L69.0,190.0 L72.0,190.0 L75.0,190.0 L78.0,190.0 L81.0,190.0 L84.0,190.0 L87.0,190.0 L90.0,190.0 L93.0,190.0 L96.0,190.0 L99.0,190.0 L102.0,190.0 L105.0,190.0 L108.0,190.0 L111.0,190.0 L114.0,189.9 L117.0,189.9 L120.0,189.9 L123.0,189.8 L126.0,189.8 L129.0,189.7 L132.0,189.6 L135.0,189.4 L138.0,189.2 L141.0,188.9 L144.0,188.6 L147.0,188.1 L150.0,187.5 L153.0,186.8 L156.0,185.9 L159.0,184.8 L162.0,183.4 L165.0,181.8 L168.0,179.8 L171.0,177.4 L174.0,174.7 L177.0,171.5 L180.0,167.8 L183.0,163.6 L186.0,159.0 L189.0,153.8 L192.0,148.2 L195.0,142.1 L198.0,135.6 L201.0,128.7 L204.0,121.6 L207.0,114.3 L210.0,106.9 L213.0,99.7 L216.0,92.7 L219.0,86.1 L222.0,79.9 L225.0,74.5 L228.0,69.8 L231.0,66.1 L234.0,63.3 L237.0,61.6 L240.0,61.0 L243.0,61.6 L246.0,63.3 L249.0,66.1 L252.0,69.8 L255.0,74.5 L258.0,79.9 L261.0,86.1 L264.0,92.7 L267.0,99.7 L270.0,106.9 L273.0,114.3 L276.0,121.6 L279.0,128.7 L282.0,135.6 L285.0,142.1 L288.0,148.2 L291.0,153.8 L294.0,159.0 L297.0,163.6 L300.0,167.8 L303.0,171.5 L306.0,174.7 L309.0,177.4 L312.0,179.8 L315.0,181.8 L318.0,183.4 L321.0,184.8 L324.0,185.9 L327.0,186.8 L330.0,187.5 L333.0,188.1 L336.0,188.6 L339.0,188.9 L342.0,189.2 L345.0,189.4 L348.0,189.6 L351.0,189.7 L354.0,189.8 L357.0,189.8 L360.0,189.9 L363.0,189.9 L366.0,189.9 L369.0,190.0 L372.0,190.0 L375.0,190.0 L378.0,190.0 L381.0,190.0 L384.0,190.0 L387.0,190.0 L390.0,190.0 L393.0,190.0 L396.0,190.0 L399.0,190.0 L402.0,190.0 L405.0,190.0 L408.0,190.0 L411.0,190.0 L414.0,190.0 L417.0,190.0 L420.0,190.0 L423.0,190.0 L426.0,190.0 L429.0,190.0 L432.0,190.0 L435.0,190.0 L438.0,190.0 L441.0,190.0 L444.0,190.0 L447.0,190.0 L450.0,190.0"/>
<text class="s m" x="161.538" y="88.8132" text-anchor="end">predict 22</text>
<text class="s wa" x="318.462" y="88.8132">sensor 25</text>
<text class="s ok" x="240" y="51.049" text-anchor="middle">update 23.5</text>
<text class="s mono" x="30" y="254">x = 22 + K × (25 − 22) = 23.5, with K = 0.5</text>
<text class="s m" x="30" y="278">K near 1: trust sensor. K near 0: trust prediction.</text>
</svg>
<figcaption>The update sits between prediction and measurement and is narrower than both.</figcaption>
</figure>

```python
import numpy as np

class KalmanFilter1D:
    def __init__(self, process_noise=0.1, measurement_noise=1.0,
                 initial_estimate=0.0, initial_uncertainty=1.0):
        self.Q = process_noise       # how much the state drifts each step
        self.R = measurement_noise   # how noisy the sensor is
        self.x = initial_estimate    # our best guess of the state
        self.P = initial_uncertainty # how uncertain we are about x

    def predict(self):
        # State doesn't change (random walk), but uncertainty grows
        self.P = self.P + self.Q

    def update(self, measurement):
        # Kalman gain: how much to trust the measurement
        K = self.P / (self.P + self.R)
        # Blend prediction with measurement
        self.x = self.x + K * (measurement - self.x)

        # Uncertainty shrinks after seeing data
        self.P = (1 - K) * self.P

        return self.x, self.P, K

# Simulate: true temperature drifts, we measure noisily
np.random.seed(42)
true_temps = 20 + np.cumsum(np.random.randn(30) * 0.5)
measurements = true_temps + np.random.randn(30) * 3.0

kf = KalmanFilter1D(process_noise=0.25, measurement_noise=9.0)
estimates = []
for z in measurements:
    kf.predict()
    est, unc, gain = kf.update(z)
    estimates.append(est)

mse_raw = np.mean((measurements - true_temps)**2)
mse_filtered = np.mean((np.array(estimates) - true_temps)**2)
print(f"Raw measurement MSE:   {mse_raw:.2f}")
print(f"Kalman filtered MSE:   {mse_filtered:.2f}")
print(f"Noise reduction:       {(1 - mse_filtered/mse_raw)*100:.0f}%")
```

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Uncertainty P over 8 steps of the code above, with Q 0.25 and R 9. Each predict raises P by 0.25, each update cuts it by a factor 1 minus K. P settles between about 1.35 and 1.6, and K settles near 0.15."><title>Uncertainty P over 8 steps of the code above, with Q 0.25 and R 9. Each predict raises P by 0.25, each update cuts it by a factor 1 minus K. P settles between about 1.35 and 1.6, and K settles near 0.15.</title><desc>Predict pushes uncertainty up, update pulls it down; with a noisy sensor (R = 9) the gain stays small, about 0.15.</desc>
<path class="ln" d="M60,40 V200 H456"/>
<path class="ln" d="M55,178.0 h5"/>
<text class="s m" x="51" y="182" text-anchor="end">1.0</text>
<path class="ln" d="M55,134.0 h5"/>
<text class="s m" x="51" y="138" text-anchor="end">1.2</text>
<path class="ln" d="M55,90.0 h5"/>
<text class="s m" x="51" y="94" text-anchor="end">1.4</text>
<path class="ln" d="M55,46.0 h5"/>
<text class="s m" x="51" y="50" text-anchor="end">1.6</text>
<text class="s m" x="60" y="220" text-anchor="middle">0</text>
<text class="s m" x="157.5" y="220" text-anchor="middle">2</text>
<text class="s m" x="255" y="220" text-anchor="middle">4</text>
<text class="s m" x="352.5" y="220" text-anchor="middle">6</text>
<text class="s m" x="450" y="220" text-anchor="middle">8</text>
<text class="s m" x="450" y="240" text-anchor="end">step</text>
<text class="s m" x="14" y="28">P (uncertainty)</text>
<path class="la" d="M60.0,178.0 L84.4,123.0 L108.8,156.5 L133.1,101.5 L157.5,140.1 L181.9,85.1 L206.2,127.8 L230.6,72.8 L255.0,118.7 L279.4,63.7 L303.8,112.0 L328.1,57.0 L352.5,107.1 L376.9,52.1 L401.2,103.5 L425.6,48.5 L450.0,101.0"/>
<text class="s wa" x="206.25" y="156">up: predict, + Q (0.25)</text>
<text class="s ok" x="206.25" y="178">down: update, × (1 − K)</text>
<text class="s mono" x="30" y="266">K = P / (P + R): 0.12 at step 1, about 0.15 by step 8</text>
</svg>
<figcaption>Predict pushes uncertainty up, update pulls it down; with a noisy sensor (R = 9) the gain stays small, about 0.15.</figcaption>
</figure>

Kalman filter usually cuts measurement error sharply. Nothing mystical. It uses fact that true state changes slowly, so each new measurement can be averaged against accumulated history. Remarkable part: it does this *optimally* for linear-Gaussian case. No better estimator exists under those assumptions. Rudolf Kalman proved this in 1960, and it remains one of engineering’s most deployed algorithms.

## When linearity breaks — EKF and UKF

Standard Kalman filter is beautiful, but limited: it requires linear dynamics. Real systems rarely stay linear. Rocket trajectory uses trigonometry. Robot arm kinematics uses nonlinear joint angles. Ice cream sales may relate nonlinearly to temperature — above 35°C, people stay indoors and sales drop.

Two extensions handle this, each with different philosophy.

**Extended Kalman Filter (EKF)** uses brute force: linearize nonlinear dynamics at each time step with first-order Taylor expansion. It computes Jacobian (matrix of partial derivatives) of dynamics function and observation function, then runs standard Kalman equations on linearized versions. This works when nonlinearity is mild — gentle curve roughly straight over uncertainty range. It remains workhorse for GPS and inertial navigation. But if nonlinearity is strong, linearization can be poor, and filter can diverge.

**Unscented Kalman Filter (UKF)** uses cleverer move. Instead of linearizing function, it picks small set of carefully chosen sample points — **sigma points** — and pushes them through actual nonlinear function. Then it recovers Gaussian approximation from transformed points. No Jacobians needed. Key insight: easier to approximate Gaussian distribution than arbitrary nonlinear function. UKF is more accurate than EKF for strongly nonlinear systems, and only slightly more expensive.

Rule of thumb: if you can compute Jacobians and nonlinearity is gentle, EKF is fine. If Jacobians hurt or nonlinearity is strong, use UKF. If UKF still struggles, use particle filters.

## Particle filters — throwing darts at the posterior

Kalman filter and its extensions make one crucial assumption: posterior is Gaussian. Fine when posterior is roughly bell-shaped. But what about multiple peaks? If robot is lost in building and three corridors look same, posterior over location has three modes. Gaussian can’t represent that.

**Particle filters**, also called **sequential Monte Carlo**, drop Gaussian assumption entirely. Instead of tracking posterior as mean and covariance, they represent it as cloud of weighted samples — **particles** — spread across state space.

Useful analogy: cat in dark warehouse. You can’t see anything, but you have microphone. Scatter 1,000 imaginary copies of cat across warehouse — those are particles. When you hear meow, check which particles lie near apparent sound source. Those particles get higher weights. Low-weight particles are probably wrong. Then **resample**: draw new set of 1,000 particles, biased toward high-weight ones. Well-placed particles get duplicated; badly placed ones vanish. Then each particle takes random step (dynamics). Hear another meow. Repeat.

Over time, particles converge on cat’s true location, even if multiple spots were plausible at start. Posterior can be multimodal, heavy-tailed, whatever. Particles don’t care.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Particle filter in four rows: particles spread evenly; particles near the meow get big weights; resampling copies heavy particles and drops light ones; each particle then takes a small random step."><title>Particle filter in four rows: particles spread evenly; particles near the meow get big weights; resampling copies heavy particles and drops light ones; each particle then takes a small random step.</title><desc>Weight by how well each particle explains the meow, copy the heavy ones, drop the light ones, then move.</desc>
<text class="s" x="10" y="55">1 scatter</text>
<path class="gr" d="M104,70 H466"/>
<text class="s" x="10" y="111">2 weight</text>
<path class="gr" d="M104,126 H466"/>
<text class="s" x="10" y="167">3 resample</text>
<path class="gr" d="M104,182 H466"/>
<text class="s" x="10" y="223">4 move</text>
<path class="gr" d="M104,238 H466"/>
<path class="ln dash" d="M330,30 V234"/>
<text class="s m" x="330" y="22" text-anchor="middle">meow here</text>
<circle class="fm" cx="193.288" cy="50" r="3"/>
<circle class="fm" cx="300.48" cy="50" r="3"/>
<circle class="fm" cx="239.484" cy="50" r="3"/>
<circle class="fm" cx="321.372" cy="50" r="3"/>
<circle class="fm" cx="329.002" cy="50" r="3"/>
<circle class="fm" cx="132.935" cy="50" r="3"/>
<circle class="fm" cx="114.609" cy="50" r="3"/>
<circle class="fm" cx="403.114" cy="50" r="3"/>
<circle class="fm" cx="200.774" cy="50" r="3"/>
<circle class="fm" cx="192.016" cy="50" r="3"/>
<circle class="fm" cx="458.476" cy="50" r="3"/>
<circle class="fm" cx="274.592" cy="50" r="3"/>
<circle class="fm" cx="402.762" cy="50" r="3"/>
<circle class="fm" cx="276.724" cy="50" r="3"/>
<circle class="fm" cx="333.674" cy="50" r="3"/>
<circle class="fm" cx="162.716" cy="50" r="3"/>
<circle class="fm" cx="332.201" cy="50" r="3"/>
<circle class="fm" cx="413.816" cy="50" r="3"/>
<circle class="fm" cx="293.113" cy="50" r="3"/>
<circle class="fm" cx="369.438" cy="50" r="3"/>
<circle class="fm" cx="344.994" cy="50" r="3"/>
<circle class="fm" cx="132.411" cy="50" r="3"/>
<circle class="fm" cx="375.381" cy="50" r="3"/>
<circle class="fm" cx="316.885" cy="50" r="3"/>
<circle class="fm" cx="215.444" cy="50" r="3"/>
<circle class="fm" cx="120.854" cy="50" r="3"/>
<circle class="fm" cx="412.935" cy="50" r="3"/>
<circle class="fm" cx="275.462" cy="50" r="3"/>
<circle class="fm" cx="361.588" cy="50" r="3"/>
<circle class="fm" cx="417.584" cy="50" r="3"/>
<circle class="fm" cx="359.945" cy="50" r="3"/>
<circle class="fm" cx="432.385" cy="50" r="3"/>
<circle class="fm" cx="248.237" cy="50" r="3"/>
<circle class="fm" cx="390.318" cy="50" r="3"/>
<circle class="fm" cx="265.617" cy="50" r="3"/>
<circle class="fm" cx="437.455" cy="50" r="3"/>
<circle class="fm" cx="417.603" cy="50" r="3"/>
<circle class="fm" cx="144.109" cy="50" r="3"/>
<circle class="fm" cx="157.589" cy="50" r="3"/>
<circle class="fm" cx="185.945" cy="50" r="3"/>
<circle class="fm" cx="193.288" cy="106" r="1.50928"/>
<circle class="fa" cx="300.48" cy="106" r="5.93719"/>
<circle class="fm" cx="239.484" cy="106" r="1.85163"/>
<circle class="fa" cx="321.372" cy="106" r="7.34732"/>
<circle class="fa" cx="329.002" cy="106" r="7.49793"/>
<circle class="fm" cx="132.935" cy="106" r="1.50001"/>
<circle class="fm" cx="114.609" cy="106" r="1.5"/>
<circle class="fm" cx="403.114" cy="106" r="2.44248"/>
<circle class="fm" cx="200.774" cy="106" r="1.51849"/>
<circle class="fm" cx="192.016" cy="106" r="1.50822"/>
<circle class="fm" cx="458.476" cy="106" r="1.51977"/>
<circle class="fa" cx="274.592" cy="106" r="3.57245"/>
<circle class="fm" cx="402.762" cy="106" r="2.45942"/>
<circle class="fa" cx="276.724" cy="106" r="3.74553"/>
<circle class="fa" cx="333.674" cy="106" r="7.47202"/>
<circle class="fm" cx="162.716" cy="106" r="1.50037"/>
<circle class="fa" cx="332.201" cy="106" r="7.48994"/>
<circle class="fm" cx="413.816" cy="106" r="2.0269"/>
<circle class="fa" cx="293.113" cy="106" r="5.24578"/>
<circle class="fa" cx="369.438" cy="106" r="5.00152"/>
<circle class="fa" cx="344.994" cy="106" r="7.05064"/>
<circle class="fm" cx="132.411" cy="106" r="1.50001"/>
<circle class="fa" cx="375.381" cy="106" r="4.44077"/>
<circle class="fa" cx="316.885" cy="106" r="7.15308"/>
<circle class="fm" cx="215.444" cy="106" r="1.56378"/>
<circle class="fm" cx="120.854" cy="106" r="1.5"/>
<circle class="fm" cx="412.935" cy="106" r="2.0544"/>
<circle class="fa" cx="275.462" cy="106" r="3.64224"/>
<circle class="fa" cx="361.588" cy="106" r="5.74717"/>
<circle class="fm" cx="417.584" cy="106" r="1.9213"/>
<circle class="fa" cx="359.945" cy="106" r="5.89848"/>
<circle class="fm" cx="432.385" cy="106" r="1.65914"/>
<circle class="fm" cx="248.237" cy="106" r="2.09271"/>
<circle class="fm" cx="390.318" cy="106" r="3.20228"/>
<circle class="fm" cx="265.617" cy="106" r="2.92828"/>
<circle class="fm" cx="437.455" cy="106" r="1.6101"/>
<circle class="fm" cx="417.603" cy="106" r="1.92082"/>
<circle class="fm" cx="144.109" cy="106" r="1.50004"/>
<circle class="fm" cx="157.589" cy="106" r="1.5002"/>
<circle class="fm" cx="185.945" cy="106" r="1.50454"/>
<circle class="fa" cx="300.48" cy="158" r="3"/>
<circle class="fa" cx="300.48" cy="162" r="3"/>
<circle class="fa" cx="239.484" cy="158" r="3"/>
<circle class="fa" cx="321.372" cy="158" r="3"/>
<circle class="fa" cx="321.372" cy="162" r="3"/>
<circle class="fa" cx="321.372" cy="166" r="3"/>
<circle class="fa" cx="329.002" cy="158" r="3"/>
<circle class="fa" cx="329.002" cy="162" r="3"/>
<circle class="fa" cx="329.002" cy="166" r="3"/>
<circle class="fa" cx="403.114" cy="158" r="3"/>
<circle class="fa" cx="274.592" cy="158" r="3"/>
<circle class="fa" cx="276.724" cy="158" r="3"/>
<circle class="fa" cx="276.724" cy="162" r="3"/>
<circle class="fa" cx="333.674" cy="158" r="3"/>
<circle class="fa" cx="333.674" cy="162" r="3"/>
<circle class="fa" cx="333.674" cy="166" r="3"/>
<circle class="fa" cx="332.201" cy="158" r="3"/>
<circle class="fa" cx="332.201" cy="162" r="3"/>
<circle class="fa" cx="332.201" cy="166" r="3"/>
<circle class="fa" cx="293.113" cy="158" r="3"/>
<circle class="fa" cx="293.113" cy="162" r="3"/>
<circle class="fa" cx="369.438" cy="158" r="3"/>
<circle class="fa" cx="369.438" cy="162" r="3"/>
<circle class="fa" cx="344.994" cy="158" r="3"/>
<circle class="fa" cx="344.994" cy="162" r="3"/>
<circle class="fa" cx="344.994" cy="166" r="3"/>
<circle class="fa" cx="375.381" cy="158" r="3"/>
<circle class="fa" cx="375.381" cy="162" r="3"/>
<circle class="fa" cx="316.885" cy="158" r="3"/>
<circle class="fa" cx="316.885" cy="162" r="3"/>
<circle class="fa" cx="316.885" cy="166" r="3"/>
<circle class="fa" cx="275.462" cy="158" r="3"/>
<circle class="fa" cx="275.462" cy="162" r="3"/>
<circle class="fa" cx="361.588" cy="158" r="3"/>
<circle class="fa" cx="361.588" cy="162" r="3"/>
<circle class="fa" cx="359.945" cy="158" r="3"/>
<circle class="fa" cx="359.945" cy="162" r="3"/>
<circle class="fa" cx="359.945" cy="166" r="3"/>
<circle class="fa" cx="390.318" cy="158" r="3"/>
<circle class="fa" cx="265.617" cy="158" r="3"/>
<circle class="fo" cx="286.334" cy="218" r="3"/>
<circle class="fo" cx="286.702" cy="218" r="3"/>
<circle class="fo" cx="247.518" cy="218" r="3"/>
<circle class="fo" cx="293.845" cy="218" r="3"/>
<circle class="fo" cx="319.651" cy="218" r="3"/>
<circle class="fo" cx="294.299" cy="218" r="3"/>
<circle class="fo" cx="342.214" cy="218" r="3"/>
<circle class="fo" cx="331.437" cy="218" r="3"/>
<circle class="fo" cx="345.278" cy="218" r="3"/>
<circle class="fo" cx="397.064" cy="218" r="3"/>
<circle class="fo" cx="279.371" cy="218" r="3"/>
<circle class="fo" cx="273.293" cy="218" r="3"/>
<circle class="fo" cx="267.864" cy="218" r="3"/>
<circle class="fo" cx="335.418" cy="218" r="3"/>
<circle class="fo" cx="318.587" cy="218" r="3"/>
<circle class="fo" cx="329.418" cy="218" r="3"/>
<circle class="fo" cx="340.56" cy="218" r="3"/>
<circle class="fo" cx="332.892" cy="218" r="3"/>
<circle class="fo" cx="327.278" cy="218" r="3"/>
<circle class="fo" cx="319.387" cy="218" r="3"/>
<circle class="fo" cx="293.811" cy="218" r="3"/>
<circle class="fo" cx="362.396" cy="218" r="3"/>
<circle class="fo" cx="371.353" cy="218" r="3"/>
<circle class="fo" cx="338.72" cy="218" r="3"/>
<circle class="fo" cx="340.373" cy="218" r="3"/>
<circle class="fo" cx="340.792" cy="218" r="3"/>
<circle class="fo" cx="399.684" cy="218" r="3"/>
<circle class="fo" cx="375.652" cy="218" r="3"/>
<circle class="fo" cx="318.992" cy="218" r="3"/>
<circle class="fo" cx="324.975" cy="218" r="3"/>
<circle class="fo" cx="341.087" cy="218" r="3"/>
<circle class="fo" cx="272.778" cy="218" r="3"/>
<circle class="fo" cx="267.976" cy="218" r="3"/>
<circle class="fo" cx="391.284" cy="218" r="3"/>
<circle class="fo" cx="344.073" cy="218" r="3"/>
<circle class="fo" cx="355.539" cy="218" r="3"/>
<circle class="fo" cx="367.948" cy="218" r="3"/>
<circle class="fo" cx="387.349" cy="218" r="3"/>
<circle class="fo" cx="378.919" cy="218" r="3"/>
<circle class="fo" cx="236.484" cy="218" r="3"/>
<text class="s m" x="240" y="270" text-anchor="middle">40 particles shown; the code uses 1,000</text>
<text class="s m" x="240" y="290" text-anchor="middle">repeat for every new measurement</text>
</svg>
<figcaption>Weight by how well each particle explains the meow, copy the heavy ones, drop the light ones, then move.</figcaption>
</figure>

Cost is computation. You need many particles — hundreds or thousands — and count scales badly with state dimensionality. In high dimensions, most particles land in low-probability regions, so you need exponentially more to cover space. This is **curse of dimensionality** for particle filters. Reason they are mostly used for low-dimensional problems: robot localization (2D or 3D position), tracking few objects, or estimating handful of parameters.

```python
import numpy as np

def particle_filter_1d(measurements, n_particles=1000,
                       process_noise=0.5, measurement_noise=3.0):
    # Initialize particles uniformly around a rough guess
    particles = np.random.randn(n_particles) * 5 + 20
    weights = np.ones(n_particles) / n_particles
    estimates = []

    for z in measurements:
        # Predict: each particle takes a random step
        particles += np.random.randn(n_particles) * process_noise

        # Update: weight each particle by how well it
        # explains the measurement
        likelihood = np.exp(-0.5 * ((z - particles) / measurement_noise)**2)
        weights = likelihood / likelihood.sum()

        # Estimate: weighted average of particles
        estimates.append(np.average(particles, weights=weights))

        # Resample: duplicate likely particles, drop unlikely ones
        indices = np.random.choice(n_particles, size=n_particles,
                                   replace=True, p=weights)
        particles = particles[indices]
        weights = np.ones(n_particles) / n_particles

    return np.array(estimates)

np.random.seed(42)
true_temps = 20 + np.cumsum(np.random.randn(30) * 0.5)
noisy_measurements = true_temps + np.random.randn(30) * 3.0

pf_estimates = particle_filter_1d(noisy_measurements)
mse = np.mean((pf_estimates - true_temps)**2)
print(f"Particle filter MSE: {mse:.2f}")
```

Particle filter above does same job as Kalman filter above, but without assuming posterior shape. For this linear-Gaussian problem, Kalman filter actually wins — it is exact, while particle filter is approximation. Particle filter advantage appears when Kalman assumptions break.

**The family tree:** HMMs, Kalman filters, and particle filters all do same thing: recursive Bayesian estimation. Prior (predict) → likelihood (observe) → posterior (update) → becomes prior for next step. HMMs use discrete states and exact enumeration. Kalman uses continuous states and Gaussian math. Particles use samples and few assumptions. Same loop. Different representations.

## Probabilistic programming languages

So far, everything required either hand-implementing algorithms (tedious) or using specialized library for each model type (HMM library for HMMs, Kalman library for Kalman filters). But what if you want hybrid model? Or model that doesn’t fit neatly into these categories?

This is where **probabilistic programming languages** (PPLs) change game. PPL lets you write model as code — you describe generative story of how data was produced — and PPL *automatically* figures out inference. You specify forward story: “draw parameters from priors, then generate observations from likelihood.” PPL inverts this: given observed data, it computes posterior over parameters.

Building HMM from scratch = building custom engine for specific car. Using PPL = factory that builds any engine from blueprint. You hand it blueprint (model specification). It handles manufacturing (inference).

Four main PPLs in Python ecosystem each have different personality.

## Writing a model in PyMC

**PyMC** (version 5+) is most accessible entry point. Pure Python, built on PyTensor, uses NUTS sampler by default — sophisticated Hamiltonian Monte Carlo variant that tunes itself automatically. Excellent documentation. Large community. Tight ArviZ integration for diagnostics and visualization.

Back to ice cream shop, now with twist. Instead of fixed HMM, we want to estimate how temperature affects sales, including uncertainty. We observe daily ice cream sales and daily noisy temperature readings. We believe sales depend linearly on temperature, but slope and intercept are unknown. We want full posterior distribution over those parameters — not point estimates, but distributions that capture uncertainty.

```python
import pymc as pm
import numpy as np
import arviz as az

np.random.seed(42)

# Simulate: temperature drives sales, but both are noisy
n_days = 100
true_temp = 15 + np.random.randn(n_days) * 5
true_sales = 10 + 2.5 * true_temp + np.random.randn(n_days) * 8

with pm.Model() as ice_cream_model:
    # Priors: what we believe before seeing data
    intercept = pm.Normal('intercept', mu=0, sigma=20)
    slope = pm.Normal('slope', mu=0, sigma=5)
    noise = pm.HalfNormal('noise', sigma=10)

    # Likelihood: how data is generated
    expected_sales = intercept + slope * true_temp
    sales = pm.Normal('sales', mu=expected_sales, sigma=noise,
                      observed=true_sales)

    # Let PyMC figure out the posterior
    trace = pm.sample(2000, tune=1000, random_seed=42, cores=2)

summary = az.summary(trace, var_names=['intercept', 'slope', 'noise'])
print(summary)
print(f"\nTrue intercept: 10, True slope: 2.5, True noise: 8")
```

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="PyMC model. You write the forward story: priors for intercept, slope and noise, then expected sales equals intercept plus slope times temperature, then sales are Normal around it and are observed. pm.sample runs NUTS backward to give posterior draws of intercept, slope and noise."><title>PyMC model. You write the forward story: priors for intercept, slope and noise, then expected sales equals intercept plus slope times temperature, then sales are Normal around it and are observed. pm.sample runs NUTS backward to give posterior draws of intercept, slope and noise.</title><desc>You write the story forward, from priors to data; pm.sample runs it backward, from data to posterior.</desc>
<defs><marker id="b1303ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1303gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h ac" x="10" y="22">you write (forward)</text>
<rect class="bxa" x="10" y="36" width="140" height="46" rx="5"/>
<text class="s" x="80" y="55.5" text-anchor="middle">intercept</text>
<text class="s mono m" x="80" y="72.5" text-anchor="middle">Normal(0, 20)</text>
<rect class="bxa" x="160" y="36" width="140" height="46" rx="5"/>
<text class="s" x="230" y="55.5" text-anchor="middle">slope</text>
<text class="s mono m" x="230" y="72.5" text-anchor="middle">Normal(0, 5)</text>
<rect class="bxa" x="310" y="36" width="160" height="46" rx="5"/>
<text class="s" x="390" y="55.5" text-anchor="middle">noise</text>
<text class="s mono m" x="390" y="72.5" text-anchor="middle">HalfNormal(10)</text>
<rect class="bx" x="40" y="120" width="260" height="40" rx="5"/>
<text class="s mono" x="170" y="145" text-anchor="middle">expected = intercept + slope × temp</text>
<rect class="bx" x="40" y="196" width="260" height="40" rx="5"/>
<text class="s mono" x="170" y="221" text-anchor="middle">sales ~ Normal(expected, noise)</text>
<rect class="bxo" x="40" y="272" width="260" height="40" rx="5"/>
<text class="s" x="170" y="297" text-anchor="middle">observed: 100 days of sales</text>
<path class="la" d="M80,82 V118" marker-end="url(#b1303ga)"/>
<path class="la" d="M230,82 L200,118" marker-end="url(#b1303ga)"/>
<path class="la" d="M390,82 L290,196" marker-end="url(#b1303ga)"/>
<path class="la" d="M170,160 V194" marker-end="url(#b1303ga)"/>
<path class="la" d="M170,236 V270" marker-end="url(#b1303ga)"/>
<path class="lo dash" d="M302,292 H420 V136"/>
<path class="lo" d="M420,136 V92" marker-end="url(#b1303gb)"/>
<text class="s ok" x="412" y="196" text-anchor="end">pm.sample</text>
<text class="s ok" x="412" y="214" text-anchor="end">(NUTS)</text>
<text class="s ok" x="10" y="340">out: posterior draws of intercept, slope, noise</text>
</svg>
<figcaption>You write the story forward, from priors to data; pm.sample runs it backward, from data to posterior.</figcaption>
</figure>

Three things to notice. We wrote forward story — priors, then likelihood — in about ten lines. We never mentioned MCMC, proposal distributions, or acceptance ratios. Posterior summary gives not single number but full distribution for each parameter, with credible intervals and convergence diagnostics. That is PPL power: you think about model, framework thinks about inference.

## Stan, NumPyro, and Pyro

**Stan** is gold standard for production Bayesian inference. It compiles model to C++ and runs highly optimized NUTS sampler. Diagnostics are best in business. Trade-off: you write models in Stan’s own language, not Python, and compilation takes seconds to minutes. Use Stan when PyMC struggles on complex geometries, or when publishing in statistics journal — Stan is de facto standard there.

**NumPyro** is built on JAX and JIT-compiles model to run NUTS on GPU. For large datasets or models with many parameters, NumPyro can be 10–100x faster than PyMC. Syntax is similar to PyMC but uses JAX’s functional style. Use NumPyro when you need speed or plan to integrate with JAX-based deep learning.

**Pyro** is built on PyTorch and designed for deep probabilistic models. It excels at stochastic variational inference and integrates naturally with PyTorch neural networks. Use Pyro when model includes neural networks with Bayesian components, or when you need full flexibility of PyTorch’s autograd.

Here’s same ice cream model in NumPyro, showing flavor difference:

```python
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import jax.numpy as jnp
import jax.random as random

def ice_cream_model(temperature, observed_sales=None):
    intercept = numpyro.sample('intercept', dist.Normal(0, 20))
    slope = numpyro.sample('slope', dist.Normal(0, 5))
    noise = numpyro.sample('noise', dist.HalfNormal(10))
    expected = intercept + slope * temperature
    numpyro.sample('sales', dist.Normal(expected, noise),
                   obs=observed_sales)

kernel = NUTS(ice_cream_model)
mcmc = MCMC(kernel, num_warmup=1000, num_samples=2000)
mcmc.run(random.PRNGKey(42), temperature=jnp.array(true_temp),
         observed_sales=jnp.array(true_sales))
mcmc.print_summary()
```

Model specification reads almost identically. Main difference is functional style — model is plain Python function, not context manager. Under hood, NumPyro compiles to XLA and can use GPUs. For 100-day toy example, difference doesn’t matter. For millions of data points or hundreds of parameters, it matters a lot.

Advice: start with PyMC. Gentlest learning curve. Covers 80% of use cases. Move to Stan for edge cases. Move to NumPyro for speed. Move to Pyro for deep learning integration.

## Posterior predictive checks

You’ve specified model and sampled posterior. How do you know model is any good? This is where **posterior predictive checks** come in. Powerful idea.

Idea: take posterior samples of parameters and use them to generate *fake data* from model. Then compare fake data to real data. If model captures data-generating process well, fake data should look like real data. If systematic differences appear — fake data is too symmetric, lacks extreme values, or has wrong correlation structure — model is missing something important.

Back to ice cream shop. We fit linear model above. Now draw 500 sets of simulated sales data from posterior. Each set uses different parameter values drawn from posterior. Overlay these simulated distributions on actual observed sales. If observed data sits comfortably inside simulated cloud, model is plausible. If observed data is outlier from simulated cloud, something is wrong.

```python
with ice_cream_model:
    ppc = pm.sample_posterior_predictive(trace, random_seed=42)

# ArviZ makes this visual comparison easy
az.plot_ppc(az.from_pymc(trace=trace,
            posterior_predictive=ppc))
```

Posterior predictive checks are not pass/fail test. They are diagnostic conversation. All models are wrong — question is whether model is wrong in ways that matter for your use case. Model that gets mean right but misses heavy tails may be fine for average sales, but terrible for inventory planning.

## Model comparison — WAIC and LOO-CV

Posterior predictive checks tell you whether one model is reasonable. But if you have two reasonable models and want better one, you need way to compare predictive performance.

Frequentist approach uses something like AIC or BIC. Bayesian equivalents are **WAIC** (Widely Applicable Information Criterion) and **LOO-CV** (Leave-One-Out Cross-Validation). Both estimate how well model will predict *new* data, not training data.

**WAIC** computes expected log pointwise predictive density — measure of how well model predicts each observation — and penalizes complexity using variance of log-likelihood across posterior samples. Higher variance means model is more sensitive to exact parameter values, which signals overfitting.

**LOO-CV** takes more direct approach: for each data point, ask how well model predicts that point when it wasn’t used for fitting. In principle this means refitting model N times (once per left-out observation), which is impossibly slow. In practice, it uses clever importance-sampling trick called **Pareto Smoothed Importance Sampling (PSIS)** that approximates leave-one-out posteriors from single fit. When approximation is good (Pareto k diagnostic below 0.7), you get reliable LOO-CV estimates almost for free.

```python
import arviz as az

# Compare two models: linear vs quadratic temperature effect
# (Assume we've fit both and have their traces)
comparison = az.compare({
    'linear': trace_linear,
    'quadratic': trace_quadratic
}, ic='loo')
print(comparison)
```

LOO-CV is generally preferred over WAIC because it is more robust to model misspecification and has better diagnostics (Pareto k values tell you when approximation breaks down). ArviZ computes both from one set of posterior samples, so little reason not to use LOO by default.

One easy trap: lower WAIC and LOO (or equivalently, higher ELPD) means better predictive performance. Sign convention is confusing because some packages report information criterion (lower is better) and others report expected log predictive density (higher is better). Always check which quantity you’re reading.

## Bayesian neural networks

Standard neural network has fixed weights after training. It makes prediction, and prediction is single number (or single probability). It doesn’t tell you confidence.

**Bayesian neural network** (BNN) puts probability distributions over weights instead of point values. Instead of one set of weights, you get posterior distribution over possible weight configurations, given training data. When making prediction, sample many weight sets, run input through each, and measure prediction spread. High variation means high uncertainty.

Return to ice cream shop one more time. Standard neural network predicting sales from temperature gives single number: “42 cones.” Bayesian neural network gives: “42 ± 12 cones, and at 45°C uncertainty balloons because we’ve never seen data that hot.”

This matters enormously in high-stakes domains. Medical diagnosis model saying “90% probability of benign” is very different from model saying “90% probability of benign, but uncertainty is huge because this looks nothing like training data.” First gives number. Second gives number *and* tells you whether to trust it.

In practice, full BNNs are expensive — maintaining and sampling distributions over millions of weights is computationally brutal. Several approximations exist. **MC Dropout** is cheapest: keep dropout active at prediction time, run input through network multiple times, and treat variation as uncertainty. Not true posterior, but works surprisingly well as practical approximation. **Variational inference** (via Pyro or NumPyro) is more principled: it fits variational distribution to posterior over weights.

**Deep ensembles** — training multiple independent networks and looking at their disagreement — are technically not Bayesian, but give excellent uncertainty estimates in practice.

## Uncertainty quantification

Bayesian neural networks lead to broader topic of **uncertainty quantification**, arguably most important practical contribution of Bayesian methods to machine learning.

There are two fundamentally different kinds of uncertainty. Confuse them, get bad decisions.

**Aleatoric uncertainty** is noise inherent in data. Even with perfect model and infinite training data, you can’t predict exact cone sales tomorrow. Weather has random component. Customer behavior is stochastic. This uncertainty is **irreducible** — no amount of data collection removes it. Well-calibrated model should report it honestly.

**Epistemic uncertainty** is uncertainty from lack of knowledge. If you’ve only observed sales on days between 10°C and 30°C, model has no idea what happens at 40°C. This uncertainty is **reducible** — collect data at 40°C and it goes away. Epistemic uncertainty is what Bayesian methods capture through posterior distribution: posterior spread is widest where data is sparse.

Well-calibrated uncertainty system reports both. It says: “For tomorrow at 20°C, predict 42 ± 8 cones (mostly aleatoric noise), but for next week at 38°C, predict 55 ± 25 cones (mostly epistemic uncertainty because I’ve never seen that temperature).”

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Predicted cone sales against temperature. Data sits between 10 and 30 degrees, where the band is narrow, about plus or minus 8 at 20 degrees. At 38 degrees, with no data, the band widens to plus or minus 25."><title>Predicted cone sales against temperature. Data sits between 10 and 30 degrees, where the band is narrow, about plus or minus 8 at 20 degrees. At 38 degrees, with no data, the band widens to plus or minus 25.</title><desc>Inside the data the band is thin noise (aleatoric); outside it the band balloons because the model is guessing (epistemic).</desc>
<path class="fa" opacity="0.15" d="M50.0,136.4 L54.6,137.8 L59.1,139.2 L63.7,140.6 L68.2,142.0 L72.8,143.4 L77.3,144.8 L81.9,146.2 L86.4,147.6 L91.0,149.0 L95.6,150.4 L100.1,151.8 L104.7,153.2 L109.2,154.6 L113.8,156.0 L118.3,157.4 L122.9,158.8 L127.4,160.2 L132.0,161.6 L136.6,163.0 L141.1,164.4 L145.7,163.7 L150.2,163.0 L154.8,162.3 L159.3,161.6 L163.9,160.8 L168.4,160.1 L173.0,159.4 L177.6,158.7 L182.1,157.9 L186.7,157.2 L191.2,156.5 L195.8,155.8 L200.3,155.1 L204.9,154.3 L209.4,153.6 L214.0,152.9 L218.6,152.2 L223.1,151.4 L227.7,150.7 L232.2,150.0 L236.8,149.3 L241.3,148.6 L245.9,147.8 L250.4,147.1 L255.0,146.4 L259.6,145.7 L264.1,144.9 L268.7,144.2 L273.2,143.5 L277.8,142.8 L282.3,142.1 L286.9,141.3 L291.4,140.6 L296.0,139.9 L300.6,139.2 L305.1,138.4 L309.7,137.7 L314.2,137.0 L318.8,136.3 L323.3,135.6 L327.9,132.7 L332.4,129.9 L337.0,127.0 L341.6,124.2 L346.1,121.3 L350.7,118.5 L355.2,115.6 L359.8,112.8 L364.3,109.9 L368.9,107.1 L373.4,104.2 L378.0,101.4 L382.6,98.5 L387.1,95.7 L391.7,92.8 L396.2,90.0 L400.8,87.2 L405.3,84.3 L409.9,81.5 L414.4,78.6 L419.0,75.8 L423.6,72.9 L428.1,70.1 L432.7,67.2 L437.2,64.4 L441.8,61.5 L446.3,58.7 L450.9,55.8 L455.4,53.0 L460.0,50.1 L460.0,209.6 L455.4,208.2 L450.9,206.8 L446.3,205.4 L441.8,204.0 L437.2,202.6 L432.7,201.2 L428.1,199.8 L423.6,198.4 L419.0,197.0 L414.4,195.6 L409.9,194.2 L405.3,192.8 L400.8,191.4 L396.2,190.0 L391.7,188.6 L387.1,187.2 L382.6,185.8 L378.0,184.4 L373.4,183.0 L368.9,181.6 L364.3,180.2 L359.8,178.8 L355.2,177.4 L350.7,176.0 L346.1,174.6 L341.6,173.2 L337.0,171.8 L332.4,170.4 L327.9,169.0 L323.3,167.6 L318.8,168.3 L314.2,169.0 L309.7,169.7 L305.1,170.4 L300.6,171.2 L296.0,171.9 L291.4,172.6 L286.9,173.3 L282.3,174.1 L277.8,174.8 L273.2,175.5 L268.7,176.2 L264.1,176.9 L259.6,177.7 L255.0,178.4 L250.4,179.1 L245.9,179.8 L241.3,180.6 L236.8,181.3 L232.2,182.0 L227.7,182.7 L223.1,183.4 L218.6,184.2 L214.0,184.9 L209.4,185.6 L204.9,186.3 L200.3,187.1 L195.8,187.8 L191.2,188.5 L186.7,189.2 L182.1,189.9 L177.6,190.7 L173.0,191.4 L168.4,192.1 L163.9,192.8 L159.3,193.6 L154.8,194.3 L150.2,195.0 L145.7,195.7 L141.1,196.4 L136.6,199.3 L132.0,202.1 L127.4,205.0 L122.9,207.8 L118.3,210.7 L113.8,213.5 L109.2,216.4 L104.7,219.2 L100.1,222.1 L95.6,224.9 L91.0,227.8 L86.4,230.6 L81.9,233.5 L77.3,236.3 L72.8,239.2 L68.2,242.0 L63.7,244.8 L59.1,247.7 L54.6,250.5 L50.0,253.4 Z"/>
<path class="la" d="M50.0,194.9 L70.5,191.6 L91.0,188.4 L111.5,185.1 L132.0,181.9 L152.5,178.6 L173.0,175.4 L193.5,172.1 L214.0,168.9 L234.5,165.6 L255.0,162.4 L275.5,159.1 L296.0,155.9 L316.5,152.6 L337.0,149.4 L357.5,146.1 L378.0,142.9 L398.5,139.6 L419.0,136.4 L439.5,133.1 L460.0,129.9"/>
<path class="ln" d="M50,30 V250 H464"/>
<path class="ln" d="M50.0,250 v5"/>
<text class="s m" x="50" y="270" text-anchor="middle">0</text>
<path class="ln" d="M141.1,250 v5"/>
<text class="s m" x="141.111" y="270" text-anchor="middle">10</text>
<path class="ln" d="M232.2,250 v5"/>
<text class="s m" x="232.222" y="270" text-anchor="middle">20</text>
<path class="ln" d="M323.3,250 v5"/>
<text class="s m" x="323.333" y="270" text-anchor="middle">30</text>
<path class="ln" d="M414.4,250 v5"/>
<text class="s m" x="414.444" y="270" text-anchor="middle">40</text>
<text class="s m" x="460" y="290" text-anchor="end">°C</text>
<text class="s m" x="42" y="254" text-anchor="end">0</text>
<text class="s m" x="42" y="174" text-anchor="end">40</text>
<text class="s m" x="42" y="94" text-anchor="end">80</text>
<text class="s m" x="14" y="22">cones</text>
<circle class="fm" cx="223.545" cy="188.507" r="2.5"/>
<circle class="fm" cx="225.963" cy="175.324" r="2.5"/>
<circle class="fm" cx="233.651" cy="171.224" r="2.5"/>
<circle class="fm" cx="234.392" cy="168.991" r="2.5"/>
<circle class="fm" cx="255.89" cy="161.062" r="2.5"/>
<circle class="fm" cx="196.398" cy="175.965" r="2.5"/>
<circle class="fm" cx="157.633" cy="172.196" r="2.5"/>
<circle class="fm" cx="148.743" cy="193.545" r="2.5"/>
<circle class="fm" cx="320.089" cy="137.858" r="2.5"/>
<circle class="fm" cx="253.28" cy="165.861" r="2.5"/>
<circle class="fm" cx="169.81" cy="163.689" r="2.5"/>
<circle class="fm" cx="151.963" cy="177.57" r="2.5"/>
<circle class="fm" cx="175.771" cy="174.824" r="2.5"/>
<circle class="fm" cx="225.65" cy="164.573" r="2.5"/>
<circle class="fm" cx="221.386" cy="161.079" r="2.5"/>
<circle class="fm" cx="257.786" cy="172.064" r="2.5"/>
<circle class="fm" cx="232.181" cy="171.787" r="2.5"/>
<circle class="fm" cx="191.799" cy="181.834" r="2.5"/>
<circle class="fm" cx="322.906" cy="132.479" r="2.5"/>
<circle class="fm" cx="270.09" cy="160.515" r="2.5"/>
<circle class="fm" cx="198.562" cy="170.284" r="2.5"/>
<circle class="fm" cx="153.907" cy="170.223" r="2.5"/>
<circle class="fm" cx="280.746" cy="174.001" r="2.5"/>
<circle class="fm" cx="211.542" cy="157.937" r="2.5"/>
<circle class="fm" cx="315.688" cy="152.578" r="2.5"/>
<circle class="fm" cx="179.326" cy="174.656" r="2.5"/>
<circle class="fm" cx="306.983" cy="181.687" r="2.5"/>
<circle class="fm" cx="213.531" cy="163.708" r="2.5"/>
<path class="ln" d="M141.1,250 V236 M323.3,250 V236 M141.1,243 H323.3"/>
<text class="s m" x="232.222" y="236" text-anchor="middle">data</text>
<path class="lo" d="M232.2,150.0 V182.0"/>
<text class="s ok" x="226.222" y="122" text-anchor="end">42 ± 8</text>
<text class="s ok" x="226.222" y="138" text-anchor="end">aleatoric</text>
<path class="lw" d="M396.2,90.0 V190.0"/>
<text class="s wa" x="388.222" y="62" text-anchor="end">55 ± 25</text>
<text class="s wa" x="388.222" y="78" text-anchor="end">epistemic</text>
<text class="s m" x="240" y="312" text-anchor="middle">band: a sketch of the predicted range</text>
</svg>
<figcaption>Inside the data the band is thin noise (aleatoric); outside it the band balloons because the model is guessing (epistemic).</figcaption>
</figure>

In production systems, epistemic uncertainty is more actionable. High epistemic uncertainty means model is extrapolating — making stuff up. That is when you fall back to simpler model, flag prediction for human review, or collect more data in that region.

Favorite part of this distinction: aside from high-level explanations like above, nobody knows how to *perfectly* disentangle two types in all situations. Active research is still working on better decomposition methods. But even approximate decomposition is far more useful than no uncertainty.

We started with windowless ice cream shop, guessing weather from sales numbers. That led to Hidden Markov Models and forward, backward, and Viterbi algorithms. Then continuous states with Kalman filters and predict-update cycle. When assumptions broke, we scattered particles across state space. Then probabilistic programming languages let us write any model we can imagine and let computer handle inference. End question for production: how uncertain is model, and should we trust it?

## Recall
1. What are the three HMM questions, and which algorithm answers each?
2. How does Viterbi differ from the forward algorithm?
3. What does the Kalman gain K do when it is near 1 and near 0?
4. When should you use a particle filter instead of a Kalman filter, and what is its cost?
5. What is a posterior predictive check?
6. What is the difference between aleatoric and epistemic uncertainty?

<details><summary>Answers</summary>

1. Evaluation (how likely is the observation sequence): forward algorithm. Decoding (most likely state sequence): Viterbi. Learning (find A, B, π): Baum-Welch, which is EM for HMMs. Forward-backward also gives smoothed state probabilities.
2. Viterbi takes the maximum over previous states instead of the sum, remembers the best predecessor, and traces back to get the globally best path.
3. Near 1 it trusts the measurement more (the model is uncertain); near 0 it trusts the prediction more (the measurement is noisy).
4. When the posterior is not Gaussian, for example multimodal. It needs many particles, and the count scales badly with state dimension (curse of dimensionality).
5. Draw parameters from the posterior, generate fake data from the model, and compare it with the real data. Systematic differences show what the model misses.
6. Aleatoric uncertainty is noise in the data and is irreducible. Epistemic uncertainty comes from lack of knowledge, is reducible with more data, and is widest where data is sparse.

</details>

## Related on BackpropBytes
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [143 — Prereq: Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
