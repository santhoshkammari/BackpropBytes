# Sequential Models & Probabilistic Programming Languages

*HMMs · Kalman Filters · Particle Filters · PPLs · Bayesian Neural Networks*

## Idea
Sequential models track a hidden state that changes over time, using noisy observations: predict, observe, correct, repeat. Probabilistic programming languages let you write the model as code and let the computer do the inference.

## Picture
```mermaid
flowchart LR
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

Now suppose we observe three days of sales: **High, Medium, Low**. What was weather? HMMs answer that question, and there are three distinct answers.

## The forward algorithm

First question: given model, how likely is this observation sequence? How probable is High, Medium, Low under this weather model? This is **evaluation problem**. **Forward algorithm** solves it.

Intuition: sweep through time left to right, accumulating evidence. At each step, ask: what is probability of each hidden state, given everything observed so far?

Trace it by hand for three-day sequence: High, Medium, Low.

**Day 1: We observe High.** Start with initial distribution (50/50) and multiply by emission probability of High from each state. Sunny gives 0.5 × 0.6 = 0.30. Rainy gives 0.5 × 0.1 = 0.05. After day 1, Sunny looks much more likely. These values — 0.30 for Sunny, 0.05 for Rainy — are **forward probabilities** α₁.

**Day 2: We observe Medium.** For each state today, consider every state yesterday, multiply forward probability by transition probability, sum results, then multiply by today’s emission probability. For Sunny today: (0.30 × 0.7 + 0.05 × 0.4) × 0.3 = 0.069. For Rainy today: (0.30 × 0.3 + 0.05 × 0.6) × 0.3 = 0.036. Sunny still leads, but gap narrows.

**Day 3: We observe Low.** Same procedure. Sunny today: (0.069 × 0.7 + 0.036 × 0.4) × 0.1 = 0.006. Rainy today: (0.069 × 0.3 + 0.036 × 0.6) × 0.6 = 0.025. Now Rainy dominates. Low sales shifted balance.

Total probability of observation sequence is sum of final forward probabilities: 0.006 + 0.025 = 0.031. That is likelihood of High, Medium, Low under weather model.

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
