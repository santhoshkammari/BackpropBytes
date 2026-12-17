# Bias-Variance & Overfitting

*Critical Concept*

## Idea
Every prediction error splits into bias, variance, and noise. If you know which one hurts your model, you know which fix to use, and why very big models can still generalize.

## Picture
```mermaid
flowchart TD
  E["Expected error"] --> B["Bias squared: model too simple"]
  E --> V["Variance: model too sensitive to data"]
  E --> N["Irreducible noise: error floor"]
  B --> U["Underfitting: both errors high, small gap"]
  V --> O["Overfitting: low train error, big gap"]
  U --> UF["Fix: more capacity, more features, less regularization"]
  O --> OF["Fix: more data, regularization, early stopping, dropout, ensembles"]
  O --> DD["Deep nets: double descent and implicit regularization"]
```

Bias, variance sound easy in meetings — "too simple" vs. "too complex" — until someone asks *why* more data sometimes helps, sometimes not. **Bias-variance decomposition** gives exact answer.

**Bias-variance decomposition** is mathematical identity — not heuristic, not rule of thumb. It splits every prediction error into exactly three pieces. Statistics formalized it decades before machine learning. Still most useful diagnostic for why model fails. Every choice about model complexity, regularization, data collection, architecture moves on this decomposition.

## A Thermometer and Three Bad Models

Imagine predicting tomorrow's high temperature in city. We have ten years of daily records — date, humidity, wind speed, cloud cover, actual high temperature. Job: build model that takes today's conditions, predicts tomorrow's high.

Start with three deliberately bad approaches. Watching models fail in different ways teaches more than watching one succeed.

**Model A: The Constant.** Ignore all input features. Always predict ten-year average, say 22°C. Model stays very consistent. Train on different decade, it predicts near 22°C again. It stays close to own average. But it is wrong every day — freezing mornings and scorching afternoons both get 22°C. Problem is not instability. Problem: model decided answer before looking at inputs.

**Model B: The Memorizer.** Use nearest-neighbor lookup with k=1 — find single most similar historical day, copy its temperature exactly. On training data, perfect. Every prediction matches recorded temperature. But give it new day it has not seen, prediction depends on whichever single historical day is "closest." Change training data slightly — remove one year, add another — predictions swing wildly. Problem is not ignoring inputs. Problem: it trusts individual data points too much.

**Model C: The Sweet Spot.** Gradient-boosted tree with reasonable depth limits and hundred estimators. It captures seasonal patterns, humidity effects, wind chill, without memorizing individual days. Training error is moderate. Test error stays close. Model found signal, mostly ignored noise.

Three models. Two failure types. One success. Goal of section: make difference precise enough that you can diagnose and fix any model you build.

## Two Ways to Be Wrong

Model A's failure has name: **bias**. Error comes from model being structurally unable to represent true pattern. Constant cannot capture seasonal temperature swings. Straight line cannot capture curved relationship. More data will not fix it. Longer training will not fix it. Architecture is bottleneck. Bias is gap between what model *can* learn and what world looks like.

Model B's failure also has name: **variance**. Error comes from model being too sensitive to particular training examples it saw. Retrain on slightly different sample, predictions change dramatically. Model did not learn *pattern* — it memorized *specific data points*, noise and all. Variance is jitter in predictions across different training sets drawn from same distribution.

Third error source stays out of reach: **irreducible noise**. Tomorrow's temperature depends on chaotic atmospheric dynamics no amount of historical data can fully predict. Butterfly in Brazil. Random gust. Thermometer measurement error. Even perfect model with perfect data would still miss by some amount. This sets floor. Chasing accuracy below floor wastes effort.

Powerful part. Frustrating part. Bias and variance pull in opposite directions. Make model more complex to reduce bias, variance usually rises. Simplify model to reduce variance, bias usually rises. Every model sits somewhere on this lever. Every choice — architecture, features, regularization, training duration — pushes lever one way or other. Trick: know which end you are on before pushing.

## The Dartboard

Use dartboard analogy. Bullseye is true temperature for tomorrow. Now imagine training temperature model on hundred different decades of data — thought experiment, same city, same climate, different random weather samples. Each trained model throws one dart — its prediction for tomorrow.

Model A (constant) throws all darts into tight little cluster... two feet left of board. Every dart lands in nearly same place because model barely changes when retrained. But that place is wrong. Cluster is tight (low variance) but off-center (high bias). **Reliably wrong.** Model B (memorizer) scatters darts all over board. Some land near bullseye. Some miss badly. On average, center of scatter may sit near bullseye — but any individual dart could land anywhere. Cluster center may be right (low bias) but spread is enormous (high variance). **Unreliably right.**

Model C's darts cluster tightly around bullseye. Low bias. Low variance. Dream case.

Bias is where *center* of dart cluster falls. Variance is how *wide* cluster is. Problem changes fix. Tightening cluster that is already tight but off-center (adding regularization to underfitting model) does not move center. It can make things worse. We come back to dartboard for ensembles and regularization.

## The Mathematical Decomposition

Everything so far was intuition. Now nail it down. For model f̂ predicting target y at specific input point x, expected squared error — averaged over all possible training sets and all noise — splits exactly into three terms:

```text
E[(y - f̂(x))²]  =  [E[f̂(x)] - f(x)]²  +  E[(f̂(x) - E[f̂(x)])²]  +  σ²
                     ─────────────────       ─────────────────────       ──
                           Bias²                    Variance           Noise
```

This is not approximation. It is algebraic identity — derive it by expanding square and using linearity of expectation. Next step: map each piece to temperature model.

**Bias²** = [E[f̂(x)] − f(x)]². Take average of model's prediction for tomorrow across all possible training sets. Measure squared distance from that average prediction to *true* expected temperature. That gap is bias. It measures how far model *architecture* sits from truth — not from bad luck in training data, but from model structure itself being unable to reach right answer. Constant model predicting 22°C has massive bias for any day that is not 22°C.

**Variance** = E[(f̂(x) − E[f̂(x)])²]. Ask how much specific model's prediction bounces around its own average across different training sets. If retraining on different random decades makes same day's prediction jump from 15°C to 28°C to 19°C, that is high variance. Our k=1 neighbor model has this problem badly — whichever single day is "closest" in training set dictates prediction.

**Irreducible noise (σ²)** is randomness in y itself. Even if we knew true temperature function perfectly, actual measured temperature would still scatter around it because of measurement noise, chaotic weather dynamics, and factors we did not include as features. This term sets error floor. No model can beat it.

Important point: expectations in this formula are over *randomness in training set*, not over different test points. For fixed input x, question is: "if I trained this model architecture thousand times on different random samples, how would predictions for this specific x behave?" That thought experiment makes decomposition precise. It also makes exact computation impractical — we would need those thousand retrainings. Next: practical approximation.

## Watching It Happen in Code

Enough abstraction. Let's *measure* bias and variance. Generate data from known function — sine curve plus random noise — so ground truth is known. Then fit three polynomial models with increasing flexibility, repeating experiment 300 times with different random training sets. This gives retrainings math wants — not thousand, but close enough.

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

np.random.seed(42)

def true_function(x):
    return np.sin(1.5 * np.pi * x)

def make_data(n=30, noise=0.25):
    X = np.sort(np.random.uniform(0, 1, n))
    y = true_function(X) + np.random.normal(0, noise, n)
    return X.reshape(-1, 1), y

X_test = np.linspace(0, 1, 200).reshape(-1, 1)
y_true = true_function(X_test.ravel())

models = {
    "Linear (degree=1)":      lambda: make_pipeline(
        PolynomialFeatures(1), LinearRegression()),
    "Polynomial (degree=5)":  lambda: make_pipeline(
        PolynomialFeatures(5), LinearRegression()),
    "Polynomial (degree=15)": lambda: make_pipeline(
        PolynomialFeatures(15), LinearRegression()), }

n_experiments = 300

for name, make_model in models.items():
    preds = np.zeros((n_experiments, len(X_test)))
    for i in range(n_experiments):
        X_train, y_train = make_data(n=30, noise=0.25)
        model = make_model()
        model.fit(X_train, y_train)
        preds[i] = model.predict(X_test).ravel()

    mean_pred = preds.mean(axis=0)
    bias_sq   = np.mean((mean_pred - y_true) ** 2)
    variance  = np.mean(preds.var(axis=0))
    noise_var = 0.25 ** 2
    total_mse = np.mean((preds - y_true) ** 2)

    print(f"{name:<25} Bias²={bias_sq:.4f}  "
          f"Var={variance:.4f}  σ²={noise_var:.4f}  "
          f"Total={total_mse:.4f}")
```

Result:

```text
Linear (degree=1)         Bias²=0.1838  Var=0.0196  σ²=0.0625  Total=0.2035
Polynomial (degree=5)     Bias²=0.0003  Var=0.0182  σ²=0.0625  Total=0.0185
Polynomial (degree=15)    Bias²=0.0005  Var=0.1253  σ²=0.0625  Total=0.1258
```

Read table slowly. Whole tradeoff sits right there.

Degree 1 is constant-ish model (well, line). Massive bias — 0.18. Line will never capture sine curve, no matter how you tilt it. Variance is tiny — 0.02 — because straight lines through scattered sine data look roughly same. Retrain hundred times, get hundred similar-looking lines. Back to dartboard: tight cluster, far off-center. **Consistently wrong.**

Degree 5 nails it. Bias drops to almost zero — five polynomial terms are enough to trace sine wave. Variance stays modest at 0.018. Total error is lowest by factor of six. This is Model C, sweet spot where model is flexible enough to capture signal but not so flexible that it chases noise.

Degree 15 is cautionary tale. Bias is still near zero — *on average*, 15th-degree polynomial can capture sine shape. But variance explodes to 0.125. Each new training set produces wildly different wiggly curve threading through every noise point. Model is not wrong on average — it is wrong in each specific instance, in different direction each time. Back to dartboard: centered on bullseye, but darts scatter across wall.

Degree 1 fails because it cannot learn. Degree 15 fails because it learns too eagerly. Degree 5 wins because it learns signal and ignores rest. That is tradeoff, measured and exposed.

## Learning Curves — Your Diagnostic X-Ray

In production, you do not retrain 300 times and compute bias-variance directly. You get one model, one training set, one validation set. Diagnostic tool is **learning curve** — plot of training error and validation error as training progresses (or as dataset size grows). *Shape* of these two curves tells you which failure mode you have, and which fix will work.

### The Underfitting Pattern (High Bias)

```text
Error ->
  |
  |\
  | \___________________________  Validation error
  |  \_________________________   Training error
  |
  |        Both high (small gap)
  +-------------------------------> Training Epochs ->
```

Both errors converge at a high value. The model has hit its capacity ceiling. Like our degree-1 polynomial trying to trace a sine wave — more training data won't help a line become a curve.

Both curves plateau high, close together. Small gap means model is not memorizing — it cannot even fit training data well. There is nothing to overfit *to*. This is temperature model that always predicts 22°C: consistent, consistently wrong. Fix: more model capacity, better features, or less regularization — not more data.

### The Overfitting Pattern (High Variance)

```text
Error ->
  |
  |\  \                                /  Validation error
  | \  \                           /
  |  \  \___                   /
  |   \     \___  *  ____/          ^
  |    \        Best stop            |  Gap
  |     \___                         |
  |         \____                    v
  |              \___________________    Training error
  +---------------------------------------> Training Epochs ->
```

Training error plummets to near zero while validation error rises. The growing gap IS the overfitting. The green dot marks where generalization was best — the moment memorization started winning.

Training error keeps dropping because model is memorizing. Validation error drops at first (real learning), then bends upward — that is moment model shifts from capturing signal to recording noise. Gap between two curves is variance screaming. Green dot is where training should stop. Everything after that makes model better at wrong thing.

> **The Three-Line Diagnosis**
>
> - **Both errors high, small gap** → High bias. You need more model.
> - **Train error low, test error high, large gap** → High variance. You need constraints.
> - **Both errors low, small gap** → Ship it.

This three-line heuristic is first thing to check when model disappoints. It takes thirty seconds to plot and saves hours of guessing. Engineers often throw more data at high-bias problem (useless) or add regularization to already-underfitting model (harmful). Diagnosis first.

## The Remedy Toolkit

Once you diagnose failure mode, fixes become specific. Worst move: apply remedies blindly — overfitting fix on underfitting problem makes things worse, and vice versa.

For **overfitting** (high variance, big gap between train and test error), remedies add constraints. More training data makes memorization harder — much harder to memorize 100,000 weather records than 100. Regularization (L1 or L2 penalties on weights) forces model to keep parameters small, effectively reducing complexity. Early stopping halts training before model has time to memorize. Dropout randomly disables neurons during training, forcing network to build redundant pathways instead of brittle memorized shortcuts. Ensembles — bagging in particular — work because of dartboard connection: averaging many high-variance models centered on right answer produces tight cluster near bullseye. Individual darts scatter, average hits true.

For **underfitting** (high bias, both errors high), remedies remove constraints. Use more complex model — give architecture capacity to represent real pattern. Add features — model cannot learn relationships in data it does not have. Reduce regularization — you may have constrained model into stupidity. Train longer — optimizer may not have converged yet.

Notice symmetry. Overfitting remedies are brakes. Underfitting remedies are accelerators. Hitting brakes when you need acceleration makes things worse. Diagnosis comes first.

**Data augmentation** deserves special mention. It creates new training examples by applying realistic transformations — flipping image, adding slight noise to temperature reading, replacing word with synonym. You are not collecting new data; you are telling model "these transformations should not change your answer." It fights overfitting by increasing effective dataset size and building invariances that help model generalize.

## Regularization — Geometry, Not Hand-Waving

Regularization adds penalty to loss function. Instead of asking model to "fit data," we ask it to "fit data while keeping weights small." Key question: how do you define "small"?

### L2 (Ridge) — The Sphere

L2 regularization adds sum of squared weights to loss: Loss + α·Σwᵢ². Think geometrically. In two-weight model, set of all weights with L2 norm ≤ some budget forms **circle** (in higher dimensions, hypersphere). Loss function has its own contour lines — ellipses centered on unregularized optimum. Regularized solution is where loss contours first touch circle.

Because circle is smooth with no corners, touching point can land anywhere on boundary. It almost never lands exactly on axis, which would mean weight is exactly zero. So L2 makes weights *small* — it shrinks them all toward zero — but almost never makes them *exactly* zero. Every feature keeps small voice.

### L1 (Lasso) — The Diamond

L1 regularization adds sum of absolute weights: Loss + α·Σ|wᵢ|. Same geometry exercise, but constraint region is now **diamond** (rotated square in 2D, cross-polytope in higher dimensions). Diamonds have sharp corners, and those corners sit right on axes — where one or more weights are exactly zero.

Because loss contours are smooth ellipses and diamond has pointy corners, first contact point is much more likely at corner. Some weights get pushed to precisely zero. Features get eliminated entirely. L1 performs automatic feature selection. This is not vague tendency — it is literal geometry. Shape of constraint region determines whether you get sparsity or shrinkage.

Diamond-versus-circle picture makes "L1 gives sparse solutions" obvious. It stops being memorized fact. It becomes something you can see.

```python
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

# 50 features, only 10 actually relevant
X, y = make_regression(n_samples=100, n_features=50,
                       n_informative=10, noise=25, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42)
ols = LinearRegression().fit(X_train, y_train)
ridge = Ridge(alpha=10.0).fit(X_train, y_train)
lasso = Lasso(alpha=1.0).fit(X_train, y_train)

for name, m in [("OLS", ols), ("Ridge", ridge), ("Lasso", lasso)]:
    tr = mean_squared_error(y_train, m.predict(X_train))
    va = mean_squared_error(y_val, m.predict(X_val))
    print(f"{name:>6} → Train MSE: {tr:>8.0f}, Val MSE: {va:>8.0f}")

print(f"\nLasso zeroed out {np.sum(lasso.coef_ == 0)} "
      f"of {len(lasso.coef_)} weights")
```

OLS overfits — low train error, high validation error. It assigns nonzero weight to all 50 features, including 40 irrelevant ones, treating noise as signal. Ridge closes gap by shrinking all weights toward zero. Lasso closes gap *and* kills irrelevant features outright — zeroed-out weights are features model decided contain no useful information. Regularization strength α controls penalty strength; too much and you underfit (back to lever).

In practice, **Elastic Net** combines L1 and L2 with mixing parameter, and it is often right default. Pure L1 has quirk with correlated features: if two features carry same signal, it arbitrarily picks one and zeros other. Elastic Net keeps correlated groups together while still performing selection.

### Beyond Penalties

**Early stopping** monitors validation error and halts training when it starts rising. No changes to loss function. No changes to model. You stop optimizer before it has time to memorize. Simplest regularizer there is. Very effective.

**Dropout** randomly sets fraction of neuron activations to zero during each training step. Network cannot rely on any single neuron, so it develops redundant representations — multiple pathways encoding same information. This is equivalent to training ensemble of sub-networks that share weights, which connects back to dartboard: averaging many sub-networks reduces variance.

**Batch normalization** was designed for training speed, but per-mini-batch statistics introduce stochastic noise that acts as mild regularizer. It is common to reduce or remove dropout when batch norm is present.

## The Experiment That Changed Everything

2017: Chiyuan Zhang and collaborators at Google published paper called "Understanding Deep Learning Requires Rethinking Generalization." It contained deceptively simple experiment that unsettled entire field.

They took standard deep neural networks — same architectures that achieve strong performance on image classification — and trained them on datasets where *labels had been randomly shuffled*. Cat pictures labeled as "truck." Airplane pictures labeled as "frog." Pure noise. No signal.

Networks memorized random labels perfectly. Zero training error.

Result is striking. Implication matters more. If these networks have enough capacity to perfectly memorize random label assignments — where there is no pattern to learn — then classical capacity-based explanations for why they generalize break down completely. Model class that can memorize random noise has enormous capacity, and traditional learning theory says models with enormous capacity should overfit catastrophically on real data. But they do not.

Other surprising finding: standard regularization techniques — weight decay, dropout, data augmentation — did not prevent memorization. Networks memorized random labels with or without these defenses. This means regularization is not main thing keeping these models honest. Something else is happening.

That "something else" turned out to be optimization algorithm itself. More on that shortly. First, consequence of this experiment that rewrites classical story.

## Double Descent and the Modern Plot Twist

Everything from first half of this section tells clean story: increase model complexity, bias goes down, variance goes up, test error follows U-shape. Sweet spot sits in middle. This story is correct for most practical ML work — tabular data, classical algorithms, small-to-medium datasets. Right mental model for majority of production systems.

But for deep learning, story twists. In 2019, Mikhail Belkin and collaborators showed that if you keep increasing model complexity *past* point where model can perfectly fit training data — point called **interpolation threshold** — test error does not keep climbing. It spikes dramatically at threshold, then **starts falling again**.

```text
Test Error ->
  |                    Interpolation threshold
  |                            |
  |                           /\
  |\                         /  \
  | \                       /    \
  |  \                    _/      \
  |   \___            ___/         \___
  |       \__________/                 \________  Test error
  |                            |
  |      Classical regime      |  Overparameterized regime
  +-------------------------------------------------> Model Complexity ->
```

The classical U-shape peaks at the interpolation threshold, then a second descent brings test error down again as model size keeps growing. This is why GPT-scale models don't collapse under their own complexity.

Intuition for why this happens. At interpolation threshold, model has *barely* enough parameters to fit training data. It must use extreme, jagged weight configurations to thread through every point — picture tightrope walker staying on rope only by contorting wildly. Test error spikes because those extreme configurations are fragile and do not generalize.

But once model is heavily overparameterized — far more parameters than data points — there are now *many* different weight configurations that perfectly fit training data. Among those solutions, gradient-based optimization tends to find one with smallest weight norms, smoothest function, least complexity. Model has so much room that it can fit training data *and still be simple*. That simplicity drives generalization.

Nakkiran et al. (2019) extended this further, showing that double descent also happens along **epoch axis**. Training longer — past point where model has already memorized training data — can *improve* test performance. Model overfits first, then with more training finds simpler interpolating solution. This directly contradicts classical early-stopping wisdom, at least for overparameterized networks.

> **The Classical Story Still Applies — Most of the Time**
>
> Double descent doesn't invalidate regularization or the bias-variance tradeoff. It explains why certain massive models work despite violating classical intuitions. For tabular data, small datasets, and classical algorithms — the vast majority of production ML — the traditional U-shaped tradeoff is your primary diagnostic. Regularization still smooths the double descent curve and reduces the spike. It's additive to the story, not a replacement for it.

## Why Big Models Work — Implicit Regularization

If Zhang et al. showed that explicit regularization (weight decay, dropout) cannot explain generalization, and double descent showed that overparameterized models can work beautifully, natural question is: what IS keeping these models honest?

Answer: **implicit regularization** — regularization that emerges from optimization process itself, not from anything deliberately added to loss function.

Stochastic gradient descent (SGD) does not explore full space of possible solutions. It follows particular path through parameter space, and that path has bias — tendency to land in "flat" regions of loss landscape where loss does not change much if you jiggle weights slightly. These flat minima correspond to simpler, smoother functions that generalize better. SGD effectively acts as regularizer even when you do not ask it to.

Use dartboard one more time. Overparameterized model has infinitely many ways to perfectly fit training data — infinitely many dart-throwing strategies that all hit training targets. But SGD does not randomly pick one. It gravitates toward strategy with least "effort," smallest weights, smoothest predictions. Among all possible perfect-fit solutions, it finds one that generalizes.

Exact reason SGD does this remains open — for me and for field. Implicit regularization has high-level explanations, but no complete answer for why it works so well in so many settings. It is one of deepest open questions in deep learning theory.

Related phenomenon worth knowing: **grokking** (Power et al., 2022). On certain algorithmic tasks, neural networks first memorize training data entirely, then — after vastly more training — suddenly snap into generalization. Validation accuracy jumps from chance to near-perfect, long after training loss hit zero. It is as if network needed to memorize first, then slowly discovered underlying rule buried in memorized patterns. Weight decay accelerates this transition, suggesting it helps network find generalizing solution faster. This is still active research, but it reinforces theme: relationship between memorization and generalization is far more nuanced than "memorization bad, generalization good."

## Learning Theory Foundations

Behind all this sit formal frameworks that try to bound generalization error mathematically. You do not need them for day-to-day work, but they show up in papers and interviews. Knowing gist helps you understand *why* rules of thumb work.

**PAC Learning** (Probably Approximately Correct) answers: "how many training examples do I need so that my model is probably (with high confidence) approximately (within some error tolerance) correct on new data?" Answer depends on size of model class. Larger hypothesis class (more possible models) demands more evidence to pin down right one. Core intuition: more flexibility requires more data, formalized.

**VC Dimension** (Vapnik-Chervonenkis) measures "capacity" of model class. It is defined as largest number of points model class can **shatter** — meaning it can classify them correctly under every possible labeling. Linear classifier in d dimensions has VC dimension d+1. Classical generalization bound says roughly: test error ≤ training error + √(VC\_dim / n). Higher capacity or less data means looser bound and bigger potential gap between training and test performance. Elegant idea, but VC bounds are often too loose to help in practice for deep networks — they predict catastrophic overfitting that does not actually occur.

**Rademacher Complexity** is more modern, data-dependent alternative. Idea: take actual data, assign random ±1 labels, measure how well model class can fit this pure noise. If it fits random labels well, it has high capacity and tends to overfit. Rademacher complexity gives tighter bounds than VC dimension because it accounts for actual data distribution rather than worst-case scenarios. It is also theoretical link to Zhang et al.'s random-labels experiment — deep networks have high Rademacher complexity yet still generalize well, which is precisely what makes their behavior theoretically puzzling.

## Recall
1. What are the three terms of the bias-variance decomposition?
2. On a learning curve, what pattern shows high bias, and what pattern shows high variance?
3. Why does L1 regularization set some weights to exactly zero, but L2 does not?
4. What is double descent?

<details><summary>Answers</summary>

1. Bias² (how far the average prediction is from the truth), variance (how much predictions jump across training sets), and irreducible noise σ² (randomness in y itself).
2. High bias: both errors high and close together (small gap). High variance: training error low, validation error high, with a large gap.
3. The L1 constraint region is a diamond with sharp corners on the axes, so loss contours usually touch it at a corner where some weights are zero. The L2 region is a smooth circle, so the touching point almost never lands exactly on an axis.
4. If model complexity keeps growing past the interpolation threshold, test error spikes at the threshold and then falls again in the overparameterized regime.

</details>

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [04 Classical Machine Learning · Full syllabus](../syllabus/04-classical-machine-learning.html)
