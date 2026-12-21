# Object-Oriented Programming

## Idea
OOP gives structure to ML code. This section grows a tiny training framework step by step: class, contract, inheritance, composition, patterns and dunder methods, so many people can extend one system without breaking it.

## Picture
```mermaid
flowchart LR
    accTitle: Object-Oriented Programming
    accDescr: Flowchart: Spaghetti script globals everywhere; Class encapsulation; Contract ABC or Protocol; Inheritance when framework says so; Composition trainer has optimizer; Patterns ...
  A["Spaghetti script<br/>globals everywhere"] --> B["Class<br/>encapsulation"]
  B --> C["Contract<br/>ABC or Protocol"]
  C --> D["Inheritance<br/>when framework says so"]
  C --> E["Composition<br/>trainer has optimizer"]
  D --> F["Patterns<br/>Template Method, Observer"]
  E --> G["Patterns<br/>Strategy, Registry/Factory"]
  F --> H["Dunder methods<br/>and dataclasses"]
  G --> H
  H --> I["Avoid anti-patterns"]
```

Added second model variant to training pipeline. Whole thing collapsed. Not math — no structure. Functions mutating shared state. One change broke three things. Learned why OOP exists.

OOP = skeleton beneath every ML framework — scikit-learn, PyTorch, HuggingFace, LangChain, OpenAI SDK. Every `model.fit(X, y)` or `model(input)` uses it. Real reason it matters in production: ten engineers extend same system without breaking each other's work.

Building tiny training framework from scratch. Adding concepts one at a time — encapsulation, contracts, inheritance, composition, patterns, Python internals.

## What is Class in OOP

**Class = namespace + behavior binder.** Group data + functions under one type. Defines structure (attributes) + operations (methods). Objects = instances of this type.

Key: class creates **new type**, not just container.

```python
class User:
    def __init__(self, name):
        self.name = name

    def greet(self):
        return f"Hi {self.name}"
```

`User` → type. `User("A")` → object. `greet` → behavior bound to data.

Core idea: bind state + behavior → enforce rules + reuse + polymorphism.

## Spaghetti Script

Where most ML projects start — single Python script. Building **minitrainer**: loads data, trains model, evaluates. Code most people write first:

```python
import numpy as np

# globals everywhere
train_data = None
targets = None
model_weights = None
learning_rate = 0.01
history = []

def load_data(path):
    global train_data
    train_data = np.load(path)

def train(epochs):
    global model_weights, history
    model_weights = np.random.randn(train_data.shape[1])
    for epoch in range(epochs):
        preds = train_data @ model_weights
        loss = np.mean((preds - targets) ** 2)
        grad = 2 * train_data.T @ (preds - targets) / len(targets)
        model_weights -= learning_rate * grad
        history.append(loss)

def evaluate():
    preds = train_data @ model_weights
    return np.mean((preds - targets) ** 2)
```

Works for single experiment, single person. Pain begins when extending. Two models with different learning rates? Share same globals. Colleague adding different optimizer? Must read every function to understand state. Testing without real data? Everything wired to everything.

## First Class — Encapsulation as Self-Defense

Problem with spaghetti: all state — data, weights, history, learning rate — floats in module-level variables. Any function reads or modifies any of them. Something goes wrong → trace entire file to find which function mutated what.

**Class** = bundle related state + functions that operate on it into one unit. Each experiment gets own sealed envelope. Data, weights, history for experiment A live inside one envelope. Experiment B gets own. Can't accidentally reach into each other's pockets.

```python
class MiniTrainer:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.weights = None
        self.history = []

    def fit(self, X, y, epochs=100):
        self.weights = np.random.randn(X.shape[1])
        for epoch in range(epochs):
            preds = X @ self.weights
            loss = np.mean((preds - y) ** 2)
            grad = 2 * X.T @ (preds - y) / len(y)
            self.weights -= self.learning_rate * grad
            self.history.append(loss)
        return self

    def predict(self, X):
        return X @ self.weights
```

Two experiments run simultaneously without interference:

```python
trainer_a = MiniTrainer(learning_rate=0.01)
trainer_b = MiniTrainer(learning_rate=0.001)
trainer_a.fit(X_train, y_train)
trainer_b.fit(X_train, y_train)
```

Each trainer carries own weights, own history, own learning rate. Sealed envelope idea = **encapsulation**. Data and methods live in same place. Bug in `trainer_a`'s history? Problem is in `MiniTrainer`'s methods, not random function three files away.

<figure class="dg">
<svg viewBox="0 0 500 236" role="img" aria-label="Left: three functions all read and change one shared set of globals. Right: trainer_a and trainer_b each hold their own learning rate, weights and history next to their own methods."><title>Left: three functions all read and change one shared set of globals. Right: trainer_a and trainer_b each hold their own learning rate, weights and history next to their own methods.</title><desc>Globals let every function touch every value; each class instance keeps its own state with its own methods.</desc>
<defs><marker id="b0102aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="20">Script: shared globals</text>
<rect class="bx" x="12" y="44" width="96" height="32" rx="5"/>
<text class="s mono" x="60" y="64.2" text-anchor="middle">load_data</text>
<rect class="bx" x="12" y="98" width="96" height="32" rx="5"/>
<text class="s mono" x="60" y="118.2" text-anchor="middle">train</text>
<rect class="bx" x="12" y="152" width="96" height="32" rx="5"/>
<text class="s mono" x="60" y="172.2" text-anchor="middle">evaluate</text>
<rect class="bxw" x="144" y="36" width="96" height="150" rx="5"/>
<text class="s mono" x="192" y="63.2" text-anchor="middle">train_data</text>
<text class="s mono" x="192" y="89.2" text-anchor="middle">targets</text>
<text class="s mono" x="192" y="115.2" text-anchor="middle">weights</text>
<text class="s mono" x="192" y="141.2" text-anchor="middle">lr</text>
<text class="s mono" x="192" y="167.2" text-anchor="middle">history</text>
<path class="lw" d="M108,60 L142,54" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,114 L142,74" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,114 L142,126" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,114 L142,152" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,114 L142,176" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,168 L142,54" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,168 L142,128" marker-end="url(#b0102aa)"/>
<path class="lw" d="M108,168 L142,100" marker-end="url(#b0102aa)"/>
<text class="s wa" x="12" y="212">any function changes</text>
<text class="s wa" x="12" y="228">any value</text>
<line class="gr" x1="254" y1="8" x2="254" y2="228"/>
<text class="h" x="266" y="20">Class: one envelope each</text>
<rect class="bxa" x="266" y="36" width="222" height="72" rx="5"/>
<text class="s mono" x="377" y="56.2" text-anchor="middle">trainer_a: MiniTrainer</text>
<text class="s mono" x="377" y="76.2" text-anchor="middle">lr=0.01 · weights · history</text>
<text class="s mono" x="377" y="96.2" text-anchor="middle">fit() · predict()</text>
<rect class="bxa" x="266" y="120" width="222" height="72" rx="5"/>
<text class="s mono" x="377" y="140.2" text-anchor="middle">trainer_b: MiniTrainer</text>
<text class="s mono" x="377" y="160.2" text-anchor="middle">lr=0.001 · weights · history</text>
<text class="s mono" x="377" y="180.2" text-anchor="middle">fit() · predict()</text>
<text class="s ok" x="266" y="212">state + methods travel together</text>
<text class="s ok" x="266" y="228">a bug lives in one class</text>
</svg>
<figcaption>Globals let every function touch every value; each class instance keeps its own state with its own methods.</figcaption>
</figure>

Entire argument for classes, stripped to bone. Not inheritance, not polymorphism. Argument: *state and behavior travel together → bugs have fewer places to hide.*

**Mutable class attribute trap.** `class Model: layers = []` means every instance shares *same list*. Append in one instance → shows up in all. Always initialize mutable state in `__init__` as `self.layers = []`. Same trap with mutable default arguments — `def __init__(self, items=[])` reuses same list object across calls. Fix: `items=None`, then `self.items = items or []`.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Left: layers defined on the class is one list, so m1 and m2 both point to it and an append through m1 shows in m2. Right: self.layers made in __init__ gives each instance its own list."><title>Left: layers defined on the class is one list, so m1 and m2 both point to it and an append through m1 shows in m2. Right: self.layers made in __init__ gives each instance its own list.</title><desc>A list on the class is one shared object; a list made in __init__ is new for each instance.</desc>
<defs><marker id="b0102ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="20">class Model: layers = []</text>
<rect class="bx" x="16" y="46" width="92" height="32" rx="5"/>
<text class="s mono" x="62" y="66.2" text-anchor="middle">m1.layers</text>
<rect class="bx" x="16" y="112" width="92" height="32" rx="5"/>
<text class="s mono" x="62" y="132.2" text-anchor="middle">m2.layers</text>
<rect class="bxw" x="140" y="76" width="84" height="40" rx="5"/>
<text class="mono" x="182" y="100.9" text-anchor="middle">['x']</text>
<path class="ln" d="M108,62 L138,86" marker-end="url(#b0102ba)"/>
<path class="ln" d="M108,128 L138,106" marker-end="url(#b0102ba)"/>
<text class="s wa" x="182" y="134" text-anchor="middle">one list</text>
<text class="s mono" x="16" y="172">m1.layers.append('x')</text>
<text class="s wa" x="16" y="192">→ m2 sees x too</text>
<line class="gr" x1="240" y1="8" x2="240" y2="200"/>
<text class="h" x="252" y="20">self.layers in __init__</text>
<rect class="bx" x="256" y="46" width="92" height="32" rx="5"/>
<text class="s mono" x="302" y="66.2" text-anchor="middle">m1.layers</text>
<rect class="bx" x="256" y="112" width="92" height="32" rx="5"/>
<text class="s mono" x="302" y="132.2" text-anchor="middle">m2.layers</text>
<rect class="bxo" x="384" y="44" width="84" height="36" rx="5"/>
<text class="mono" x="426" y="66.9" text-anchor="middle">['x']</text>
<rect class="bxo" x="384" y="110" width="84" height="36" rx="5"/>
<text class="mono" x="426" y="132.9" text-anchor="middle">[]</text>
<path class="ln" d="M348,62 H382" marker-end="url(#b0102ba)"/>
<path class="ln" d="M348,128 H382" marker-end="url(#b0102ba)"/>
<text class="s mono" x="256" y="172">m1.layers.append('x')</text>
<text class="s ok" x="256" y="192">→ m2 stays empty</text>
</svg>
<figcaption>A list on the class is one shared object; a list made in __init__ is new for each instance.</figcaption>
</figure>

`MiniTrainer` works, but optimization logic hardcoded. Want Adam instead of vanilla gradient descent? Rewrite `fit` method. Someone wants RMSprop? Copy entire class, change few lines. Not scalable.

## Contract — Why Interfaces Matter

Scenario at every ML team: you build trainer. Colleague builds different trainer. Third person writes evaluation script. Evaluation script calls `.predict()` on whatever model it receives. But colleague called their method `.run_inference()`. Evaluation breaks.

Pain isn't naming inconsistency — no agreement about what "model" should look like. No contract. Python gives two ways to express contracts.

**Abstract Base Class** (ABC): "Want to be valid model? Must implement these methods. Forget one → Python refuses to create instance." Fails loudly at construction time — not silently two hours into training run.

```python
from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y):
        ...

    @abstractmethod
    def predict(self, X):
        ...

class BrokenModel(BaseModel):
    def fit(self, X, y):
        pass
    # forgot predict!

# BrokenModel()
# → TypeError: Can't instantiate abstract class BrokenModel
#   with abstract method predict
# Fails NOW, not when predict() is called hours later.
```

**Protocol** (Python 3.8, PEP 544): same idea — "valid model must have `fit` and `predict`" — but no inheritance required. Works through **structural subtyping**. Class has right methods with right signatures → satisfies protocol. Type checker (`mypy`, `pyright`) verifies at analysis time, not runtime.

```python
from typing import Protocol
import numpy as np

class Predictor(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Predictor": ...
    def predict(self, X: np.ndarray) -> np.ndarray: ...

class LinearModel:
    def fit(self, X, y):
        self.w = np.linalg.lstsq(X, y, rcond=None)[0]
        return self
    def predict(self, X):
        return X @ self.w

def evaluate(model: Predictor, X_test, y_test):
    preds = model.predict(X_test)
    return np.mean((preds - y_test) ** 2)

# LinearModel satisfies Predictor without inheriting from it.
# mypy will catch it if LinearModel is missing predict().
```

**ABC vs Protocol:** ABC → runtime `isinstance()` checks or base class with default implementations. Protocol → max flexibility, especially third-party classes you can't modify. Newer codebases → Protocol is default.

<figure class="dg">
<svg viewBox="0 0 500 222" role="img" aria-label="Time runs left to right: write code, mypy check, create the instance, call predict hours later. A Protocol is caught at the mypy check, an ABC when the instance is made, and no contract only when predict is called."><title>Time runs left to right: write code, mypy check, create the instance, call predict hours later. A Protocol is caught at the mypy check, an ABC when the instance is made, and no contract only when predict is called.</title><desc>A Protocol fails at type-check time, an ABC when you build the object, no contract only hours later.</desc>
<defs><marker id="b0102ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0102cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="22">When is a missing predict() caught?</text>
<text class="s mono" x="120" y="50" text-anchor="middle">write</text>
<text class="s m" x="120" y="66" text-anchor="middle">code</text>
<line class="gr dash" x1="120" y1="74" x2="120" y2="194"/>
<text class="s mono" x="220" y="50" text-anchor="middle">mypy</text>
<text class="s m" x="220" y="66" text-anchor="middle">check</text>
<line class="gr dash" x1="220" y1="74" x2="220" y2="194"/>
<text class="s mono" x="320" y="50" text-anchor="middle">BrokenModel()</text>
<text class="s m" x="320" y="66" text-anchor="middle">instance</text>
<line class="gr dash" x1="320" y1="74" x2="320" y2="194"/>
<text class="s mono" x="430" y="50" text-anchor="middle">predict()</text>
<text class="s m" x="430" y="66" text-anchor="middle">hours later</text>
<line class="gr dash" x1="430" y1="74" x2="430" y2="194"/>
<text class="mono" x="12" y="105">Protocol</text>
<path class="la" d="M100,100 H175.0" marker-end="url(#b0102ca)"/>
<rect class="bxo" x="177" y="86" width="86" height="28" rx="5"/>
<text class="s ok" x="220" y="104.2" text-anchor="middle">mypy error</text>
<text class="mono" x="12" y="145">ABC</text>
<path class="la" d="M100,140 H278.6" marker-end="url(#b0102ca)"/>
<rect class="bxo" x="280.6" y="126" width="78.8" height="28" rx="5"/>
<text class="s ok" x="320" y="144.2" text-anchor="middle">TypeError</text>
<text class="mono" x="12" y="185">none</text>
<path class="lw" d="M100,180 H370.6" marker-end="url(#b0102cb)"/>
<rect class="bxw" x="372.6" y="166" width="114.8" height="28" rx="5"/>
<text class="s wa" x="430" y="184.2" text-anchor="middle">AttributeError</text>
<text class="s m" x="12" y="214">Earlier failure = cheaper failure.</text>
</svg>
<figcaption>A Protocol fails at type-check time, an ABC when you build the object, no contract only hours later.</figcaption>
</figure>

## Inheritance: When Framework Says So

Want minitrainer to work with sklearn's `Pipeline`, `GridSearchCV`, `cross_val_score`? Follow sklearn's contract. Inherit from `BaseEstimator` + mixin.

Inheritance = framework architect built kitchen (gas, plumbing, ventilation). You bring recipe. Subclass `nn.Module` or `BaseEstimator` → you bring recipe. Framework already built kitchen — parameter registration, device movement, gradient tracking, hyperparameter introspection, grid search integration. Get all that by inheriting + filling blanks.

```python
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted
import numpy as np

class MiniRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs

    def fit(self, X, y):
        self.coef_ = np.random.randn(X.shape[1])
        for _ in range(self.epochs):
            preds = X @ self.coef_
            grad = 2 * X.T @ (preds - y) / len(y)
            self.coef_ -= self.learning_rate * grad
        return self

    def predict(self, X):
        check_is_fitted(self)
        return X @ self.coef_
```

Three conventions make this work. First, `__init__` stores hyperparameters only — `BaseEstimator` introspects `__init__` signature to power `get_params()` / `set_params()`, how `GridSearchCV` clones estimator with different hyperparameters. Second, `fit()` returns `self` — enables method chaining in pipelines. Third, fitted attributes end with underscore (`coef_`) — `check_is_fitted()` detects these to verify `fit()` was called before `predict()`.

`RegressorMixin` gives `score()` for free — calls `predict()`, computes R². That's a **mixin**: small class adding single slice of behavior without defining `__init__`. Sklearn uses mixins everywhere — `ClassifierMixin`, `TransformerMixin`, `ClusterMixin`. Each assumes host class has certain methods, gives something back. Fair trade. Right use of inheritance.

Same applies to PyTorch. Subclass `nn.Module` → implement `forward()`. Framework's `__call__` wraps your `forward()` with pre-hooks, post-hooks, autograd setup. Write `model(x)`, never `model.forward(x)` directly — `forward()` bypasses hooks, silently breaks gradient tracking.

```python
import torch
import torch.nn as nn

class TinyNet(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)

model = TinyNet(784, 256, 10)
# model(x) → runs hooks, autograd, THEN forward()
# model.parameters() → auto-discovered from self.net
# model.to('cuda') → recursively moves all parameters
```

Behind scenes, `nn.Module` uses custom `__setattr__` to intercept every attribute assignment in `__init__`. Write `self.net = nn.Sequential(...)` → detects Module, registers as child. That's how `model.parameters()` recurses into nested modules, finds every learnable weight without manual listing.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="TinyNet holds net, a Sequential with three children: Linear 784 to 256 with weight 256 by 784 and bias 256, ReLU with no parameters, and Linear 256 to 10 with weight 10 by 256 and bias 10. In total 203,530 numbers."><title>TinyNet holds net, a Sequential with three children: Linear 784 to 256 with weight 256 by 784 and bias 256, ReLU with no parameters, and Linear 256 to 10 with weight 10 by 256 and bias 10. In total 203,530 numbers.</title><desc>__setattr__ registers each child module, so parameters() walks the tree and finds all four tensors.</desc>
<defs><marker id="b0102da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="12" width="150" height="34" rx="5"/>
<text class="mono" x="91" y="33.9" text-anchor="middle">TinyNet</text>
<path class="la" d="M50,46 V68" marker-end="url(#b0102da)"/>
<text class="s ac" x="62" y="62">self.net = …  → registered as child</text>
<rect class="bxa" x="16" y="70" width="150" height="34" rx="5"/>
<text class="s mono" x="91" y="91.2" text-anchor="middle">net: Sequential</text>
<path class="la" d="M40,104 V270"/>
<rect class="bx" x="64" y="120" width="160" height="44" rx="5"/>
<text class="s mono" x="144" y="138.2" text-anchor="middle">net[0] Linear</text>
<text class="s mono" x="144" y="154.2" text-anchor="middle">784 → 256</text>
<path class="la" d="M40,142.0 H62" marker-end="url(#b0102da)"/>
<text class="s mono" x="240" y="137">weight (256, 784)</text>
<text class="s mono" x="240" y="155">bias (256,)</text>
<text class="s ok" x="468" y="147" text-anchor="end">200,960</text>
<rect class="bx" x="64" y="178" width="160" height="32" rx="5"/>
<text class="s mono" x="144" y="198.2" text-anchor="middle">net[1] ReLU</text>
<path class="la" d="M40,194.0 H62" marker-end="url(#b0102da)"/>
<text class="s m" x="240" y="198">no params</text>
<text class="s ok" x="468" y="199" text-anchor="end">0</text>
<rect class="bx" x="64" y="226" width="160" height="44" rx="5"/>
<text class="s mono" x="144" y="244.2" text-anchor="middle">net[2] Linear</text>
<text class="s mono" x="144" y="260.2" text-anchor="middle">256 → 10</text>
<path class="la" d="M40,248.0 H62" marker-end="url(#b0102da)"/>
<text class="s mono" x="240" y="243">weight (10, 256)</text>
<text class="s mono" x="240" y="261">bias (10,)</text>
<text class="s ok" x="468" y="253" text-anchor="end">2,570</text>
<text class="s m" x="468" y="112" text-anchor="end">numbers</text>
<line class="gr" x1="16" y1="284" x2="468" y2="284"/>
<text class="s" x="16" y="306">model.parameters(): 4 tensors</text>
<text class="ok" x="468" y="306" text-anchor="end">203,530</text>
</svg>
<figcaption>__setattr__ registers each child module, so parameters() walks the tree and finds all four tensors.</figcaption>
</figure>

### Diamond Problem and MRO

Class inherits from multiple parents → which path does `super().__init__()` take? Python resolves with **Method Resolution Order (MRO)**, computed via C3 linearization.

Key insight: `super()` ≠ "call my parent." It means "call next class in MRO chain."

```python
class A:
    def __init__(self):
        print("A")

class B(A):
    def __init__(self):
        print("B")
        super().__init__()    # calls C, NOT A

class C(A):
    def __init__(self):
        print("C")
        super().__init__()    # calls A

class D(B, C):
    def __init__(self):
        print("D")
        super().__init__()    # calls B

D()   # prints: D → B → C → A
print(D.__mro__)
# (D, B, C, A, object)
```

Every class appears once in MRO, always before its parents. `class SGDClassifier(BaseSGD, ClassifierMixin)` in sklearn — this machinery makes it work without ambiguity.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: the diamond, D inherits from B and C, both inherit from A. Right: the MRO is D, B, C, A, object; each super call goes to the next class in this list, so B calls C, not A."><title>Left: the diamond, D inherits from B and C, both inherit from A. Right: the MRO is D, B, C, A, object; each super call goes to the next class in this list, so B calls C, not A.</title><desc>super() follows the MRO line on the right, so B hands over to C, not to its parent A.</desc>
<defs><marker id="b0102ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0102eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0102ec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="22">Inheritance</text>
<rect class="bx" x="90" y="40" width="60" height="30" rx="5"/>
<text class="mono" x="120" y="59.9" text-anchor="middle">A</text>
<rect class="bx" x="20" y="110" width="60" height="30" rx="5"/>
<text class="mono" x="50" y="129.9" text-anchor="middle">B</text>
<rect class="bx" x="160" y="110" width="60" height="30" rx="5"/>
<text class="mono" x="190" y="129.9" text-anchor="middle">C</text>
<rect class="bxa" x="90" y="180" width="60" height="30" rx="5"/>
<text class="mono" x="120" y="199.9" text-anchor="middle">D</text>
<path class="ln" d="M106,180 L64,142" marker-end="url(#b0102ea)"/>
<path class="ln" d="M134,180 L176,142" marker-end="url(#b0102ea)"/>
<path class="ln" d="M50,110 L106,72" marker-end="url(#b0102ea)"/>
<path class="ln" d="M190,110 L134,72" marker-end="url(#b0102ea)"/>
<text class="s mono" x="12" y="236">D() prints: D B C A</text>
<text class="s m" x="12" y="254">arrow = inherits from</text>
<line class="gr" x1="250" y1="8" x2="250" y2="272"/>
<text class="h" x="264" y="22">D.__mro__</text>
<rect class="bxa" x="270" y="38" width="80" height="28" rx="5"/>
<text class="mono" x="310" y="56.9" text-anchor="middle">D</text>
<path class="la" d="M310,66 V86" marker-end="url(#b0102eb)"/>
<text class="s m" x="362" y="81">super()</text>
<rect class="bxa" x="270" y="88" width="80" height="28" rx="5"/>
<text class="mono" x="310" y="106.9" text-anchor="middle">B</text>
<path class="lw" d="M310,116 V136" marker-end="url(#b0102ec)"/>
<text class="s wa" x="362" y="124">next in MRO,</text>
<text class="s wa" x="362" y="140">not parent A</text>
<rect class="bxa" x="270" y="138" width="80" height="28" rx="5"/>
<text class="mono" x="310" y="156.9" text-anchor="middle">C</text>
<path class="la" d="M310,166 V186" marker-end="url(#b0102eb)"/>
<text class="s m" x="362" y="181">super()</text>
<rect class="bxa" x="270" y="188" width="80" height="28" rx="5"/>
<text class="mono" x="310" y="206.9" text-anchor="middle">A</text>
<path class="ln" d="M310,216 V236" marker-end="url(#b0102ea)"/>
<rect class="bx" x="270" y="238" width="80" height="28" rx="5"/>
<text class="mono" x="310" y="256.9" text-anchor="middle">object</text>
</svg>
<figcaption>super() follows the MRO line on the right, so B hands over to C, not to its parent A.</figcaption>
</figure>

### Cooperative super() Correctly

MRO works only if every class cooperates — accepting and forwarding args it doesn't recognize. Pattern: accept `**kwargs`, use what you need, forward rest.

```python
class Loggable:
    def __init__(self, verbose=False, **kwargs):
        super().__init__(**kwargs)   # forward remaining kwargs
        self.verbose = verbose

class Serializable:
    def __init__(self, save_path=None, **kwargs):
        super().__init__(**kwargs)
        self.save_path = save_path

class MyModel(Loggable, Serializable):
    def __init__(self, hidden_size, **kwargs):
        super().__init__(**kwargs)   # passes verbose, save_path through chain
        self.hidden_size = hidden_size

# All kwargs find their target class in the MRO
model = MyModel(hidden_size=256, verbose=True, save_path="/tmp/model.pt")
```

Without `**kwargs` forwarding, adding mixin to existing class breaks `__init__` chains. Most common cooperative multi-inheritance bug — class swallows keyword arguments instead of forwarding.

## Composition: Building Your Own Thing

Inheritance = right tool when framework gives kitchen. Building *own* system — training pipeline, experiment manager, evaluation suite — composition wins almost every time.

Optimization logic baked into `fit()`. Want different optimizers? Inheritance approach: create `MiniTrainerSGD`, `MiniTrainerAdam`, `MiniTrainerRMSprop`. Three classes identical except few lines. Add new data loading strategy → `MiniTrainerSGDWithCSV`? Hierarchy explodes.

Composition = opposite. Instead of "trainer *is* kind of SGD trainer" → "trainer *has* optimizer." Optimizer is separate object, passed in from outside.

```python
class SGDOptimizer:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, weights, grad):
        return weights - self.lr * grad

class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = None
        self.v = None
        self.t = 0

    def step(self, weights, grad):
        if self.m is None:
            self.m = np.zeros_like(weights)
            self.v = np.zeros_like(weights)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return weights - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

class Trainer:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.history = []

    def fit(self, X, y, epochs=100):
        weights = np.random.randn(X.shape[1])
        for _ in range(epochs):
            preds = X @ weights
            loss = np.mean((preds - y) ** 2)
            grad = 2 * X.T @ (preds - y) / len(y)
            weights = self.optimizer.step(weights, grad)
            self.history.append(loss)
        self.weights = weights
        return self
```

Swapping optimizers = one-line change:

```python
trainer_sgd = Trainer(SGDOptimizer(lr=0.01))
trainer_adam = Trainer(AdamOptimizer(lr=0.001))
```

No new subclass. No copy-paste. Trainer doesn't know or care which optimizer — calls `self.optimizer.step()`, trusts result. "has-a" relationship: trainer *has* optimizer. *Isn't* optimizer.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Top: with inheritance, each optimizer and each data idea needs a new subclass of MiniTrainer. Bottom: with composition, one Trainer holds an optimizer object, and SGDOptimizer or AdamOptimizer plug in through the same step method."><title>Top: with inheritance, each optimizer and each data idea needs a new subclass of MiniTrainer. Bottom: with composition, one Trainer holds an optimizer object, and SGDOptimizer or AdamOptimizer plug in through the same step method.</title><desc>Inheritance needs a class per combination; composition swaps one object behind one step() call.</desc>
<defs><marker id="b0102fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0102fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="12" y="22">Inherit: one class per combo</text>
<rect class="bx" x="170" y="34" width="140" height="30" rx="5"/>
<text class="s mono" x="240" y="53.2" text-anchor="middle">MiniTrainer</text>
<rect class="bxw" x="16" y="92" width="140" height="30" rx="5"/>
<text class="s mono" x="86" y="111.2" text-anchor="middle">MiniTrainerSGD</text>
<path class="ln" d="M86,92 L193.8,66" marker-end="url(#b0102fa)"/>
<rect class="bxw" x="170" y="92" width="140" height="30" rx="5"/>
<text class="s mono" x="240" y="111.2" text-anchor="middle">MiniTrainerAdam</text>
<path class="ln" d="M240,92 L240.0,66" marker-end="url(#b0102fa)"/>
<rect class="bxw" x="324" y="92" width="140" height="30" rx="5"/>
<text class="s mono" x="394" y="111.2" text-anchor="middle">MiniTrainerRMSprop</text>
<path class="ln" d="M394,92 L286.2,66" marker-end="url(#b0102fa)"/>
<rect class="bxw" x="16" y="146" width="170" height="30" rx="5"/>
<text class="s mono" x="101" y="165.2" text-anchor="middle">MiniTrainerSGDWithCSV</text>
<path class="ln" d="M86,146 V124" marker-end="url(#b0102fa)"/>
<text class="s wa" x="200" y="166">… grows with every idea</text>
<line class="gr" x1="12" y1="194" x2="468" y2="194"/>
<text class="h" x="12" y="218">Compose: Trainer has an optimizer</text>
<rect class="bxa" x="16" y="236" width="150" height="70" rx="5"/>
<text class="s mono" x="91" y="255.2" text-anchor="middle">Trainer</text>
<text class="s mono" x="91" y="275.2" text-anchor="middle">optimizer</text>
<text class="s mono" x="91" y="295.2" text-anchor="middle">history</text>
<rect class="bxo" x="262" y="232" width="206" height="44" rx="5"/>
<text class="s mono" x="365" y="249.2" text-anchor="middle">SGDOptimizer(lr=0.01)</text>
<text class="s mono" x="365" y="267.2" text-anchor="middle">step(weights, grad)</text>
<rect class="bx" x="262" y="288" width="206" height="44" rx="5"/>
<text class="s mono" x="365" y="305.2" text-anchor="middle">AdamOptimizer(lr=0.001)</text>
<text class="s mono" x="365" y="323.2" text-anchor="middle">step(weights, grad)</text>
<path class="la" d="M166,266 L260,254" marker-end="url(#b0102fb)"/>
<path class="ln dash" d="M166,278 L260,308" marker-end="url(#b0102fa)"/>
<text class="s ok" x="16" y="352">Swap = one line. Trainer only calls step().</text>
</svg>
<figcaption>Inheritance needs a class per combination; composition swaps one object behind one step() call.</figcaption>
</figure>

Sklearn's `Pipeline` = masterclass. `Pipeline([('scaler', StandardScaler()), ('clf', SVC())])` composes scaler + classifier into one unit. Doesn't inherit from either. *Has* them. Swap `SVC()` for `RandomForestClassifier()` without changing pipeline class.

Rule: inherit when framework gives base class with real functionality. Compose when building own system needing flexibility. Production ratio: ~20% inheritance, ~80% composition.

## Patterns You'll See in Production

Design patterns sound like enterprise Java, but you already use them — every `nn.Module` subclass = Template Method, every optimizer you pass in = Strategy. Naming what you know.

### Template Method

Pattern behind every framework that says "implement this one method, we handle rest." PyTorch `nn.Module`: framework defines `__call__` → runs pre-forward hooks, calls your `forward()`, runs post-forward hooks, manages autograd. You only write `forward()`. Template (skeleton of algorithm) = fixed. You fill variable part.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="model(x) enters nn.Module __call__, which runs pre-forward hooks, then your forward, then forward hooks, and returns the output. Calling model.forward(x) goes straight to forward and skips the hooks."><title>model(x) enters nn.Module __call__, which runs pre-forward hooks, then your forward, then forward hooks, and returns the output. Calling model.forward(x) goes straight to forward and skips the hooks.</title><desc>The framework fixes the order of steps; you only fill in forward(). Calling forward() directly skips the hooks.</desc>
<defs><marker id="b0102ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0102gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0102gc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="10" width="320" height="210" rx="5"/>
<text class="s m" x="162" y="30">nn.Module.__call__: fixed steps</text>
<rect class="bx" x="180" y="44" width="260" height="34" rx="5"/>
<text class="s" x="310" y="65.2" text-anchor="middle">pre-forward hooks</text>
<rect class="bxa" x="180" y="100" width="260" height="34" rx="5"/>
<text class="s" x="310" y="121.2" text-anchor="middle">forward(x): your code</text>
<rect class="bx" x="180" y="156" width="260" height="34" rx="5"/>
<text class="s" x="310" y="177.2" text-anchor="middle">forward hooks (observers)</text>
<path class="la" d="M310,78 V98" marker-end="url(#b0102ga)"/>
<path class="la" d="M310,134 V154" marker-end="url(#b0102ga)"/>
<rect class="bxa" x="16" y="44" width="110" height="34" rx="5"/>
<text class="mono" x="71" y="65.9" text-anchor="middle">model(x)</text>
<path class="la" d="M126,61 H178" marker-end="url(#b0102ga)"/>
<rect class="bxw" x="12" y="100" width="124" height="34" rx="5"/>
<text class="s mono" x="74" y="121.2" text-anchor="middle">model.forward(x)</text>
<path class="lw dash" d="M136,117 H178" marker-end="url(#b0102gb)"/>
<text class="s wa" x="16" y="150">skips hooks</text>
<rect class="bxo" x="16" y="168" width="110" height="34" rx="5"/>
<text class="mono" x="71" y="189.9" text-anchor="middle">output</text>
<path class="lo" d="M180,185 H128" marker-end="url(#b0102gc)"/>
<text class="s" x="12" y="246">Template Method: framework fixes order, you fill forward()</text>
</svg>
<figcaption>The framework fixes the order of steps; you only fill in forward(). Calling forward() directly skips the hooks.</figcaption>
</figure>

Sklearn same. `TransformerMixin.fit_transform()` calls your `fit()` then `transform()`. You implement pieces; framework orchestrates.

Value: framework author guarantees hooks always run, gradients always tracked, fitted state always verified — regardless of what you put in `forward()` or `fit()`. Can't accidentally skip safety rails.

### Strategy

Already built this in composition section. `Trainer` accepts optimizer object, calls `self.optimizer.step()` → optimizer = *strategy*. Different strategies (SGD, Adam, RMSprop) interchangeable because same interface. Trainer doesn't know which one running.

PyTorch uses everywhere. Loss functions, activation functions, LR schedulers — all strategies. Pass them in, training loop calls them, specific behavior determined by injected object.

### Observer (Hooks)

System broadcasts events to interested listeners without knowing who they are. PyTorch = hooks — functions registered on module, fire automatically during forward/backward passes.

```python
def log_activations(module, input, output):
    print(f"{module.__class__.__name__}: "
          f"output shape {output.shape}, "
          f"mean {output.mean():.4f}")

model = TinyNet(784, 256, 10)
hook = model.net[0].register_forward_hook(log_activations)
# now every forward pass through the first Linear layer
# triggers our logging function
# hook.remove() when done
```

Gradient clipping, activation logging, feature extraction from intermediate layers — all hooks. Model doesn't know it's being observed. Add monitoring/debugging/profiling to any model without modifying code.

### Registry / Factory

Pattern HuggingFace built empire on. `AutoModel.from_pretrained("bert-base-uncased")` → loads config, reads `model_type` field ("bert"), looks up in dictionary mapping strings to classes: `{"bert": BertModel, "gpt2": GPT2Model, "t5": T5Model, ...}`. Instantiates correct class, loads weights.

Dictionary = **registry**. `from_pretrained()` classmethod = **factory**. Together → load any of hundreds of architectures through single uniform interface. Same pattern powers `AutoTokenizer`, `AutoConfig`. See "Auto" in HuggingFace → think "registry mapping config strings to concrete classes."

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="AutoModel.from_pretrained with bert-base-uncased loads the config, reads model_type bert, looks it up in a registry dict that maps names to classes, gets BertModel, builds it and loads the weights."><title>AutoModel.from_pretrained with bert-base-uncased loads the config, reads model_type bert, looks it up in a registry dict that maps names to classes, gets BertModel, builds it and loads the weights.</title><desc>The factory reads one string from the config and looks up the class in a dict registry.</desc>
<defs><marker id="b0102ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="16" y="12" width="360" height="34" rx="5"/>
<text class="s mono" x="196" y="33.2" text-anchor="middle">AutoModel.from_pretrained("bert-base-uncased")</text>
<text class="s ac" x="388" y="34">factory</text>
<path class="la" d="M60,46 V68" marker-end="url(#b0102ha)"/>
<rect class="bx" x="16" y="70" width="250" height="32" rx="5"/>
<text class="s mono" x="141" y="90.2" text-anchor="middle">config: model_type = "bert"</text>
<path class="la" d="M60,102 V126" marker-end="url(#b0102ha)"/>
<rect class="bx" x="16" y="128" width="260" height="112" rx="5"/>
<text class="s m" x="26" y="146">registry (dict)</text>
<rect class="bxa" x="26" y="154" width="240" height="24" rx="3"/>
<text class="s mono" x="146" y="170.2" text-anchor="middle">"bert" → BertModel</text>
<rect class="bx" x="26" y="182" width="240" height="24" rx="3"/>
<text class="s mono" x="146" y="198.2" text-anchor="middle">"gpt2" → GPT2Model</text>
<rect class="bx" x="26" y="210" width="240" height="24" rx="3"/>
<text class="s mono" x="146" y="226.2" text-anchor="middle">"t5" → T5Model</text>
<rect class="bxa" x="306" y="148" width="160" height="34" rx="5"/>
<text class="s mono" x="386" y="169.2" text-anchor="middle">BertModel(config)</text>
<path class="la" d="M266,166 H304" marker-end="url(#b0102ha)"/>
<path class="la" d="M386,182 V206" marker-end="url(#b0102ha)"/>
<rect class="bx" x="306" y="208" width="160" height="34" rx="5"/>
<text class="s" x="386" y="229.2" text-anchor="middle">load weights</text>
<path class="la" d="M386,242 V266" marker-end="url(#b0102ha)"/>
<rect class="bxo" x="306" y="268" width="160" height="34" rx="5"/>
<text class="s" x="386" y="289.2" text-anchor="middle">ready model</text>
<text class="s m" x="16" y="272">Same idea:</text>
<text class="s m" x="16" y="290">AutoTokenizer, AutoConfig</text>
</svg>
<figcaption>The factory reads one string from the config and looks up the class in a dict registry.</figcaption>
</figure>

## Dunder Methods That Earn Their Keep

Python has 100+ dunder methods. Most never touched. Handful shows up in ML code constantly — difference between reading framework source fluently and staring in confusion.

`__call__` — makes instance callable like function. `model(x)` → `model.__call__(x)`. PyTorch `nn.Module` defines `__call__` to run hooks + autograd before calling `forward()`. Why `model(x)` ≠ `model.forward(x)` — forward() skips entire hook and gradient machinery.

`__len__` **+** `__getitem__` — dataset pattern. PyTorch `DataLoader` needs `__len__` (how many samples) and `__getitem__` (fetch by index). Implement two methods → works with shuffling, batching, multi-worker loading.

```python
class TextDataset:
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

# DataLoader(TextDataset(texts, labels), batch_size=32, shuffle=True)
# Batching, shuffling, multiprocess prefetch — all from two methods.
```

`__enter__` **+** `__exit__` — context managers. Every `with torch.no_grad():` or `with open(path) as f:`. `__enter__` sets up resource, `__exit__` tears down — even if exception fires. Anything needing guaranteed cleanup: timers, gradient disabling, DB connections.

```python
import time

class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        print(f"{self.elapsed:.3f}s")
        return False   # don't suppress exceptions

# with Timer():
#     model.fit(X, y)
# prints elapsed time even if fit() crashes
```

`__repr__` — debugging. Controls what you see in REPL/print. Sklearn auto-generates from `get_params()` → shows `RandomForestClassifier(n_estimators=100, ...)` instead of memory address. Define one string method → make it `__repr__`.

`__iter__` **+** `__next__` — makes objects iterable. Essential for streaming datasets that don't fit in memory.

```python
class BatchIterator:
    def __init__(self, X, y, batch_size=32):
        self.X, self.y = X, y
        self.batch_size = batch_size
        self.idx = 0

    def __iter__(self):
        self.idx = 0
        return self

    def __next__(self):
        if self.idx >= len(self.X):
            raise StopIteration
        sl = slice(self.idx, self.idx + self.batch_size)
        self.idx += self.batch_size
        return self.X[sl], self.y[sl]

# for X_batch, y_batch in BatchIterator(X, y, batch_size=64):
#     train_step(X_batch, y_batch)
```

## Modern Toolkit — Dataclasses and Protocols

Config class that's nothing but `__init__` storing dozen parameters? `@dataclass` kills boilerplate dead.

```python
from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    lr: float = 0.001
    epochs: int = 100
    batch_size: int = 32
    tags: list = field(default_factory=list)

cfg = TrainConfig(lr=0.01)
print(cfg)   # TrainConfig(lr=0.01, epochs=100, batch_size=32, tags=[])

cfg2 = TrainConfig(lr=0.01)
cfg == cfg2  # True — __eq__ compares all fields automatically
```

`@dataclass` auto-generates `__init__`, `__repr__`, `__eq__` from field annotations. Add `frozen=True` → immutable config object, `FrozenInstanceError` on modification, `__hash__` auto-generated → works as dict keys and set members.

`field(default_factory=list)` solves mutable default problem. Creates fresh list for each instance. Dataclass equivalent of `items=None; self.items = items or []` pattern, but cleaner.

HuggingFace uses dataclasses extensively for training arguments. `TrainingArguments` = dataclass with dozens of fields — works with serialization, comparison, printing for free.

Protocols (covered earlier) = typing-era answer to duck typing. Python traditionally: "has `fit` method → it's model." Protocol lets you express contract in code, `mypy` verifies statically. No inheritance. No runtime overhead. Dataclasses for data-holding classes + Protocols for behavioral contracts = most of what you need for clean modern Python ML.

## Anti-Patterns That Kill Codebases

- **God Class** — does everything (load, train, evaluate, save, notify). Fix: extract separate objects, wire in thin orchestrator.
- **Deep Inheritance** — 3+ levels = can't trace which method runs. Fix: flatten to 1-2 levels into framework base, compose the rest.
- **Global Mutable State** — singleton configs, module-level dicts mutated during training. Spaghetti script wearing class costume. Fix: pass dependencies explicitly.
- **Premature Abstraction** — building BaseModel with factory pattern before second implementation exists. Rule: wait for 2-3 concrete implementations before extracting shared interface.

## Recall
1. What is the main argument for classes, stripped to the bone?
2. How does an ABC differ from a Protocol in when and how it checks a contract?
3. What three sklearn conventions make a custom estimator work with `GridSearchCV`?
4. In the diamond example, why does `B`'s `super().__init__()` call `C` and not `A`?
5. When should you inherit, and when should you compose?
6. Why must you call `model(x)` and not `model.forward(x)` in PyTorch?
7. What does `field(default_factory=list)` fix in a dataclass?

<details><summary>Answers</summary>

1. State and behavior travel together, so bugs have fewer places to hide (encapsulation).
2. An ABC refuses to create an instance at runtime if an abstract method is missing. A Protocol needs no inheritance; it uses structural subtyping and a type checker (`mypy`, `pyright`) verifies it at analysis time.
3. `__init__` stores hyperparameters only; `fit()` returns `self`; fitted attributes end with an underscore (`coef_`).
4. `super()` means "call the next class in the MRO chain", not "call my parent". For `D(B, C)` the MRO is `D, B, C, A, object`.
5. Inherit when a framework gives a base class with real functionality (`nn.Module`, `BaseEstimator`). Compose when you build your own system and need flexibility (about 20% inheritance, 80% composition).
6. `nn.Module.__call__` runs pre-hooks, post-hooks and autograd setup around `forward()`. Calling `forward()` directly skips that machinery.
7. The mutable default problem: each instance gets a fresh list instead of one shared list.

</details>

## Related on BackpropBytes
- [From script to class](../learn/11-from-script-to-class.html)
- [Reuse: inheritance vs composition](../learn/12-reuse-inheritance-vs-composition.html)
- [The data model: dunders, properties, descriptors](../learn/13-the-data-model-dunders-properties-descriptors.html)
- [Modern classes and production design](../learn/14-modern-classes-and-production-design.html)
- [025 — The Patterns You'll Actually See in Production](../topics/025-the-patterns-youll-actually-see-in-production.html)
- [026 — The Anti-Patterns That Kill Codebases](../topics/026-the-anti-patterns-that-kill-codebases.html)
