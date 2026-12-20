# Glossary

Every AI/ML term the site uses, in one or two plain sentences, with the page that explains it best.

<!--
One entry per line:

- **term** (@page hint) Definition in one or two plain sentences.

The hint after @ picks the page that explains the term best. It can be an exact id
(t23, read-ch01-03, guide-vllm, p3) or a phrase from a topic, deep-dive, section or part title.
Entries are grouped by first letter when the glossary page is built. Keep terms unique.
-->

## A

- **A/B test** (@Experimental design & A/B testing) A randomized experiment comparing two variants on a metric. Random assignment is what makes the difference causal.
- **abstractive summarization** (@Summarization) Generating a new, shorter text. It is more fluent and more flexible, at the cost of possible hallucination.
- **action** (@RL foundations) A choice the agent makes: a move, a token, a tool call. The action space can be discrete or continuous.
- **activation function** (@Why Nonlinearity Is Everything) The nonlinear function applied after a layer's linear part: ReLU, GELU, sigmoid, tanh. Without one, stacked layers collapse into a single linear map.
- **activation memory** (@Performance & memory) The stored intermediate tensors needed for the backward pass. It usually dominates training memory at long sequence lengths, which is why checkpointing exists.
- **active learning** (@Labels, quality, discovery) Choosing which unlabelled examples are most worth labelling, usually the ones the model is least sure about. It stretches a labelling budget.
- **actor-critic** (@RL foundations) Combining a policy (actor) with a learned value estimate (critic) that reduces the gradient's variance. Most modern deep RL is actor-critic.
- **AdaGrad** (@Optimizer lineage) Scaling each parameter's step by its accumulated squared gradients, so rarely updated parameters move more. The accumulation only grows, so learning stalls.
- **Adam** (@Optimizer lineage) Adaptive Moment Estimation: momentum on the gradient and on its square, each bias-corrected. It is the default optimizer for transformers.
- **AdamW** (@Optimizer lineage) Adam with decoupled weight decay, applying the shrinkage directly to the weights. It regularizes better than adding L2 into the gradient.
- **adapter** (@PEFT lineage) A small bottleneck module inserted into a frozen model and trained on the new task. The original PEFT approach, before LoRA.
- **advantage** (@RL foundations) How much better an action is than the average action in that state, A = Q − V. It is what policy gradients actually multiply by.
- **agent** (@Agent Architecture) An LLM-driven system that loops: it reasons, calls tools, observes the results, and continues until the task is done. The model is the core; the harness supplies tools, memory and control.
- **agent evaluation** (@Evaluation & observability) Measuring whether an agent completes tasks, at what cost, and how it fails. Final-answer accuracy hides bad trajectories; step-level checks are needed.
- **agent framework** (@Framework Motivation) A library that supplies the loop, tool plumbing, memory and multi-agent patterns. LangGraph, AutoGen and the OpenAI Agents SDK are examples; frameworks save boilerplate but hide control.
- **agent loop** (@The Perceive-Reason-Act Loop) The cycle of observing state, deciding on an action, executing it, and observing again. Everything agentic is a variation on this loop.
- **Airflow** (@Orchestration lineage) The long-standing Python DAG orchestrator for batch pipelines. Its asset-centric successors (Dagster) push toward treating data assets as first-class.
- **alerting** (@Alerting) Turning monitoring signals into notifications for humans, with thresholds and deduplication so alerts stay trustworthy. Alert fatigue is the real failure mode.
- **ALiBi** (@Positional encoding lineage) Attention with a linear penalty on distance, added to scores instead of any position vector. It extrapolates to longer contexts reasonably well.
- **alignment** (@Alignment research) Making a model's behaviour match human intent and values, especially where the objective is ambiguous. It includes post-training, safety and the open research problem of specification.
- **all-reduce** (@Parallelism lineage) The collective that sums a tensor across ranks and gives every rank the result. Data-parallel training is one all-reduce of gradients per step.
- **anchor box** (@Shared vocabulary) A predefined reference box shape that a detector adjusts. Anchors became unnecessary with DETR and some modern YOLOs.
- **anomaly detection** (@Anomaly detection) Finding points that do not fit the normal pattern: via density, distance, reconstruction error or isolation. Rare events make it a labelled-data-poor problem.
- **ANOVA** (@Tests by data type) Analysis of variance: comparing means across several groups by splitting total variance into between-group and within-group parts. It generalizes the two-sample t-test.
- **Apache Arrow** (@How data moves) A language-independent in-memory columnar format. It is why pandas, Polars and DuckDB can share data with near-zero copying.
- **approximate nearest neighbor** (@ANN index lineage) Finding close vectors without checking all of them, the core trade of speed versus recall. Vector databases are largely ANN indexes with plumbing.
- **arithmetic intensity** (@GPU & memory fundamentals) Operations per byte moved. High intensity is compute-bound; low intensity is memory-bound, and optimizing flops there does nothing.
- **attention** (@self-attention from first principles) A mechanism that lets each position in a sequence weigh every other position and mix in their information. It is the core operation of the transformer.
- **attention head** (@Self-attention from first principles) One learned query/key/value projection plus its attention weighting. Heads are the parallel units inside multi-head attention.
- **attention rollout** (@Interpretability) Propagating attention weights across layers to see which input tokens influenced an output. It is a heuristic, since attention is not the only path through the network.
- **AUC** (@Classification metrics) The area under the ROC curve, equal to the probability that a random positive scores above a random negative. 0.5 is chance and 1.0 is perfect ranking.
- **autoencoder** (@Autoencoders → VAEs) A network trained to reconstruct its input through a narrow bottleneck. The bottleneck is a learned representation, and denoising or masking makes it stronger.
- **AutoGen** (@Microsoft: AutoGen) A Microsoft framework for multi-agent conversations where agents talk to each other to solve tasks.
- **autograd** (@Autograd in PyTorch) Automatic differentiation: the framework records operations and applies the chain rule to get gradients. You write the forward pass; it writes the backward one.
- **autonomous agent** (@Agent Architecture) An agent that runs many steps without a human approving each one, within some budget and permission boundary. Autonomy is a dial, not a binary.
- **AWQ** (@Post-training quantization lineage) Activation-aware weight quantization: it protects the small fraction of salient weight channels, identified from activation magnitudes, at 4 bits.
## B

- **backpropagation** (@backpropagation autograd) The algorithm that computes how much each parameter contributed to the loss by applying the chain rule backwards through the network. Frameworks do it for you as automatic differentiation.
- **bag of words** (@Sparse counts) Representing text as counts of its words, ignoring order. It is the simplest text baseline, and often surprisingly strong.
- **bagging** (@Bagging → random forest) Training many models on bootstrap samples and averaging them. It mainly reduces variance, and it works best with unstable learners like trees.
- **base model** (@Supervised finetuning) The pretrained model before instruction tuning or preference alignment. It continues text well but does not reliably follow requests.
- **batch inference** (@When does the cooking happen) Running the model over many inputs on a schedule and storing the outputs. Cheap and simple, but predictions go stale.
- **batch normalization** (@Normalization lineage) Normalizing each feature across the batch during training, with running statistics at inference. It stabilizes CNN training but couples examples and behaves differently in train and eval.
- **batch size** (@Batch size & gradient accumulation) How many examples go into one gradient estimate. Larger batches are more stable and efficient per example but often need a higher learning rate.
- **Bayes' theorem** (@Bayes' theorem) P(θ | data) is proportional to P(data | θ) P(θ): posterior = likelihood × prior, normalized. It is how beliefs update with evidence.
- **Bayesian optimization** (@Gaussian processes & Bayesian optimization) Fitting a surrogate model (often a Gaussian process) to past trials and choosing the next setting where improvement looks likely. It is sample-efficient for expensive runs.
- **beam search** (@Decoding strategies) Keeping the k best partial sequences at each step and expanding them. It finds higher-probability outputs than greedy, at k times the cost.
- **Bellman equation** (@RL foundations) The recursive relation expressing value in terms of immediate reward plus discounted next value. It is the foundation of almost every RL algorithm.
- **benchmark** (@Evaluation) A fixed dataset and metric for comparing models. Good ones are hard, uncontaminated, and measure something that transfers to real use.
- **BERT** (@Encoder family) The bidirectional encoder pretrained with masked language modeling and next-sentence prediction. It is the reference encoder model.
- **BF16** (@Precision lineage) 16-bit float with 8 exponent bits and 7 mantissa bits: FP32's range with less precision. It is the usual default for LLM training because it needs no loss scaling.
- **bias-variance tradeoff** (@Bias–variance tradeoff) Expected error splits into bias (wrong assumptions), variance (sensitivity to the sample), and irreducible noise. More capacity lowers bias and raises variance.
- **BLEU** (@Machine translation lineage) A precision-based n-gram overlap score with a brevity penalty, for translation. Cheap but blind to meaning and paraphrase.
- **BM25** (@Lexical retrieval) A ranked bag-of-words retrieval function based on term frequency, inverse document frequency and document length. It is still a hard baseline to beat.
- **boosting** (@Boosting lineage) Building weak models sequentially, each focused on the errors of the previous ones. It mainly reduces bias, and it can overfit if pushed too far.
- **bootstrap** (@Resampling) Estimating uncertainty by resampling the data with replacement and recomputing the statistic many times. It needs no formula for the statistic's distribution.
- **bounding box** (@Shared vocabulary) The rectangle around an object, stored as corners or center plus width and height. IoU compares two of them.
- **broadcasting** (@t23) NumPy's rule for doing math on arrays of different shapes: line the shapes up from the right, and each pair must match or be 1. A size-1 axis is stretched without copying data.
- **byte pair encoding** (@tokenization lineage) A tokenizer that starts from single bytes or characters and repeatedly merges the most frequent adjacent pair into a new token. It gives a fixed vocabulary that balances common words and rare text.
## C

- **canary release** (@Shadow mode) Sending a small share of traffic to the new model and watching metrics before widening it. The standard way to deploy anything risky.
- **catastrophic forgetting** (@Continual learning) Losing old skills when training on new data because weights move away from the old solution. Rehearsal, regularization and adapters are the usual mitigations.
- **causal inference** (@Causal inference) Estimating what would have happened under an intervention, not just what correlates with what. Tools: randomized experiments, instrumental variables, difference-in-differences, and DAG-based adjustment.
- **causal language modeling** (@Decoder family) Predicting the next token from everything before it, the GPT objective. It is the pretraining task behind most modern LLMs.
- **causal mask** (@Self-attention from first principles) Setting attention scores to −∞ above the diagonal so a token cannot see future tokens. It is what makes a decoder autoregressive.
- **central limit theorem** (@Limit theorems & concentration) Averages of many independent samples approach a Gaussian, whatever the original distribution. It is why means have known error bars.
- **chain rule** (@Derivatives) The rule for differentiating composed functions: multiply the outer derivative by the inner one. Backpropagation is just the chain rule applied in reverse.
- **chain-of-thought** (@Prompt-level reasoning lineage) Asking the model to write intermediate reasoning before the answer. It helps on multi-step problems, and it is why "reasoning" models were a natural next step.
- **champion-challenger** (@Shadow mode) Keeping the current model (champion) and evaluating challengers against it on live or held-out data before promotion.
- **chat template** (@Supervised finetuning) The exact formatting of system, user and assistant turns, including special tokens, that a model was tuned on. Getting it wrong silently degrades output.
- **Chinchilla** (@Scaling laws) The finding that, for a fixed compute budget, models should be smaller and trained on far more tokens than earlier practice. Roughly 20 tokens per parameter was the recipe it suggested.
- **chunking** (@The basic pipeline) Splitting documents into pieces small enough to embed and fit in the prompt. Chunk size and overlap strongly affect retrieval quality.
- **CI/CD** (@CI/CD and continuous training) Continuous integration and delivery: automatic tests and deploys on every change. For ML it extends to automatic retraining and validation.
- **class imbalance** (@Class imbalance) When one class vastly outnumbers another, so accuracy is misleading and the model ignores the minority. Fixes: resampling, class weights, better metrics.
- **classifier-free guidance** (@Controllable text-to-image) Mixing the conditional and unconditional predictions at sampling time to sharpen the match to the prompt. Higher guidance means more prompt fidelity and less diversity.
- **CLIP** (@CLIP family) Contrastive training of an image encoder and a text encoder on image-caption pairs, so matching images and texts land nearby. It enables zero-shot classification and is a backbone for many multimodal systems.
- **CLIP score** (@Evaluating generative models) The CLIP similarity between an image and its prompt, used to measure prompt faithfulness. It inherits CLIP's blind spots.
- **code generation agent** (@Code generation agents) An agent that writes, runs and tests code in a loop until it works. The test feedback is what makes it more reliable than one-shot generation.
- **collaborative filtering** (@Recommender lineage) Recommending from patterns of user-item interactions alone, without item content. Matrix factorization learns a latent vector per user and per item.
- **computational graph** (@Autograd in PyTorch) The directed graph of operations built during the forward pass, with tensors as nodes. Backpropagation walks it in reverse to accumulate gradients.
- **computer-use agent** (@Computer-use agents) An agent that sees a screen and drives a mouse and keyboard. It is powerful because it can use any app, and brittle because pixels are noisy.
- **concept drift** (@The Three Faces of Drift) When the relationship between inputs and labels changes, so the same input should now get a different answer. It is harder to detect than input drift.
- **confidence interval** (@Estimation & confidence intervals) A range built so that, over repeated samples, it covers the true parameter a stated fraction of the time. It is a statement about the procedure, not one interval.
- **confusion matrix** (@Classification metrics) A table of predicted versus actual classes: true positives, false positives, false negatives, true negatives. Every classification metric is derived from it.
- **constitutional AI** (@Safety in practice) Using a written set of principles to have a model critique and revise its own outputs, with AI feedback replacing some human labels. It is one route to alignment.
- **context management** (@Putting it together) Deciding what stays in the prompt: recent turns, summaries, retrieved facts, tool outputs. Agents fail more often from a cluttered context than from a weak model.
- **context window** (@Managing the context window) The maximum number of tokens the model can condition on at once. It bounds what you can put in a prompt, and its effective use is often shorter than its stated limit.
- **contextual embedding** (@Contextual embeddings) A vector for a token computed from its whole context, so "bank" differs in "river bank" and "bank loan". BERT and GPT produce these.
- **continuous batching** (@Batching lineage) Adding and removing requests from a running batch at every decoding step instead of waiting for the slowest. It is the main reason serving throughput improved so much.
- **contrastive learning** (@Self-supervised) Learning by pulling matching pairs together and pushing non-matching pairs apart in embedding space. Labels come free from the pair construction.
- **contrastive loss** (@Representation losses) Pulling representations of matching pairs together and pushing non-matching ones apart. SimCLR and CLIP are its big successes.
- **ControlNet** (@Controllable text-to-image) A side network that injects extra conditions (edges, pose, depth) into a frozen diffusion model. It adds control without retraining the base.
- **convex function** (@Optimization theory) A function whose graph lies below any chord between two points, with one global minimum. Gradient descent finds it reliably; neural nets are not convex.
- **convolution** (@Why convolution) Sliding a small learned kernel over an image and summing products at each position. It shares weights across space, so it is cheap and translation-equivariant.
- **convolutional neural network** (@Backbones) A stack of convolution, activation and pooling layers. Its weight sharing and locality make it the classic image architecture.
- **coreference resolution** (@Semantics and discourse) Finding which mentions in a text refer to the same entity ("she" = "Maria"). It is part of discourse understanding.
- **corpus** (@Text preprocessing) The collection of text a model is trained or evaluated on. Its size, mix and quality often matter more than architecture choices.
- **correlation** (@Descriptive statistics & correlation) Covariance divided by both standard deviations, so it lies between -1 and 1. It measures linear association, not causation.
- **cosine annealing** (@Learning-rate schedules) Decaying the learning rate along a cosine curve to near zero by the end of training. A common default after warmup.
- **cosine similarity** (@Vectors) The cosine of the angle between two vectors, from their dot product divided by both lengths. It ignores magnitude, which is why embeddings use it.
- **cost per token** (@Cost optimization) The unit economics of LLM serving: GPU hours divided by tokens produced. Batching, caching, quantization and smaller models all move it.
- **covariance** (@Expectation, variance & covariance) How two variables move together: positive when they rise together, negative when they move oppositely. It is the raw, unscaled version of correlation.
- **covariate shift** (@The Three Faces of Drift) A special case of drift where p(x) changes but p(y | x) does not. Importance weighting can correct it if you know the new distribution.
- **CrewAI** (@Role-based crews) A framework that organizes agents as a "crew" with roles, tasks and a manager. It fits workflows that map naturally to a team.
- **cross-attention** (@The attention lineage) Attention where queries come from one sequence (the decoder) and keys and values from another (the encoder or retrieved context). It is how a decoder reads a source.
- **cross-entropy** (@Cross-entropy & KL divergence) The average number of bits needed to encode samples from one distribution with a code designed for another. It is the standard classification loss.
- **cross-validation** (@Cross-validation) Rotating which fold is held out, training once per fold, then averaging. It gives a more stable estimate than one split, at k times the cost.
- **CUDA** (@GPU & memory fundamentals) NVIDIA's parallel computing platform and language for writing GPU kernels. PyTorch and most GPU libraries sit on top of it.
- **curriculum learning** (@Curriculum learning) Ordering training data from easy to hard, or changing its mix over time. It can speed convergence and shape what the model learns.
## D

- **data augmentation** (@Data augmentation) Making extra training examples by flipping, cropping, jittering color and so on. It teaches invariances and is often worth more than a fancier model on small data.
- **data deduplication** (@Pretraining data) Removing repeated documents and near-duplicates. It reduces memorization, wastes less compute, and usually improves quality.
- **data drift** (@The Three Faces of Drift) The input distribution changing after training, without the input-output relationship changing. Monitoring input statistics catches it early.
- **data lake** (@Where data lives) Cheap object storage for raw files of every format. Schema is applied when reading, which is flexible and can become a swamp.
- **data leakage** (@Data leakage) Information from the target or the future sneaking into training features or preprocessing. It produces great offline scores and bad production ones.
- **data mixture** (@Pretraining data) The proportions of code, web, books, math and other sources in pretraining. It strongly shapes what the model is good at.
- **data parallelism** (@Parallelism lineage) Replicating the model on every device, splitting each batch, and averaging gradients. The simplest and most common way to scale training.
- **data versioning** (@Versioning data like code) Tracking datasets by content hash or snapshot so a model can be tied to the exact data it saw. DVC and lakehouse time travel are examples.
- **data warehouse** (@Where data lives) A structured, query-optimized store for analytics, usually columnar SQL (Snowflake, BigQuery, Postgres). It is where cleaned, modeled data lives.
- **data-centric AI** (@Data-centric AI) Improving results by fixing data (labels, coverage, deduplication) rather than models. Often the highest-leverage work, and the least glamorous.
- **DBSCAN** (@Density-based lineage) A density-based clusterer that groups points with enough neighbours and marks the rest as noise. It finds arbitrary shapes and needs no k, but struggles with varying density.
- **DDIM** (@Lineage: DDPM) A deterministic, non-Markovian sampler for diffusion models that allows far fewer steps. It is the ancestor of today's fast samplers.
- **DeBERTa** (@Encoder family) An encoder with disentangled attention separating content and position, plus an enhanced mask decoder. It improved on BERT and RoBERTa.
- **decision tree** (@Decision trees) Splitting the data on feature thresholds chosen to make child nodes purer. It is interpretable and handles interactions, but a single tree overfits.
- **decode** (@Why LLM inference is different) Generating tokens one at a time, each step memory-bound on the KV cache. It is why batching and cache size dominate cost.
- **deep research agent** (@Deep-research agents) An agent that decomposes a question, searches and reads many sources, and synthesizes a cited report. It is search plus planning plus long context.
- **DeepLab** (@Dense-prediction lineage) A segmentation family using atrous (dilated) convolution and pyramid pooling to get multi-scale context. Its output is coarse, refined with post-processing.
- **demographic parity** (@Fairness) Equal positive rates across groups, regardless of base rates. It is easy to check and can conflict with accuracy when groups genuinely differ.
- **denoising diffusion probabilistic model** (@Lineage: DDPM) DDPM: the original formulation with a fixed forward noising process and a learned reverse process, trained by predicting the noise. It made diffusion practical for images.
- **dense retrieval** (@Retriever lineage) Retrieving by embedding similarity rather than exact words. It handles paraphrase but can miss rare exact strings.
- **dependency parsing** (@Syntax) Recovering the grammatical head-and-modifier relations between words as a tree. Useful for structure-aware NLP.
- **determinant** (@Structure: subspaces) A single number for a square matrix that says how much it scales volume, and whether it flips orientation. Zero determinant means it squashes space and has no inverse.
- **DETR** (@Transformer lineage) Detection as set prediction: a transformer decoder outputs boxes directly, matched to ground truth by Hungarian assignment, so no anchors or NMS.
- **differential privacy** (@Privacy) A guarantee that an output barely changes whether any one person's data was included, controlled by ε. It bounds what an attacker can infer, at some accuracy cost.
- **diffusion model** (@Diffusion mechanics) A generative model trained to reverse gradual noising: learn to denoise at each level, then start from pure noise. It is stable to train and slow to sample without tricks.
- **DINO** (@Self-supervised: contrastive) Self-distillation with no labels: a student matches a momentum teacher's output on different views. It produces features that work remarkably well for segmentation.
- **discount factor** (@RL foundations) γ, how much future rewards count relative to immediate ones. Near 0 is myopic, near 1 is far-sighted and higher variance.
- **discriminator** (@GANs) The GAN's critic, trained to distinguish real from generated samples. Its job is only to train the generator, and it is usually discarded afterwards.
- **distributed data parallel** (@Parallelism lineage) PyTorch's multi-GPU data parallelism, with gradients all-reduced across ranks. It replicates the model and scales batch throughput.
- **Docker** (@t462) The container format that packages code and dependencies into one image. It is how a training or serving environment becomes reproducible.
- **DoRA** (@PEFT lineage) Weight-decomposed LoRA: adapt magnitude and direction separately, which often closes the gap to full fine-tuning at low rank.
- **dot product** (@Vectors) Multiply two vectors element by element and sum the results, giving one number. It measures how much they point the same way.
- **double descent** (@Beyond the classical U-curve) Test error can rise, then fall again as capacity grows past the point where the model can fit the training data. It explains why huge over-parameterized nets still generalize.
- **DPO** (@Preference alignment lineage) Direct Preference Optimization: a loss on preferred versus rejected pairs that implicitly optimizes the same objective as RLHF without a reward model or RL loop. It is simpler and widely used.
- **DQN** (@RL foundations) Deep Q-Network: Q-learning with a neural net, replay buffer and target network, famous for playing Atari from pixels.
- **dropout** (@Regularization) Randomly zeroing a fraction of activations during training, which forces redundant representations. At inference nothing is dropped, scaled to compensate.
## E

- **early stopping** (@Regularization) Stopping training when validation loss stops improving, keeping the best checkpoint. It is cheap regularization that needs an honest validation set.
- **effect size** (@Power, effect size) How large an effect is on a standardized scale, separate from whether it is statistically significant. A big p-value with a big effect may just mean a small sample.
- **eigendecomposition** (@Eigendecomposition) Writing a diagonalizable matrix as A = Q Λ Q⁻¹, with eigenvectors in Q and eigenvalues in Λ. It reveals the directions the matrix acts on independently.
- **eigenvalue** (@Eigendecomposition) A scalar λ for which a matrix satisfies A v = λ v for some nonzero vector v. It says how much that direction is stretched.
- **eigenvector** (@Eigendecomposition) A nonzero vector whose direction does not change when a matrix is applied; only its length is scaled, by the eigenvalue.
- **ELBO** (@Autoencoders → VAEs) Evidence lower bound: reconstruction quality minus KL between the approximate posterior and the prior. Maximizing it maximizes a lower bound on the data's log-likelihood.
- **elbow method** (@Clustering foundations) Plotting k-means cost against k and looking for the bend where extra clusters stop helping. Heuristic, but a useful first look.
- **embedding** (@Word embeddings) A dense learned vector for a token, word, sentence or item. Similar things end up with similar vectors, which is what makes them useful.
- **embedding model** (@Training embedding models) A model that turns text into a vector where closeness means semantic similarity. It is the heart of dense retrieval, and it is trained separately from the generator.
- **embodied AI** (@Embodied AI) Agents with a body: robots that perceive and act in the physical world. Real-time control, safety and sim-to-real transfer make it harder than chat.
- **encoder-decoder** (@Encoder-decoder with RNNs) An architecture with one network that understands the input and another that produces the output. T5 is its transformer form.
- **energy-based model** (@Flows, energy) A model that assigns low energy (high probability) to data and is trained by contrast with negative samples. Sampling is the hard part.
- **ensemble** (@Stacking & ensembles in production) Combining several models to get better or more stable predictions than any one. Bagging, boosting and stacking are the main families.
- **entropy** (@Entropy) The expected surprise of a random variable, or how many bits you need on average to describe it. Uniform distributions have the most entropy.
- **environment** (@RL foundations) The world an RL agent interacts with: it returns next states and rewards for actions. Games and simulators are cheap ones; real users are expensive.
- **epoch** (@The training loop) One full pass over the training set. Modern LLM pretraining usually counts tokens or steps rather than epochs.
- **epsilon-greedy** (@RL foundations) Acting greedily most of the time but taking a random action with probability ε. The simplest exploration rule.
- **equalized odds** (@Fairness) Equal true-positive and false-positive rates across groups, so errors are distributed evenly. It is stricter, and can conflict with demographic parity.
- **estimator API** (@The scikit-learn estimator API) scikit-learn's convention: `fit`, `predict`, `transform`, constructor arguments for hyperparameters. It is what makes pipelines and search composable.
- **ETL** (@How data moves) Extract, transform, load: pull data, clean it, then store it. Modern stacks often reverse it (ELT) and transform inside the warehouse.
- **expectation** (@Expectation, variance & covariance) The probability-weighted average of a random variable, written E[X]. For a sample it is just the mean.
- **expectation-maximization** (@EM & Gaussian mixtures) An iterative algorithm for models with hidden variables: compute expected responsibilities, then maximize the parameters. Each step never lowers the likelihood.
- **experiment tracking** (@Experiment tracking) Recording parameters, metrics, artifacts and code versions for every run. Without it, you cannot tell which change helped.
- **explainability** (@Explainability) Producing reasons a human can check: global feature importances or per-prediction attributions. It is a different goal from interpretability, which is understanding the model's internals.
- **exploding gradient** (@Vanishing & exploding gradients) Gradients growing without bound through repeated multiplication, causing huge updates or NaNs. Gradient clipping and careful initialization control it.
- **exploration-exploitation** (@RL foundations) The trade between trying things to learn and using what you already know. Pure exploitation gets stuck; pure exploration never earns.
- **extractive summarization** (@Summarization) Picking the most important sentences from the source. It cannot paraphrase but cannot hallucinate content either.
## F

- **F1 score** (@Classification metrics) The harmonic mean of precision and recall. It is high only when both are, which suits imbalanced classes.
- **fairness** (@Fairness) Whether a model's outcomes are just across groups, which has several incompatible definitions. You usually have to choose between demographic parity and equalized odds.
- **fastText** (@Word embeddings) word2vec extended with character n-grams, so vectors exist for rare and unseen words. Useful for morphologically rich languages.
- **feature engineering** (@Creating features) Turning raw fields into informative inputs: ratios, lags, aggregates, text counts. Domain knowledge often beats model capacity here.
- **feature map** (@The blocks) One channel of a convolution's output: a grid of activations showing where a pattern was detected.
- **feature pyramid network** (@One-stage lineage) Combining features from several depths so small and large objects are both detected well. Detection backbones almost always include one.
- **feature scaling** (@Outliers, scaling & skew) Putting numeric features on comparable ranges so distance-based and gradient-based methods behave. Standardization and min-max are the usual choices.
- **feature store** (@Feature stores) A system that computes features once, serves them to training and inference, and keeps them consistent. It exists to prevent training-serving skew.
- **federated learning** (@Privacy) Training across many devices or organizations without moving their raw data, only updates. It reduces data exposure but is not automatically private.
- **feed-forward network** (@Inside the block: residual stream) The two-layer MLP inside each transformer block, usually wider than the model dimension. Most of a transformer's parameters live here.
- **few-shot prompting** (@Prompting lineage) Putting a few example input-output pairs in the prompt so the model copies the pattern. It works without changing any weights.
- **FID** (@Evaluating generative models) Fréchet Inception Distance: how close generated and real image feature distributions are. Lower is better, but it is sensitive to preprocessing and sample size.
- **fine-tuning** (@Transfer learning) Continuing training of a pretrained model on a narrower dataset or task. Full fine-tuning updates all weights; PEFT updates a small part.
- **FlashAttention** (@Exact but IO-aware) An exact attention kernel that tiles the computation to keep blocks in fast SRAM and never writes the full score matrix to HBM. It is faster mostly by reducing memory traffic, not FLOPs.
- **flow matching** (@Lineage: DDPM) Training a velocity field to transport noise to data along simple probability paths. It is as simple as diffusion and often trains faster.
- **focal loss** (@Classification & probabilistic losses) Cross-entropy scaled by (1 − p)^γ so easy examples contribute less. It was designed for extreme foreground/background imbalance in detection.
- **foundation model** (@The foundation-model paradigm) A large model pretrained broadly and adapted to many downstream tasks rather than built for one. The term comes from the idea that others build on top of it.
- **FP16** (@Precision lineage) 16-bit float with 10 mantissa bits: precise but a narrow range, so it needs loss scaling. BF16 trades precision for FP32's range.
- **FP4** (@Precision lineage) 4-bit float with block scaling, recently used for pretraining on Blackwell-class hardware. It needs careful scaling because the mantissa is tiny.
- **FP8** (@Precision lineage) 8-bit float in two flavors, E4M3 for weights and E5M2 for gradients, with per-tensor or per-block scaling. It halves the cost again on Hopper and newer GPUs.
- **fully sharded data parallel** (@Parallelism lineage) PyTorch's ZeRO-3-style wrapper: parameters, gradients and optimizer state are sharded and gathered on demand. It trains models far bigger than one GPU's memory.
- **function calling** (@Function Calling Basics) The API-level name for tool calling: tools are described as JSON schemas and the model returns arguments. The runtime executes them and returns the result.
## G

- **Gaussian distribution** (@Random variables & the distribution toolkit) The bell-shaped normal distribution, fixed by a mean and a variance. The central limit theorem makes it appear everywhere.
- **Gaussian mixture model** (@EM & Gaussian mixtures) A model where each point comes from one of several Gaussians. It is a soft clustering, and the EM algorithm fits it.
- **Gaussian process** (@Gaussian processes & Bayesian optimization) A distribution over functions where any finite set of points is jointly Gaussian. It gives predictions with uncertainty, which makes it a natural surrogate in Bayesian optimization.
- **GELU** (@Activation lineage) A smooth ReLU-like activation, x·Φ(x), used in BERT and GPT. It slightly outperforms ReLU in transformers at a bit more cost.
- **generalized advantage estimation** (@RL foundations) GAE: a bias-variance dial for estimating advantages from n-step returns. The standard choice in PPO implementations.
- **generalized linear model** (@Generalized linear models) A model that keeps a linear predictor but allows other output distributions through a link function: logistic for counts, Poisson for rates, gamma for positive targets.
- **generative adversarial network** (@GANs) A generator and a discriminator trained against each other: the generator tries to fool the discriminator, which tries to tell fake from real. It produces sharp samples but is famously unstable.
- **generative model** (@Generative Model Families) A model of p(data) that can produce new samples. VAEs, GANs, diffusion models, flows and autoregressive models are the main families.
- **generator** (@GANs) The network that maps noise to samples and learns to fool the discriminator. In VAEs and diffusion it is replaced by a decoder or a denoiser.
- **GGUF** (@Serving engines) The file format used by llama.cpp and its ecosystem, packaging quantized weights and metadata for CPU and mixed CPU/GPU inference.
- **GIL** (@the GIL) The global interpreter lock: CPython allows only one thread to run Python bytecode at a time. Threads still help I/O-bound work, and multiprocessing or free-threaded builds avoid the limit.
- **Gini impurity** (@Decision trees) The chance of mislabelling a random point if it is labelled by a node's class distribution. One of the criteria a tree uses to pick a split.
- **GloVe** (@Word embeddings) Word vectors from factorizing a global co-occurrence matrix. It combines count-based and prediction-based views.
- **GPT** (@Decoder family) The decoder-only, causal-LM family from OpenAI. GPT-1 through GPT-4 established the pretrain-then-prompt paradigm.
- **GPTQ** (@Post-training quantization lineage) A one-shot 4-bit weight quantization method that compensates for error layer by layer using a small calibration set.
- **GPU** (@GPU & memory fundamentals) A processor with thousands of simple cores optimized for parallel arithmetic, plus very high memory bandwidth. Deep learning fits it because most work is big dense matrix multiplication.
- **gradient** (@gradients jacobians hessians) The vector of partial derivatives of a function with respect to its inputs. In training it points in the direction the loss increases fastest, so you step the other way.
- **gradient accumulation** (@Batch size & gradient accumulation) Summing gradients over several micro-batches before one update, which fakes a large batch on small memory. It does not reduce the compute, only the memory.
- **gradient boosting** (@Boosting lineage) Boosting where each new tree fits the negative gradient of the loss. XGBoost, LightGBM and CatBoost are its engineered descendants, and still win many tabular problems.
- **gradient checkpointing** (@Performance & memory) Recomputing activations during the backward pass instead of storing them all. It trades about a third more compute for much lower activation memory.
- **gradient clipping** (@Vanishing & exploding gradients) Rescaling the gradient when its norm exceeds a threshold, capping the update size. A standard safety net in RNN and LLM training.
- **greedy decoding** (@Decoding strategies) Taking the highest-probability token at each step. Fast and deterministic, but it misses sequences that need a temporarily worse token.
- **grid search** (@Hyperparameter search lineage) Trying every combination in a specified grid of hyperparameters. Simple and embarrassingly parallel, but exponential in the number of settings.
- **grounding** (@Hallucination) Tying generation to retrieved or given evidence, usually with citations. It reduces hallucination but does not eliminate it.
- **grouped-query attention** (@KV cache and head sharing) A middle ground: a few key/value heads, each shared by a group of query heads. It is the standard compromise between MHA quality and MQA speed.
- **GRU** (@The gated lineage) A simpler gated recurrent unit with reset and update gates. It matches LSTM on many tasks with fewer parameters.
- **GSM8K** (@Evaluation) Grade-school math word problems, a standard check of multi-step reasoning. Small changes in prompting can move scores a lot.
- **guardrails** (@Safety in practice) Checks around a model: input filters, output classifiers, schema validation, tool permissions. They are deterministic or separate-model layers, not a change to the model.
## H

- **Hadamard product** (@The Hadamard product) Element-by-element multiplication of two arrays of the same shape. It is not matrix multiplication.
- **hallucination** (@Hallucination) Fluent output that is not grounded in fact or in the provided source. It is a property of the generation process, not a bug with a single fix.
- **handoff** (@Communication) Passing control or a subtask from one agent to another, with context. Too many handoffs lose information; too few waste parallelism.
- **hazard function** (@Survival analysis) The instant rate of the event at time t given survival so far. It is what proportional-hazards models (like Cox) estimate.
- **HBM** (@GPU & memory fundamentals) High-Bandwidth Memory, the stacked DRAM next to the GPU die. It is fast but small compared with a CPU's RAM, and it holds everything for a training step.
- **He initialization** (@Weight initialization) Scaling initial weights by 2/fan_in, tuned for ReLU networks. Xavier uses 1/fan_in for symmetric activations like tanh.
- **Hessian** (@Gradients, Jacobians, Hessians) The square matrix of second partial derivatives. It describes curvature, which is why second-order optimizers use it and first-order ones approximate it.
- **hierarchical clustering** (@Hierarchical, spectral) Building a tree of merges or splits, from single points up to one cluster. You cut the tree at the height you want.
- **hinge loss** (@Classification & probabilistic losses) max(0, 1 − y·score), which stops caring once a point is correctly classified with margin. It is the SVM loss.
- **HNSW** (@ANN index lineage) Hierarchical Navigable Small World: a layered proximity graph for approximate nearest-neighbour search. It is fast and memory-hungry, and the default in many vector stores.
- **human-in-the-loop** (@Safety & sandboxing) A human approving or correcting some agent actions. The right amount depends on how costly a mistake is.
- **HumanEval** (@Evaluation) 164 Python coding problems scored by passing unit tests, reported as pass@k. It measures functional correctness, not code quality.
- **hybrid search** (@Retriever lineage) Combining lexical (BM25) and dense retrieval, then fusing the rankings. It hedges: exact terms win in one, paraphrase in the other.
- **hyperparameter** (@Hyperparameter search lineage) A setting chosen before training (learning rate, depth, regularization strength) rather than learned from the data. It is tuned on validation data.
## I

- **identity matrix** (@Matrices as transformations) The square matrix with ones on the diagonal and zeros elsewhere. Multiplying by it changes nothing.
- **imitation learning** (@RL foundations) Learning a policy from demonstrations rather than reward. Behaviour cloning is the simplest form, and it inherits the demonstrator's mistakes.
- **imputation** (@Missing data) Filling missing values with a mean, median, model prediction or a "missing" indicator. Dropping rows is the alternative, and often the honest one.
- **Inception module** (@CNN lineage) Parallel convolutions of different sizes concatenated in one block. It lets the network pick the right scale per layer.
- **inductive bias** (@Transformers enter vision) Assumptions built into an architecture, like CNNs' locality and translation equivariance. More bias means better with less data; less bias means more flexibility with more data.
- **InfiniBand** (@Clusters & scheduling) A high-throughput, low-latency interconnect used between GPU nodes. Tensor and pipeline parallelism are only as fast as this network.
- **information gain** (@Decision trees) The drop in entropy after a split. Another criterion for choosing splits, preferring them to random guessing.
- **infrastructure as code** (@Infrastructure as code) Defining servers, clusters and permissions in versioned files (Terraform, Helm) instead of clicking them together. It makes infrastructure reviewable and reproducible.
- **instance segmentation** (@Instance segmentation) Detecting each object and its pixel mask separately, even within one class. Mask R-CNN is the classic approach.
- **instruct model** (@Supervised finetuning) A base model tuned to follow instructions and hold a conversation. Most deployed assistants are instruct models.
- **instruction tuning** (@Supervised finetuning) SFT on a broad mix of tasks phrased as instructions, so the model generalizes to unseen requests. It is what turns a text completer into an assistant.
- **intersection over union** (@Shared vocabulary) IoU: the overlap area of two boxes divided by their union area. It is the standard measure of how well a predicted box matches.
- **inverse matrix** (@Linear systems & least squares) For a square matrix A, the matrix A⁻¹ with A A⁻¹ = I. Solving Ax = b with a solver is cheaper and more stable than computing it.
- **IPO** (@Preference alignment lineage) Identity Preference Optimization: a DPO variant that avoids overfitting to the preference pairs by treating the gap as a fixed target. It is more conservative than DPO.
- **iteration** (@The training loop) One optimizer step on one batch. "Step" is the same thing.
- **IVF** (@ANN index lineage) Inverted File index: cluster vectors and search only the nearest few clusters. It trades recall for speed, and pairs well with product quantization.
## J

- **Jacobian** (@Gradients, Jacobians, Hessians) The matrix of all first partial derivatives of a vector-valued function. Its shape is (outputs, inputs).
- **jailbreak** (@Safety in practice) Prompting a model into ignoring its safety rules, by role-play, encoding, or manufactured context. Defenses are an ongoing arms race.
- **JSON mode** (@Structured output and tool calling) A serving option that guarantees valid JSON, though not necessarily your schema. Structured output is the stricter version.
## K

- **k-means** (@Clustering foundations) Partitioning points into k clusters by alternating assignment to the nearest centroid and recomputing centroids. It assumes round, similar-sized clusters and needs k.
- **k-nearest neighbors** (@k-nearest neighbors) Predicting from the labels of the closest training points. There is no training phase, and distance metrics and scaling matter a lot.
- **Kafka** (@How data moves) A distributed log for streaming events, used to move data into features and applications in near real time. It decouples producers from consumers.
- **kernel** (@The blocks) The small weight grid a convolution slides over its input. Its size sets the receptive field of one layer; its values are learned.
- **kernel fusion** (@GPU & memory fundamentals) Combining several elementwise operations into one GPU kernel so intermediate results stay in registers or shared memory. It is a standard, large speedup for memory-bound chains.
- **kernel trick** (@Support vector machines) Computing inner products in a high-dimensional feature space without ever building the features. It turns a linear method into a nonlinear one cheaply.
- **KL divergence** (@Cross-entropy & KL divergence) A nonnegative, asymmetric measure of how one probability distribution differs from another. It equals cross-entropy minus entropy.
- **knowledge cutoff** (@Pretraining data) The date after which a model has seen no training data. It is why a model does not know recent events without retrieval or tools.
- **knowledge distillation** (@Knowledge distillation) Training a small student to match a large teacher's outputs or soft probabilities. The teacher's soft labels carry more signal than hard labels.
- **KTO** (@Preference alignment lineage) Kahneman-Tversky Optimization: aligns on binary "good/bad" signals instead of paired comparisons, so feedback is easier to collect.
- **Kubernetes** (@Cluster management) The standard container orchestrator: scheduling, scaling and networking across machines. Most serious serving stacks run on it or a managed equivalent.
- **KV cache** (@kv cache) Stored keys and values from earlier tokens, kept so a decoder does not recompute them at every step. It makes generation fast but grows with context length and batch size.
## L

- **L1 norm** (@Vectors) The sum of the absolute values of a vector's entries. It encourages sparsity when used as a penalty.
- **L2 norm** (@Vectors) The Euclidean length of a vector, the square root of the sum of squares. Also called the Euclidean norm.
- **label noise** (@Labels, quality) Wrong or inconsistent targets in the training data. It caps accuracy and encourages memorization; clean-room auditing and robust losses help.
- **lakehouse** (@Where data lives) A data lake with warehouse-style tables, transactions and catalogs on top (Delta, Iceberg, Hudi). It tries to get both flexibility and reliability.
- **LangGraph** (@LangChain → LangGraph) A graph-based agent framework where nodes are steps and edges are control flow, with explicit state. It is LangChain's answer to "agents are state machines".
- **language model** (@The pretrain-then-finetune paradigm) A model that assigns probabilities to text, usually by predicting the next token. Every LLM is one, plus scale and instruction tuning.
- **large language model** (@Orientation) A transformer-scale language model trained on a huge text mixture, usually with billions of parameters. "LLM" says nothing about architecture, only about scale and the language-modeling objective.
- **latency** (@Running it in production) How long one request takes, usually split into time to first token and per-token time. It is the metric users feel.
- **latent diffusion** (@Lineage: DDPM) Running diffusion in the compressed latent space of a VAE instead of pixels. It is what makes high-resolution image generation affordable (Stable Diffusion).
- **layer normalization** (@Normalization lineage) Normalizing each example's features across a layer, with learned scale and shift. It works with any batch size and is the default in transformers.
- **learned positional embedding** (@Positional encoding lineage) A trainable vector per position, added to token embeddings. Simple, but it cannot extrapolate past the trained length.
- **learning rate** (@Learning-rate schedules) The step size for gradient updates, the single most important training hyperparameter. Too high diverges, too low wastes time.
- **learning to rank** (@Learning to rank) Training models on the order of results rather than on individual scores, with losses over a whole ranking. Pointwise, pairwise and listwise are the three styles.
- **learning-rate schedule** (@Learning-rate schedules) Changing the learning rate over training: warmup, then decay. It improves stability and final quality compared with a constant rate.
- **least squares** (@Linear systems & least squares) Fitting a model by minimizing the sum of squared errors. When the system has no exact solution, it finds the closest one.
- **lemmatization** (@Text preprocessing) Reducing a word to its dictionary form using grammar ("was" → "be"). Slower than stemming but linguistically correct.
- **LIME** (@Explainability) Fitting a simple local surrogate around one prediction by perturbing inputs. It explains the neighbourhood, not necessarily the model.
- **linear attention** (@Linear attention and the recurrent revival) Rewriting attention so the softmax is replaced by a feature map, letting the K·V product be accumulated in linear time. It trades quality for speed and can be run as a recurrence.
- **linear regression** (@Linear regression (statistical view)) Fitting a straight-line relationship between inputs and a continuous output by least squares. Its coefficients show how much the output moves per unit of each input.
- **LLM gateway** (@The Gateway and the Router) One internal API in front of many model providers, handling routing, retries, keys, logging and cost. It stops every app from integrating every vendor.
- **LLM-as-judge** (@Evaluation) Using a strong model to grade other models' outputs against criteria. It scales human-like judgement cheaply, but inherits position, verbosity and self-preference biases.
- **log loss** (@Classification metrics) The average negative log-probability the model gave to the true class. It punishes confident mistakes and is what cross-entropy training minimizes.
- **logistic regression** (@Logistic regression) A linear model passed through a sigmoid to output a probability for binary classification. It is trained with cross-entropy, not squared error.
- **logits** (@Classification & probabilistic losses) The raw, unnormalized scores a model outputs before softmax. Losses and sampling work on logits; only display needs probabilities.
- **long context** (@Long context) Extending a model's usable input well beyond its training length. It takes position tricks, efficient attention, and lots of long documents.
- **long-term memory** (@Long-term) Storage outside the context: vector stores, files, databases, summaries, retrieved later. It is how an agent remembers across sessions.
- **LoRA** (@PEFT lineage) Low-rank adaptation: freeze the weight W and learn a small update B·A of rank r, so W + BA. It cuts trainable parameters and optimizer memory by orders of magnitude.
- **loss function** (@Choosing and designing a loss) The number training minimizes, measuring how wrong predictions are. Cross-entropy for classification and MSE for regression are the defaults.
- **loss scaling** (@Precision lineage) Multiplying the loss by a factor so FP16 gradients do not underflow, then dividing it back. Unnecessary in BF16's wider range.
- **lost in the middle** (@Long context) The finding that models use information at the start and end of a context better than in the middle. Position, not just length, matters.
- **LSTM** (@The gated lineage) A recurrent unit with input, forget and output gates plus a cell state, designed to carry information across many steps. It was the default sequence model before attention.
## M

- **machine translation** (@Machine translation lineage) Translating text from one language to another, the task that drove seq2seq and attention. It is now evaluated by both automatic metrics and human judges.
- **Mamba** (@Linear attention and the recurrent revival) A selective state space model whose parameters depend on the input, so it can choose what to remember. It is a serious alternative to attention for long sequences.
- **Markov chain** (@Monte Carlo → MCMC → HMC) A sequence where the next state depends only on the current one. MCMC samples from hard distributions by running a chain that settles on them.
- **masked autoencoder** (@Self-supervised: contrastive) Hiding most patches of an image and training the model to reconstruct them. It is the image analogue of masked language modeling, and it trains ViTs efficiently.
- **masked language modeling** (@Encoder family) Predicting randomly masked tokens from both sides, BERT's pretraining task. It builds bidirectional representations but is not a natural generator.
- **matrix** (@Matrices as transformations) A rectangular grid of numbers that acts as a linear transformation: it maps a vector to a new vector. Shape is (rows, columns).
- **matrix multiplication** (@Matrix multiplication: mechanics) The row-by-column product of two matrices, where each output cell is a dot product. Shapes must line up: (m, k) times (k, n) gives (m, n).
- **maximum likelihood** (@Maximum likelihood) Choosing parameters that make the observed data most probable under the model. Minimizing negative log-likelihood is the same thing, and gives cross-entropy loss.
- **mean absolute error** (@Regression & ranking metrics) The average absolute residual, in the target's units. It is robust to outliers and is minimized by the median.
- **mean squared error** (@Regression & ranking metrics) The average of squared residuals. It is sensitive to outliers and is minimized by predicting the mean.
- **mechanistic interpretability** (@Mechanistic interpretability) Reverse-engineering a network into human-understandable circuits, features and algorithms. It aims at understanding, not just correlation.
- **membership inference** (@Privacy) An attack that asks whether a specific record was in the training set. Models that memorize make it easy, which is why deduplication and privacy matter.
- **memory bandwidth** (@GPU & memory fundamentals) How fast data moves between GPU memory and compute, in GB/s. Many inference and elementwise operations are limited by it, not by arithmetic.
- **mixed precision** (@Precision lineage) Doing most math in FP16 or BF16 while keeping a master copy of weights in FP32. It speeds training up and halves activation memory, with small numerical care.
- **mixture of experts** (@Mixture of Experts lineage) A layer with many expert MLPs where a router activates only a few per token. It raises parameter count without raising compute per token.
- **MLflow** (@Experiment tracking) An open-source platform for tracking experiments, packaging projects and registering models.
- **MLOps** (@The Full Lifecycle) The engineering discipline of shipping and maintaining ML: data, training, deployment, monitoring, retraining. It is mostly software engineering with statistics in the middle.
- **MMLU** (@Evaluation) A multiple-choice benchmark across 57 academic subjects, widely quoted for general knowledge. Saturation and contamination have chipped at its value.
- **MobileNet** (@CNN lineage) A CNN built on depthwise separable convolutions, which are much cheaper than full convolutions. Designed for phones and edge devices.
- **model card** (@Evaluation) A short document describing a model's training, intended use, evaluation and limits. It is the minimum honesty an artifact should ship with.
- **Model Context Protocol** (@Protocol lineage) MCP: an open protocol for exposing tools, resources and prompts to LLM apps through servers. It decouples the tool from the model vendor.
- **model merging** (@Model merging and editing) Combining the weights of several fine-tuned models, by averaging, task arithmetic or more careful methods. It gets multi-skill models without retraining.
- **model registry** (@Model development path) A versioned store of trained models with metadata, lineage and stage labels (staging, production). It is what makes a deployment reproducible.
- **model-based RL** (@RL foundations) Learning or using a model of the environment to plan or generate imaginary experience. It is more sample-efficient when the model is good.
- **ModernBERT** (@Encoder family) A recent encoder combining RoPE, FlashAttention-style efficiency, and long context. It shows the BERT recipe is still competitive when modernized.
- **MoE routing** (@Mixture of Experts lineage) The learned choice of which experts each token goes to, usually top-k of a softmax. Load balancing losses keep a few experts from hogging all tokens.
- **momentum** (@Moving averages) Accumulating a moving average of past gradients so updates keep direction and smooth out noise. It is the first optimizer primitive, still inside Adam.
- **monitoring** (@The Observability Stack) Tracking system and model metrics in production: latency, errors, input distributions, output quality. It is how you notice failure without user complaints.
- **Monte Carlo** (@Monte Carlo → MCMC → HMC) Estimating an answer by averaging many random samples instead of solving it exactly. Its error shrinks like 1/√n.
- **multi-agent system** (@Orchestration Patterns) Several agents with different roles, tools or contexts working on one task. It helps when work genuinely splits; otherwise it adds coordination cost.
- **multi-armed bandit** (@RL foundations) One-state RL: choose among actions repeatedly and learn their rewards. A/B testing and ad selection are bandits.
- **multi-head attention** (@Self-attention from first principles) Several attention heads run in parallel on different learned projections, then concatenated and mixed. Each head can specialize on a different relation.
- **multi-head latent attention** (@KV cache and head sharing) MLA: compresses keys and values into a low-rank latent before caching, as in DeepSeek. It keeps quality while shrinking the KV cache a lot.
- **multi-query attention** (@KV cache and head sharing) Sharing one key/value head across all query heads, which shrinks the KV cache and speeds decoding. It costs some quality.
- **multilayer perceptron** (@Stacking Layers) A stack of fully connected layers with nonlinear activations. It is the basic feed-forward network, and the universal approximation theorem says it can approximate continuous functions given enough width.
- **multimodal model** (@Multimodal) A model that handles more than one modality: text, image, audio, video. The hard part is fusing them without one dominating.
- **multiple comparisons** (@Power, effect size) Testing many hypotheses at once inflates false positives, so corrections (Bonferroni, FDR) adjust the thresholds. This is why A/B tests with many metrics need care.
- **Muon** (@Optimizer lineage) An optimizer that orthogonalizes the update matrix (via a Newton-Schulz iteration) so all directions get a similar step. It is a recent alternative to Adam for large models.
- **mutual information** (@Mutual information) How much knowing one variable tells you about another, measured in bits. It is the KL divergence between the joint and the product of the marginals.
## N

- **n-gram** (@Sparse counts) A contiguous sequence of n tokens, used as a feature or a count-based language model. The sparsity curse hits fast as n grows.
- **naive Bayes** (@Naive Bayes) A classifier that applies Bayes' theorem while pretending features are independent given the class. The pretence is wrong, yet it works well for text.
- **named entity recognition** (@Named Entity Recognition) Finding and classifying spans as people, places, organizations and so on. Sequence labelling (BIO tags) is the classic framing.
- **NCCL** (@Parallelism lineage) NVIDIA's collective communication library for multi-GPU and multi-node operations like all-reduce and all-gather. Distributed training depends on it.
- **NDCG** (@Regression & ranking metrics) Normalized discounted cumulative gain: rank-weighted relevance, scaled by the best possible ranking. The standard metric when a result's position matters.
- **needle in a haystack** (@Long context) A test that hides one fact in a long context and asks for it back. It measures retrieval over the context, not reasoning over it.
- **NeRF** (@3D vision) Neural Radiance Fields: a network maps position and direction to density and color, rendered by ray marching. It was the first widely-adopted neural 3D reconstruction.
- **Nesterov momentum** (@Optimizer lineage) Momentum that evaluates the gradient at the look-ahead point, so it notices bad directions sooner. It often converges a bit faster than plain momentum.
- **neuron** (@The Artificial Neuron) The unit of a neural net: a weighted sum of inputs plus a bias, passed through an activation. Stack many and you get a network.
- **non-max suppression** (@Shared vocabulary) Removing duplicate detections: keep the best box, drop overlapping ones above a threshold, repeat. Detectors produce many boxes per object without it.
- **normalizing flow** (@Flows, energy) A generative model built from invertible transformations with tractable Jacobians, giving exact likelihoods. Flexible and exact, but invertibility constrains the architecture.
- **nucleus sampling** (@Decoding strategies) Top-p sampling: keep the smallest set of tokens whose probabilities sum to p, then sample. The budget adapts to how peaked the distribution is.
- **null hypothesis** (@Hypothesis testing) The default claim being tested, usually "no effect" or "no difference". A test asks how surprising the data would be under it.
## O

- **object detection** (@Object Detection) Finding and classifying every object in an image, usually as bounding boxes with labels and scores.
- **observability** (@Evaluation & observability) Logging, tracing and metrics that let you see what a system did after the fact. For agents it means every step is recorded and inspectable.
- **occupancy** (@GPU & memory fundamentals) How many warps are active on a GPU multiprocessor relative to the maximum. More occupancy hides memory latency, but too many registers or too much shared memory limits it.
- **OCR** (@Documents & OCR) Optical character recognition: turning images of text into text. Modern document AI adds layout and structure on top.
- **one-hot encoding** (@Categorical encoding) Representing a category as a vector of zeros with a single one. It avoids implying an order, but explodes with high cardinality.
- **online inference** (@When does the cooking happen) Serving one request at a time with low latency. It needs a live service, warm models, and much more engineering.
- **optical flow** (@Motion, tracking) The apparent pixel motion between two frames, as a vector field. It is the basis for tracking, stabilization and video understanding.
- **optimizer state** (@Optimizer lineage) Extra tensors an optimizer keeps per parameter, such as momentum and squared-gradient averages. For Adam it roughly triples weight memory.
- **orchestration** (@Orchestration Patterns) The control layer that decides who runs, in what order, and with what inputs: a supervisor, a graph, or a queue. It is the actual engineering of multi-agent systems.
- **ORPO** (@Preference alignment lineage) Odds-Ratio Preference Optimization: folds preference alignment into SFT with one loss, so no separate reference model is needed.
- **out-of-vocabulary** (@Subword vocabularies) A token not present in the model's vocabulary. Subword tokenizers largely solve it by decomposing anything into known pieces, down to bytes.
- **overfitting** (@Bias–variance tradeoff) Fitting the training data's noise so closely that performance on new data drops. The model has high variance.
## P

- **p-value** (@Hypothesis testing) The probability of seeing data at least as extreme as observed if the null hypothesis were true. It is not the probability that the null is true.
- **padding** (@Shape arithmetic) Adding border values (usually zeros) around an input so a convolution can keep its spatial size. Without it, every convolution shrinks the image.
- **PagedAttention** (@dive:vllm) Managing the KV cache in fixed-size blocks with a page table, like virtual memory. It nearly eliminates fragmentation and enables sharing across sequences.
- **panoptic segmentation** (@Panoptic segmentation) Combining "stuff" (sky, road) and "things" (each car) into one consistent pixel labelling.
- **parameter-efficient fine-tuning** (@PEFT lineage) Adapting a model by training a small number of added or selected parameters instead of all weights. LoRA is the most common form.
- **Parquet** (@How data moves) A columnar, compressed file format for analytics. Columnar layout means scanning one column is cheap, which matters at scale.
- **part-of-speech tagging** (@Sequence labeling) Labelling each token as noun, verb, adjective and so on. It is a foundational sequence-labelling task.
- **partial derivative** (@Derivatives) The derivative with respect to one input while holding the others fixed. Stack them and you get the gradient.
- **pass@k** (@Evaluation) The probability at least one of k generated samples is correct. It rewards diversity of attempts, so higher k is easier.
- **patch embedding** (@Transformers enter vision) Cutting an image into fixed patches and projecting each into the model dimension, so a transformer can read it as tokens.
- **perceptron** (@The Perceptron) The first trainable neuron: a linear threshold unit updated on mistakes. It can only separate linearly separable data, which is why XOR broke it.
- **perplexity** (@The task map) The exponentiated average negative log-likelihood, roughly "how many tokens the model is choosing among". Lower is better; it is only comparable across the same tokenizer.
- **pipeline** (@Preprocessing pipelines) Chaining preprocessing and a model into one object that fits and predicts together. It is the main defense against leakage, since every step is fit inside each fold.
- **pipeline orchestration** (@Orchestration lineage) Scheduling and coordinating multi-step data and ML jobs with dependencies and retries. Airflow, Dagster and Prefect are the usual tools.
- **pipeline parallelism** (@Parallelism lineage) Putting different layers on different devices and streaming micro-batches through them. It trades some bubble idle time for lower memory per device.
- **planner** (@Planning and Decomposition) The part of an agent that breaks a goal into steps before acting. Plans can be explicit text, a graph, or just the model's running reasoning.
- **point-in-time correctness** (@Point-in-time feature extraction) Computing features using only what was known at the prediction moment. It is the subtle, critical defense against time-travel leakage.
- **policy** (@RL foundations) The agent's rule or distribution over actions given a state. Policy gradient methods optimize it directly; value-based methods derive it from values.
- **policy gradient** (@RL foundations) Optimizing the policy directly by estimating the gradient of expected return. REINFORCE is the simplest version; PPO is the popular robust one.
- **pooling** (@The blocks) Summarizing a small region, usually by max or mean, to shrink spatial size and add invariance. Strided convolution often replaces it.
- **positional encoding** (@Positional encoding lineage) Any signal added to token embeddings that tells the model where each token sits. Without it, attention is permutation-invariant.
- **positive definite** (@Structure: subspaces) A symmetric matrix where xᵀ A x > 0 for every nonzero x. It behaves like a bowl: convex, invertible, with all eigenvalues positive.
- **post-training quantization** (@Post-training quantization lineage) Shrinking a trained model to 8 or 4 bits without retraining, using calibration data to set scales. It is the usual way to serve a model cheaply.
- **posterior** (@Bayesian inference in practice) The distribution over parameters after seeing data, from Bayes' theorem. Everything Bayesian is a question about it.
- **PPO** (@Preference alignment lineage) Proximal Policy Optimization: a policy-gradient method with a clipped ratio so updates stay near the old policy. It is the RL algorithm of classic RLHF.
- **precision** (@Classification metrics) Of everything the model flagged positive, the fraction that really is positive. High precision means few false alarms.
- **precision-recall curve** (@Classification metrics) Precision versus recall across thresholds. It is more informative than ROC when positives are rare.
- **preference optimization** (@Preference alignment lineage) The family (DPO, IPO, KTO, ORPO, ...) that trains on ranked outputs instead of demonstrations. It is cheaper than RLHF and often close in quality.
- **prefill** (@Why LLM inference is different) The first pass over the whole prompt, computing all its KV entries in parallel. It is compute-bound and sets the time to first token.
- **prefix caching** (@Batching lineage) Reusing the KV cache for a shared prompt prefix across requests. It makes repeated system prompts and multi-turn chats much cheaper.
- **pretraining** (@The pretrain-then-finetune paradigm) Training a model on broad unlabelled data before any specific task. It is where most of the capability (and cost) lives.
- **principal component analysis** (@PCA & relatives) Rotating data onto the orthogonal directions of greatest variance, then keeping the top ones. It is the eigendecomposition of the covariance (or the SVD of the data).
- **prior** (@Bayes' theorem) The distribution over parameters before seeing data. It is what regularization looks like in Bayesian terms.
- **probability distribution** (@Random variables & the distribution toolkit) The rule that assigns probabilities to a random variable's values or ranges. Common ones: Bernoulli, binomial, Gaussian, categorical.
- **probing** (@Looking inside: probing) Training a small classifier on a frozen model's internal representations to test what information they contain. It is evidence, not proof, of what the model uses.
- **product quantization** (@ANN index lineage) Compressing vectors into short codes by quantizing subspaces, so distances can be approximated from lookup tables. It shrinks the index dramatically at some recall cost.
- **profiling** (@Performance & memory) Measuring where time and memory actually go: kernels, data loading, communication. Optimizing without it is guessing.
- **prompt** (@Prompting lineage) The input text that conditions a model's response: instructions, examples, context. Prompting is programming the model in natural language.
- **prompt injection** (@Safety in practice) Malicious instructions hidden in content the model reads, which override the developer's intent. It is an inherent risk of mixing instructions and data in one context.
- **prompt management** (@Prompt management) Versioning, testing and rolling out prompts like code. Prompts are the interface to the model, and silent prompt changes are a classic production bug.
- **prompt tuning** (@PEFT lineage) Learning soft prompt vectors prepended to the input while the model stays frozen. It is cheap, but less powerful than LoRA in practice.
- **pruning** (@Pruning and sparsity) Removing weights, heads or layers that matter least. It cuts size and sometimes speeds things up, though unstructured sparsity often does not on real hardware.
## Q

- **Q-function** (@RL foundations) Q(s, a): expected return after taking action a in state s and then acting well. Q-learning boots it from its own estimates.
- **Q-learning** (@RL foundations) Learning the optimal Q-function by bootstrapping from max over next actions, off-policy. DQN is Q-learning with a neural network.
- **QLoRA** (@PEFT lineage) LoRA on top of a 4-bit quantized frozen base model, with paged optimizers. It makes fine-tuning a large model fit on one GPU.
- **quantization** (@quantization fundamentals) Storing weights or activations in fewer bits (FP8, INT8, 4-bit) instead of FP32/FP16. It shrinks memory and speeds up inference, at the cost of some numerical error.
- **quantization-aware training** (@Quantization fundamentals) Training with simulated quantization in the forward pass so the model adapts to low precision. It costs a training run but keeps more quality at aggressive bit widths.
- **question answering** (@Question Answering) Answering a question from a passage (extractive), from generated text (generative), or from open documents (open-domain). It is the task RAG serves.
## R

- **R-CNN** (@Two-stage lineage) The first modern detector: propose regions, run a CNN on each, classify. It was accurate and painfully slow, which Fast and Faster R-CNN fixed.
- **R-squared** (@Regression & ranking metrics) The fraction of the target's variance explained by the model, from 0 (as good as predicting the mean) to 1. It can go negative on held-out data.
- **random forest** (@Bagging → random forest) Bagged decision trees that also see a random subset of features at each split. Decorrelating the trees makes the average much better than one tree.
- **random search** (@Hyperparameter search lineage) Sampling hyperparameter combinations at random instead of on a grid. It usually finds good settings faster because only a few dimensions matter.
- **random variable** (@Random variables & the distribution toolkit) A number determined by a random outcome, with a distribution over its possible values. Capital letters (X) usually name it.
- **rank** (@Structure: subspaces) The number of independent rows or columns of a matrix, or the number of independent directions its columns span. It is not the number of tensor dimensions.
- **Ray** (@Cluster management) A distributed Python framework for parallel tasks and actors, with libraries for training, tuning and serving. It is a common substrate for ML workloads.
- **ReAct** (@Prompt-level reasoning lineage) Interleaving reasoning with actions (tool calls, searches) and observations. It is the pattern most agents are built on.
- **reasoning model** (@Test-time compute) A model trained to spend many tokens thinking before answering, often with RL on verifiable problems. More test-time compute then buys more accuracy.
- **recall** (@Classification metrics) Of everything that really is positive, the fraction the model found. High recall means few misses.
- **receptive field** (@The blocks) The region of the input that affects one output unit. It grows with depth, kernel size, stride and dilation.
- **recommender system** (@Recommender lineage) Predicting what a user will like or engage with, from interactions, item features or both. Ranking, not just rating, is usually the real goal.
- **recurrent neural network** (@The vanilla RNN) A network that processes a sequence step by step, carrying a hidden state forward. It shares weights across time, but struggles to remember long dependencies.
- **red teaming** (@Safety in practice) Deliberately attacking a model or system to find failures before users do. It covers both misuse and ordinary bugs.
- **region proposal** (@Two-stage lineage) A candidate region that might contain an object, which a second stage then classifies and refines. It is the "two" in two-stage detectors.
- **regularization** (@Regularization toolkit) Adding a penalty or constraint to a model so it prefers simpler solutions and generalizes better. L2 shrinks weights, L1 drives some to zero, and dropout is another form.
- **reinforcement learning** (@RL foundations) Learning what to do by interacting with an environment and maximizing reward. Unlike supervised learning, feedback is delayed, evaluative, and depends on your own actions.
- **relative position** (@Positional encoding lineage) Encoding the offset between two tokens instead of their absolute spots. It handles shifts better and leads naturally to RoPE and ALiBi.
- **ReLU** (@Activation lineage) max(0, x): the identity for positive inputs and zero otherwise. It is cheap, avoids saturation on the positive side, and can still "die" for negative inputs.
- **repetition penalty** (@Decoding strategies) Down-weighting tokens that already appeared, to break loops. It can also punish legitimate repetition like code or names.
- **reranker** (@Retrieval-augmented generation) A slower, more accurate model that reorders the top candidates from a retriever. Cross-encoders are the usual choice.
- **residual connection** (@Inside the block: residual stream) Adding a layer's output back to its input, so information and gradients have a direct path. It is what makes very deep networks trainable.
- **residual stream** (@Inside the block: residual stream) The running vector that each transformer layer reads from and writes into through residuals. Seeing it as a shared bus explains a lot of interpretability work.
- **ResNet** (@CNN lineage) A CNN with residual connections that made 100+ layer networks trainable. It is still the standard vision backbone baseline.
- **RetinaNet** (@One-stage lineage) A one-stage detector with focal loss, showing that one-stage models could match two-stage accuracy. It is the classic anchor-based baseline.
- **retraining trigger** (@Retraining Triggers) A rule or signal that says the model should be refreshed: drift, a metric drop, a schedule, or a data update. Retraining without one is either wasteful or late.
- **retrieval-augmented generation** (@Retrieval-augmented generation) Retrieving relevant passages and putting them in the prompt before generating. It gives the model knowledge it was not trained on and a source it can cite.
- **retriever** (@Retrieval-augmented generation) The component that finds relevant documents for a query, usually an embedding index or BM25. Its recall caps what the generator can possibly get right.
- **return** (@RL foundations) The total (often discounted) reward collected from a point onward. The agent's goal is to maximize expected return.
- **reward** (@RL foundations) The scalar feedback from the environment for an action. Designing it well is the central difficulty of applied RL.
- **reward model** (@Preference alignment lineage) A model trained to score responses the way humans prefer them. It stands in for human judgement during RL optimization, and inherits its biases.
- **reward shaping** (@RL foundations) Adding intermediate rewards to make learning easier. It can help a lot or quietly change what the agent optimizes, which is reward hacking's door.
- **RL agent** (@RL foundations) The learner that observes states, chooses actions and updates from rewards. In LLM RL it is usually the model itself, with a policy over tokens.
- **RLHF** (@Preference alignment lineage) Reinforcement learning from human feedback: train a reward model on human preferences, then optimize the policy against it (usually with PPO). It is what made chat models feel aligned.
- **RMSNorm** (@Normalization lineage) Dividing by the root mean square of the features, skipping the mean subtraction. It is cheaper than LayerNorm and used in LLaMA-family models.
- **RMSprop** (@Optimizer lineage) AdaGrad with a decaying average of squared gradients instead of a sum, which keeps effective learning rates alive. It was designed for non-stationary objectives.
- **RoBERTa** (@Encoder family) BERT trained better: more data, no next-sentence task, dynamic masking, bigger batches. It showed BERT was undertrained.
- **ROC curve** (@Classification metrics) True-positive rate versus false-positive rate as you sweep the decision threshold. It shows all trade-offs at once.
- **roofline model** (@GPU & memory fundamentals) A plot of achievable performance against arithmetic intensity, capped by either bandwidth or peak compute. It tells you which limit a kernel is hitting.
- **rotary position embedding** (@Positional encoding lineage) RoPE: rotating query and key vectors by an angle proportional to position, so their dot product depends on relative distance. It is the default in most modern LLMs.
- **ROUGE** (@Summarization) Recall-oriented n-gram and longest-common-subsequence overlap, for summaries. ROUGE-N and ROUGE-L are the usual variants.
- **RWKV** (@Linear attention and the recurrent revival) A sequence model mixing attention-like and recurrent mechanisms. Like RetNet, it aims for transformer quality with RNN-style inference.
## S

- **saliency map** (@Interpretability) A heatmap of which input pixels most affect a prediction, usually from gradients. Useful as a first look, easy to over-read.
- **sampling distribution** (@Sampling & sampling distributions) The distribution of a statistic (like a mean) over all possible samples. Its spread is the standard error.
- **sandbox** (@Safety & sandboxing) An isolated environment (container, VM, restricted filesystem) where agent actions cannot damage the host. Agents that execute code need one.
- **SARSA** (@RL foundations) On-policy temporal-difference learning that updates from the action actually taken next. It learns the value of the policy it follows, cautious or bold.
- **scalar** (@Vectors) A single number, with no shape. A scalar multiplies every element of an array in one step.
- **scaled dot-product attention** (@Self-attention from first principles) softmax(Q Kᵀ / √d) V. The 1/√d keeps the scores' variance from growing with dimension and saturating the softmax.
- **scaling laws** (@Scaling laws) Power-law relationships between loss and model size, data, and compute. They let you predict a bigger run and allocate a budget.
- **score-based model** (@Flows, energy) Learning the gradient of the log-density (the score) and sampling by following it. It is mathematically equivalent to diffusion under a different lens.
- **Segment Anything Model** (@Promptable foundation lineage) SAM: a large promptable segmentation model that takes points, boxes or masks and returns masks for anything. It made segmentation a general-purpose primitive.
- **self-attention** (@Self-attention from first principles) Attention where queries, keys and values all come from the same sequence, so each token can see the others. It is the main operation inside a transformer block.
- **self-consistency** (@Prompt-level reasoning lineage) Sampling several reasoning paths and taking the majority answer. It buys accuracy at k times the inference cost.
- **self-supervised learning** (@Self-supervised & representation learning) Building a supervised signal out of the data itself, such as predicting masked words or the next token. It is how most foundation models are pretrained.
- **semantic cache** (@Caching) Returning a previous answer when a new request is close enough in embedding space. It saves money on repeated questions, at the risk of answering a subtly different one.
- **semantic search** (@Multimodal search) Search by meaning using embeddings instead of keyword match. It is the user-facing name for dense retrieval.
- **semantic segmentation** (@Semantic segmentation) Labelling every pixel with a class, without separating instances. "All pixels that are road" is the output.
- **semi-supervised learning** (@Self-supervised & representation learning) Training with a small labelled set and a large unlabelled one, using the unlabelled data to shape the representation. Useful when labels are expensive.
- **SentencePiece** (@Tokenization lineage) A language-independent tokenizer that works on raw text with spaces treated as characters, used by T5 and LLaMA. It supports BPE and unigram models.
- **sentiment analysis** (@Text Classification) Classifying text as positive, negative or fine-grained opinion. The classic text-classification example.
- **seq2seq** (@Encoder-decoder with RNNs) An encoder that reads the source into a state and a decoder that generates the target from it. It made translation end-to-end trainable.
- **serverless** (@Cloud platforms) Running code on demand without managing servers. Convenient for spiky traffic, but cold starts and GPU scarcity hurt ML inference.
- **shadow deployment** (@Shadow mode) Running a new model on live traffic in parallel with the old one, without acting on its output. It measures real-world behaviour safely.
- **SHAP** (@Explainability) Shapley-value feature attributions, which fairly distribute a prediction among features. Exact computation is exponential, so implementations approximate.
- **shared memory** (@GPU & memory fundamentals) A small, fast, programmer-managed memory on each streaming multiprocessor. Tiling data into it is the key trick in fast matrix multiplies and FlashAttention.
- **short-term memory** (@Short-term) The conversation and scratchpad currently in context. It is fast but bounded by the context window.
- **sigmoid** (@Activation lineage) The function 1/(1+e⁻ˣ), squashing any number into (0, 1). It saturates at both ends, which is a main cause of vanishing gradients.
- **silhouette score** (@Evaluating clusters) For each point, compares its mean distance inside its cluster with the nearest other cluster. It summarizes cluster separation without labels.
- **SiLU** (@Activation lineage) x·sigmoid(x), also called Swish: a smooth, non-monotonic activation common in modern nets. SwiGLU uses it as a gated pair.
- **SimCLR** (@Self-supervised: contrastive) Contrastive learning where two augmented views of the same image are the positive pair and other batch images are negatives. It showed strong self-supervised image features need big batches and strong augmentation.
- **simulation** (@Simulation & digital twins) Training or testing in a synthetic environment. Cheap, safe and parallel, but only as faithful as the simulator.
- **singular value decomposition** (@SVD) Factoring any matrix as A = U Σ Vᵀ, with orthogonal U and V and nonnegative singular values in Σ. The singular values say how much each direction is stretched.
- **sinusoidal encoding** (@Positional encoding lineage) Fixed sine and cosine waves of different frequencies, the original transformer's position signal. It needs no training and generalizes in principle to longer inputs.
- **sliding window attention** (@Sparse attention lineage) Each token attends only to a fixed window around it, optionally stacked so the receptive field grows with depth. It is the backbone of many long-context designs.
- **SLO** (@Serving challenges) A service-level objective: a measurable target like "95% of requests under 300 ms". It turns "it feels slow" into something you can test.
- **SMOTE** (@Class imbalance) Synthesizing new minority examples by interpolating between a point and its nearest minority neighbours. A resampling alternative to duplicating rows.
- **softmax** (@softmax overflow) The function that turns a vector of scores into positive numbers that sum to 1, as `exp(x_i) / sum(exp(x))`. Subtract the max first so large scores do not overflow.
- **span corruption** (@Encoder-decoder family) Masking contiguous spans and asking the model to regenerate them, T5's pretraining task. It is harder than single-token masking and suits seq2seq.
- **sparse attention** (@Sparse attention lineage) Attending to only a subset of positions instead of all pairs, to cut the quadratic cost. The trick is choosing a pattern that keeps useful connections.
- **sparse retrieval** (@Retriever lineage) Retrieving with sparse term weights, as in BM25 or learned sparse models like SPLADE. It is interpretable and exact-match friendly.
- **sparsity** (@Pruning and sparsity) Having many zero weights, either structured (whole blocks) or unstructured (scattered). Only structured sparsity reliably translates into speed.
- **speculative decoding** (@Speculative decoding lineage) A small draft model proposes several tokens and the large model verifies them in one pass. It speeds up decoding when the draft is often right, without changing the output distribution.
- **speech recognition** (@Speech and audio) Turning audio into text (ASR). Modern systems are sequence-to-sequence over spectrograms, with Whisper the well-known open model.
- **stacking** (@Stacking & ensembles in production) Training a meta-model on the outputs of several base models. The base models' predictions become features, usually via cross-validation.
- **standardization** (@Outliers, scaling & skew) Rescaling a feature to zero mean and unit variance. It is what "normalize" usually means in classical ML.
- **state** (@RL foundations) Everything the agent needs to know about the current situation to act well. In LLM agents, state is the context plus the outside world.
- **state space model** (@Linear attention and the recurrent revival) A sequence model with a latent state updated linearly, inspired by control theory. SSMs like Mamba run in linear time and can be parallelized like convolutions.
- **stationarity** (@Time series statistics) A time series whose distribution does not shift over time (constant mean, variance, autocorrelation). Many classical models assume it, so you difference or detrend first.
- **statistical power** (@Power, effect size) The probability a test detects a real effect of a given size, equal to 1 minus the false-negative rate. Small samples usually have low power.
- **stemming** (@Text preprocessing) Crudely chopping words to a common root ("running" → "run"). It is fast and may produce non-words; lemmatization is the careful version.
- **stochastic gradient descent** (@Stochastic gradient descent) Updating parameters with the gradient estimated from a mini-batch instead of the full dataset. Noise is a cost, but it also helps escape sharp minima.
- **stopword** (@Text preprocessing) A very common word ("the", "and") often removed before classical NLP. Modern subword models keep them, since context matters.
- **streaming** (@How data moves) Processing data continuously as it arrives, versus batch. It is needed for fresh features and online decisions, and costs more operational complexity.
- **stride** (@strides) How many bytes or elements to skip when moving one step along an axis of an array. Strides let one data buffer serve as a view, a transpose or a broadcast without copying.
- **structured output** (@Structured output and tool calling) Constraining generation to a schema (JSON, grammar) so the result parses. It is enforced by the decoder or validated and retried.
- **superposition** (@Mechanistic interpretability) Representing more features than there are dimensions by nearly-orthogonal directions. It explains why single neurons are rarely one concept.
- **supervised fine-tuning** (@Supervised finetuning) Training on curated input-output pairs to teach format and instruction following. It is the first post-training step, and it can also specialize a model.
- **supervised learning** (@What ML is) Learning a mapping from inputs to labels using examples where the right answer is known. Classification and regression are its two main shapes.
- **support vector machine** (@Support vector machines) A classifier that finds the separating boundary with the largest margin, using only the points closest to it. Kernels let it draw nonlinear boundaries.
- **survival analysis** (@Survival analysis) Modelling time until an event when some observations are censored (the event has not happened yet). The hazard function and Kaplan-Meier curve are its basic tools.
- **SwiGLU** (@Activation lineage) A feed-forward block that multiplies a SiLU-activated branch by a linear gate, elementwise. It beats a plain ReLU MLP at the same compute in many LLMs.
- **synthetic data** (@Pretraining data) Data generated by models rather than collected from people. It is cheap and controllable, but risks model collapse and inherited errors if not mixed with real data.
- **system prompt** (@Prompting lineage) A high-priority instruction set prepended by the serving stack: role, rules, tools. Models are trained to weigh it above user turns.
## T

- **t-SNE** (@Dimensionality reduction) A nonlinear embedding that preserves local neighbourhoods for visualization. Distances between clusters are not meaningful, and it is slow on big data.
- **T5** (@Encoder-decoder family) A text-to-text encoder-decoder that casts every task as "input text → output text". It popularized span corruption pretraining.
- **tabular deep learning** (@Tabular deep learning) Neural nets for rows-and-columns data. Trees still usually win small tables; deep models shine with big data, embeddings or mixed modalities (as in TabPFN-style foundation models).
- **tanh** (@Activation lineage) The hyperbolic tangent, squashing to (−1, 1) with zero at the origin. Like sigmoid but zero-centered, so it trains somewhat better.
- **target encoding** (@Categorical encoding) Replacing a category with the average target for that category. Powerful and prone to leakage, so it must be computed inside cross-validation folds.
- **task decomposition** (@Planning and Decomposition) Splitting a big goal into smaller steps that can each be done or checked. It is what makes long tasks tractable and failures local.
- **Taylor series** (@From Taylor series to optimizers) Expressing a function as an infinite sum of its derivatives at a point. Truncating it gives local linear and quadratic approximations, which is where many optimizers come from.
- **teacher forcing** (@Encoder-decoder with RNNs) Feeding the true previous token when training a sequence model instead of its own prediction. It makes training stable but creates exposure bias at inference.
- **temperature** (@Decoding strategies) Dividing logits by T before sampling: T < 1 sharpens, T > 1 flattens. It trades coherence for variety without changing the ranking.
- **tensor** (@Tensors & devices) An n-dimensional array of numbers, generalizing scalars, vectors and matrices. Deep learning frameworks call their arrays tensors.
- **tensor core** (@GPU & memory fundamentals) Specialized GPU hardware that multiplies small matrices in one instruction, usually in mixed precision. It is where most of a modern model's FLOPs actually execute.
- **tensor parallelism** (@Parallelism lineage) Splitting individual layers' weight matrices across devices, so each holds a slice. It needs fast interconnects because every layer communicates.
- **test-time compute** (@Test-time compute) Compute spent at inference (longer chains, more samples, search) instead of training. It is the axis that reasoning models exploit.
- **text classification** (@Text Classification) Assigning a label to a whole document: spam, topic, intent. It moves from TF-IDF plus linear models to fine-tuned transformers.
- **text-to-image** (@Controllable text-to-image) Generating an image from a text prompt. CLIP-style text encoders plus diffusion or flow decoders are the standard stack.
- **text-to-speech** (@Speech and audio) Generating natural audio from text. Quality is judged by intelligibility and by whether prosody sounds human.
- **TF-IDF** (@Sparse counts) Weighting a word by its frequency in a document against how common it is across documents, so rare informative words count more. A classic sparse retrieval and text feature.
- **throughput** (@Running it in production) How much work a system finishes per unit time, such as tokens or requests per second. Batching raises it but can raise latency.
- **time series** (@Time series statistics) Data indexed by time, where order matters and nearby points are correlated. Forecasting splits into trend, seasonality, cycles and noise.
- **time to first token** (@Running it in production) The delay before the first output token, dominated by prefill and queueing. It is what makes a chat feel fast or slow.
- **token** (@Tokenization lineage) The unit a language model reads and writes: a word, subword, character or byte. Everything about cost and context length is counted in tokens.
- **tokenization** (@Tokenization lineage) Splitting text into tokens from a fixed vocabulary. It decides what the model can see easily and what it must compose from pieces.
- **tokens per second** (@Running it in production) The decode rate, or the total rate across a batch. Always ask which one a benchmark means.
- **tool calling** (@Structured output and tool calling) Letting the model emit a structured request to an external function, whose result is fed back in. The model never runs the tool itself.
- **tool schema** (@Function Calling Basics) The JSON description of a tool's name, purpose and arguments that the model reads. Clear schemas and error messages matter as much as the model.
- **tool use** (@Tool Use) Letting the model call outside code: search, calculators, APIs, file systems, other models. It turns a text predictor into something that can act and fetch facts.
- **top-k sampling** (@Decoding strategies) Sampling only from the k most likely tokens. It cuts the tail of nonsense but keeps a fixed budget even when the model is confident.
- **torch.compile** (@Performance & memory) PyTorch's compiler that captures graphs and optimizes/fuses kernels. It usually speeds up training and inference with one line.
- **train/validation/test split** (@Splitting the data) Hold out data for tuning (validation) and for a final honest estimate (test). Touch the test set once, at the end, or it stops being honest.
- **training-serving skew** (@Feature stores) When features at inference differ from features at training, because of different code, timing or data. It silently destroys model performance.
- **trajectory** (@Evaluation & observability) The full record of an agent run: prompts, tool calls, observations and outputs. It is the unit you debug and evaluate.
- **transfer learning** (@Transfer learning) Reusing a model trained on one task as the starting point for another. It is the reason fine-tuning a pretrained model beats training from scratch.
- **transformer block** (@Inside the block: residual stream) Attention plus feed-forward, each wrapped in a residual connection and normalization. Stack N of them and you have a transformer.
- **transpose** (@Matrices as transformations) Flipping a matrix over its diagonal, so row i becomes column i. Shapes swap from (m, n) to (n, m).
- **triplet loss** (@Representation losses) Training on (anchor, positive, negative) so the anchor is closer to the positive than to the negative by a margin. It is the classic metric-learning loss.
- **Triton** (@Performance & memory) A Python-like language for writing GPU kernels that compiles to efficient code. Much of modern attention and quantization work is written in it.
## U

- **U-Net** (@Dense-prediction lineage) An encoder-decoder with skip connections that combine deep semantics with fine detail. It is the default for segmentation, especially in medical imaging.
- **UMAP** (@Dimensionality reduction) A faster nonlinear embedding built on a topological view of neighbourhoods. It tends to keep both local and some global structure better than t-SNE.
- **underfitting** (@Bias–variance tradeoff) A model too simple or too poorly trained to capture the real pattern, so it is bad on both training and new data. It has high bias.
- **universal approximation theorem** (@The Universal Approximation Theorem) A wide enough one-hidden-layer network can approximate any continuous function on a compact set. It promises existence, not that training finds it or that it generalizes.
- **unsupervised learning** (@Clustering foundations) Finding structure in data with no labels: clusters, low-dimensional directions, anomalies. It is judged by whether the structure is useful, not by accuracy.
## V

- **value function** (@RL foundations) The expected return from a state (V) or from a state-action pair (Q) under a policy. It is what lets an agent evaluate before acting.
- **vanishing gradient** (@Vanishing & exploding gradients) Gradients shrinking toward zero as they flow through many layers, so early layers stop learning. Saturating activations and poor initialization cause it; residual connections and normalization fix it.
- **variance** (@Expectation, variance & covariance) The expected squared deviation from the mean, E[(X − E[X])²]. It measures spread, and its square root is the standard deviation.
- **variational autoencoder** (@Autoencoders → VAEs) An autoencoder whose bottleneck is a probability distribution, trained by maximizing the ELBO. It can generate, but its samples are often blurry.
- **variational inference** (@Optimization path: variational inference) Approximating a hard posterior with a simpler, tunable family by maximizing a lower bound on the evidence (the ELBO). It turns inference into optimization.
- **vector** (@Vectors) An ordered list of numbers, drawn as an arrow with a length and a direction. In ML it usually means one row of features or one token's representation.
- **vector database** (@Vector database motivation) A store plus an index for nearest-neighbour search over embeddings, with metadata filtering. Milvus, FAISS, pgvector and Qdrant are examples.
- **VGG** (@CNN lineage) A plain, deep CNN made of repeated 3×3 convolutions. Simple and expensive, it showed that depth with small kernels works.
- **video understanding** (@Video understanding) Extending image models over time: action recognition, temporal localization, video QA. The hard part is representing time without exploding compute.
- **vision transformer** (@Transformers enter vision) A transformer over image patches instead of pixels. It needs more data or stronger augmentation than a CNN, but scales better.
- **vision-language model** (@Multimodal) A model that connects images and text, usually an image encoder feeding an LLM. It can describe, answer and reason about pictures.
- **vLLM** (@dive:vllm) A high-throughput open-source LLM serving engine built around PagedAttention and continuous batching.
- **vocabulary** (@Tokenization lineage) The fixed set of tokens a model knows, usually 32k to 200k entries. Unknown text must be decomposed into pieces from it.
- **VRAM** (@GPU & memory fundamentals) The GPU's own memory, holding weights, activations, gradients, optimizer state and the KV cache. Running out of it is the usual reason a model will not fit.
## W

- **warmup** (@Learning-rate schedules) Gradually raising the learning rate over the first steps, so early noisy gradients do not wreck the weights. Standard for transformers.
- **warp** (@GPU & memory fundamentals) A group of 32 threads that execute together on a GPU. Divergence within a warp makes both branches run.
- **weight decay** (@Regularization) Shrinking weights toward zero a little each step, the practical form of L2 regularization. AdamW applies it separately from the adaptive update.
- **weight initialization** (@Weight initialization) The starting distribution of weights, chosen to keep activations and gradients at a sane scale. All zeros would make every neuron identical.
- **Weights & Biases** (@Experiment tracking) A hosted experiment-tracking and visualization service, popular for dashboards and sweeps.
- **Whisper** (@Speech and audio) OpenAI's open speech model, trained on a huge multilingual, multitask audio set. It does transcription and translation in one seq2seq model.
- **word embedding** (@Word embeddings) A static vector per word learned from co-occurrence, as in word2vec or GloVe. It cannot distinguish a word's different senses.
- **word2vec** (@Word embeddings) Training word vectors by predicting a word from its neighbours (CBOW) or neighbours from a word (skip-gram). The famous result: king − man + woman ≈ queen.
- **WordPiece** (@Tokenization lineage) A subword tokenizer that merges pieces by likelihood gain, used by BERT. It marks continuation pieces with `##`.
- **world model** (@Beyond images) A learned model of an environment's dynamics that can predict what happens next. It is used for planning, imagination in RL, and generative video.
## X

- **xLSTM** (@The gated lineage) A modernized LSTM family with exponential gating and a matrix-memory variant. It is one attempt to bring recurrent models back for long sequences.
## Y

- **YOLO** (@One-stage lineage) You Only Look Once: predict boxes and classes in a single pass over the image. It made detection real-time.
## Z

- **ZeRO** (@Parallelism lineage) Sharding optimizer states, gradients and then parameters across data-parallel ranks instead of replicating them. Stages 1-3 shard progressively more.
## 0-9

- **3D vision** (@3D vision) Tasks on depth, point clouds, meshes and multi-view images: reconstruction, detection, pose. Representations differ a lot from 2D grids.
