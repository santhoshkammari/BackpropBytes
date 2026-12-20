# Embodied AI

Embodied AI is artificial intelligence that learns and acts through a body. Instead of only reading a dataset, an embodied agent observes a scene, chooses actions, and sees the consequences of those actions. The loop closes: the policy changes the world, the changed world produces the next observation, and the next observation trains the policy. Robotics is the hard version of this loop because the world is noisy, continuous, expensive to interact with, and unforgiving of errors. This note follows the whole stack: why embodiment matters, how the robot learning loop works, how simulation and sim-to-real transfer make practice cheap, how behavior cloning and vision-language-action (VLA) policies turn data into skills, and where the field stands.

---

## 1. Embodied AI Motivation

### 1.1 Intelligence that has to act

Most of modern machine learning is trained on artifacts of human behavior: text, images, video, audio. An embodied agent instead has to choose actions that change its own future observations. That difference changes the learning problem in three ways.

- **The data distribution depends on the policy.** A robot sees the states its own actions create. A policy trained on expert states is evaluated on states the expert never visited. This is the distribution-shift problem that makes imitation learning brittle.
- **Perception is active.** A camera view is not a fact to be classified; it is evidence gathered by moving. The agent can change what it sees by moving its head, its arm, or its body. This is why embodied benchmarks go beyond static images.
- **The world supplies the labels.** A grasp either holds or drops. A cup either pours or spills. Physical outcomes are a supervision signal that no human had to annotate, but they arrive slowly and only through interaction.

The "A Call for Embodied AI" position paper argues that scaling passive data alone leaves a gap: models can describe action but cannot ground it in consequences, and embodied learning is the natural way to close that gap ([2402.03824](https://arxiv.org/abs/2402.03824)). Surveys of the field make the same point from the engineering side, organizing the area around simulators, tasks, and the transfer problem between them ([1904.01201](https://arxiv.org/abs/1904.01201), [2407.06886](https://arxiv.org/abs/2407.06886), [2505.01458](https://arxiv.org/abs/2505.01458), [2509.20021](https://arxiv.org/abs/2509.20021)).

### 1.2 Why robots make it concrete

A robot brings constraints that pure software agents do not have:

- **Real time.** Control runs at 3 Hz to 1000 Hz depending on the task. A 55B-parameter VLA runs at 1 to 3 Hz while a 5B variant runs at around 5 Hz ([2307.15818](https://arxiv.org/abs/2307.15818)).
- **Safety.** A wrong action can break the robot or hurt a person. The policy needs a safe envelope, not just a high average reward.
- **Cost of data.** A teleoperated hour is expensive. Datasets are measured in hours, not tokens: π0 was pre-trained on over 10,000 hours of robot data ([2410.24164](https://arxiv.org/abs/2410.24164)).
- **Hardware diversity.** Every robot has different kinematics, cameras, grippers and control rates. Open X-Embodiment pooled data from 22 embodiments ([2310.08864](https://arxiv.org/abs/2310.08864)).

The central bet of the field is that scale plus cross-embodiment data will do for robot policies what scale did for language models. The rest of this note is about the machinery that makes that bet testable.

---

## 2. Robot Learning Loop

### 2.1 The loop

A robot learning system is a loop, not a model:

1. **Collect data.** Teleoperation, human demonstrations, scripted motion, or autonomous practice. Each episode is a sequence of observations, actions, and outcomes.
2. **Train a policy.** Imitation (behavior cloning), reinforcement learning, or a mix. The policy maps observations to actions, often with a language instruction.
3. **Evaluate in the real world.** Closed-loop success rate, not offline loss, is the number that matters.
4. **Analyze failures.** Which objects, which positions, which stages break?
5. **Collect targeted data or change the environment.** New demonstrations, corrective interventions, harder randomizations, or a better simulator.
6. **Repeat.**

The loop is the unit of progress. A model is only one component of it.

### 2.2 Data scale in the real world

The history of the field is a history of data scale:

- **Grasping.** Levine et al. collected over 800,000 grasp attempts over two months using between 6 and 14 robotic manipulators, then trained a CNN to predict grasp success from monocular images ([1603.02199](https://arxiv.org/abs/1603.02199)).
- **Multi-task manipulation.** RT-1 used a fleet of 13 robots gathered over 17 months: about 130k episodes and over 700 tasks, evaluated in 3000 real-world trials ([2212.06817](https://arxiv.org/abs/2212.06817)).
- **Cross-embodiment.** Open X-Embodiment pooled 60 existing datasets from 34 labs into 1M+ trajectories from 22 robot embodiments, covering 527 skills and 160,266 tasks ([2310.08864](https://arxiv.org/abs/2310.08864)).
- **Generalist policies.** OpenVLA trained on 970k robot episodes ([2406.09246](https://arxiv.org/abs/2406.09246)); Octo on 800k trajectories ([2405.12213](https://arxiv.org/abs/2405.12213)); π0 on over 10,000 hours from 7 robot configurations and 68 tasks ([2410.24164](https://arxiv.org/abs/2410.24164)).

Each jump in data scale needed a jump in infrastructure: fleets of robots, standardized formats, and cheap simulation.

### 2.3 Why imitation alone breaks: compounding error

Behavior cloning treats the problem as supervised learning: minimize the loss on expert state-action pairs. The failure is distribution shift. A small error moves the robot into a state the expert never visited, where the learned policy has no good answer, so the next error is larger.

The classic analysis makes this precise ([1011.0686](https://arxiv.org/abs/1011.0686)). With cost bounded in [0, 1], T-step horizon, and a training loss ε under the expert's state distribution, the behavior-cloned policy π has cost

```
J(π) ≤ J(π*) + T² ε        (Theorem 2.1, no interactive data)
```

The quadratic dependence on horizon is the killer: a per-step error of 1% over 100 steps is not 1% worse, it is up to 100x worse in the bound. DAgger fixes it by collecting data under the learner's own distribution and asking the expert for labels there. With an online no-regret learner the bound becomes

```
J(π) ≤ J(π*) + u T ε       (Theorem 2.2, online imitation)
```

and a no-regret algorithm guarantees the average policy converges to a good one (Theorem 3.1). This is why corrective interventions and on-policy data matter in every serious robot learning stack.

### 2.4 Evaluation

A robot result is only as good as its evaluation. Good practice: many trials per task, randomized object poses, held-out scenes, reported success rates with confidence intervals, and failure videos. A common trap is evaluating on the same objects and positions used for training and calling it generalization. The cross-embodiment paper addresses this explicitly by testing positive transfer across robots and tasks ([2310.08864](https://arxiv.org/abs/2310.08864)).

---

## 3. Simulation for Robotics

### 3.1 What a simulator gives you

A simulator provides: unlimited resets, ground-truth state, cheap parallelism, no hardware wear, no human safety risk, and controllable variations. It is the gym for the policy. The price is the **reality gap**: the simulator is not the world. Gaps come from physics (contact, friction, deformation), actuation (motor dynamics, latency), sensing (noise, calibration), and rendering (lighting, textures, camera response).

### 3.2 MuJoCo

MuJoCo (Multi-Joint dynamics with Contact) is the workhorse physics engine for robotics, biomechanics, graphics, and reinforcement learning ([Todorov, Erez & Tassa, IROS 2012](https://mujoco.org); [MuJoCo docs](https://mujoco.readthedocs.io/en/stable/overview.html)). Its design choices:

- **Generalized coordinates** for articulated structures, with fast recursive dynamics.
- **Soft contact model.** Contacts and constraints are solved as an optimization problem. The docs describe the model as convex: it drops the strict complementarity constraint at the heart of the LCP formulation, which makes frictionless contact equivalent to a convex problem and gives smoother, more stable simulation.
- **Model-based control support**, including the Jacobians and derivatives that model-predictive control needs.

MuJoCo was developed by Roboti LLC, acquired by Google DeepMind in October 2021, and open-sourced in May 2022. It powers robosuite and many locomotion benchmarks. The classic engine runs on CPU, fast for single environments; GPU ports (MuJoCo XLA, MuJoCo Warp) now exist, while Isaac Gym remains the mature path to thousands of parallel worlds.

### 3.3 Isaac Gym and Isaac Lab

Isaac Gym runs both physics and policy training on the GPU, passing data directly from physics buffers to PyTorch tensors without CPU round trips. The paper reports 2 to 3 orders of magnitude improvement over conventional RL setups that simulate on CPU and train on GPU ([2108.10470](https://arxiv.org/abs/2108.10470)). Isaac Lab (originally Orbit) is the unified framework built on top of it for interactive robot learning environments ([2301.04195](https://arxiv.org/abs/2301.04195)).

The consequence is visible in "Learning to Walk in Minutes": with thousands of simulated robots in parallel on one workstation GPU, ANYmal policies train for flat terrain in under four minutes and uneven terrain in twenty minutes ([2109.11978](https://arxiv.org/abs/2109.11978)). That is a speedup of multiple orders of magnitude over prior work, and it changes the workflow from "one experiment per day" to "many experiments per hour".

### 3.4 Habitat

Habitat targets embodied AI in photorealistic 3D indoor scenes rather than articulated robot dynamics ([1904.01201](https://arxiv.org/abs/1904.01201)). Its simulator renders a Matterport3D scene at several thousand frames per second single-threaded and over 10,000 fps multi-process on a single GPU. It is the standard for navigation, rearrangement, and embodied question answering: tasks where the agent is a camera-and-body in a house rather than a manipulator.

### 3.5 SAPIEN

SAPIEN focuses on articulated objects: doors, drawers, laptops, with part-level mobility annotations ([2003.08515](https://arxiv.org/abs/2003.08515)). It supplies physically realistic simulation, a large set of articulated objects, and transfer to real robots, which is exactly what manipulation research needs when the object itself has moving parts.

### 3.6 robosuite and ManiSkill

- **robosuite** is a modular simulation framework and benchmark for robot learning built on MuJoCo ([2009.12293](https://arxiv.org/abs/2009.12293)). It provides standardized robots, controllers, and task environments, so results can be compared.
- **ManiSkill** is a manipulation benchmark with large-scale demonstrations: about 36,000 successful trajectories and about 1.5M point-cloud/RGB-D frames, built on SAPIEN with 3D assets that have intra-class variation ([2107.14483](https://arxiv.org/abs/2107.14483)).

### 3.7 Rendering versus physics

Two different gaps need two different fixes. Rendering is a data problem: photorealistic assets, ray tracing, and randomized textures. Physics is an identification problem: measure the real robot and match the simulator. Domain randomization attacks both by turning the gap into variation. System identification attacks physics by estimating its parameters. The next two sections cover them.

---

## 4. Domain Randomization

### 4.1 The idea

If the simulator's parameters are uncertain, sample them. Train on a distribution of environments instead of one. The real world then looks like one more sample from the training distribution, so the policy does not need to know which world it is in.

Formally, let φ be the unknown environment parameters (masses, friction, lighting, textures, camera pose) and let the simulator define a distribution p(φ). Domain randomization optimizes

```
max_π  E_{φ ~ p(φ)} [ J(π; φ) ]
```

instead of `max_π J(π; φ_real)`. The policy sees many worlds, and the hope is that `φ_real` is inside the support.

### 4.2 Visual randomization

The original demonstration randomized rendering: textures, lighting, camera position, object position, and added non-realistic textures. A detector trained only on simulated images with random textures localized objects in the real world to 1.5 cm accuracy and was robust to distractors and partial occlusion ([1703.06907](https://arxiv.org/abs/1703.06907)). The insight is that random textures force the network to use shape and geometry instead of memorized appearance.

### 4.3 Dynamics randomization

The same trick applies to physics. Peng et al. randomized dynamics parameters such as mass, friction, damping and motor strength when training a sim-to-real control policy ([1710.06537](https://arxiv.org/abs/1710.06537)). OpenAI's dexterous in-hand manipulation work combined large-scale simulation with randomization to transfer a hand policy to a physical Shadow hand ([1808.00177](https://arxiv.org/abs/1808.00177)). The policy learns to be robust rather than to exploit the exact simulated parameters.

### 4.4 Automatic domain randomization (ADR)

Fixed randomization ranges require hand tuning: too narrow and the real world falls outside, too wide and learning is too hard. ADR grows the ranges automatically from a curriculum ([1910.07113](https://arxiv.org/abs/1910.07113)).

The mechanism in the Rubik's cube paper:

- Each environment parameter has a distribution, factorized so each dimension is independent.
- Environments are sampled from the **boundary** of the distribution, not just the center, so the hardest parameter values get most of the training signal.
- Performance is compared against thresholds `t_H` and `t_L`. If the policy performs above `t_H` on the boundary, the range for that parameter expands. If below `t_L`, it shrinks.
- The result is a distribution that tracks the frontier of what the policy can currently handle, growing as the policy improves.

Trained with ADR, the Rubik's cube policy and vision state estimator transferred from simulation to a real hand, a task of unprecedented manipulation complexity at the time ([1910.07113](https://arxiv.org/abs/1910.07113)). The paper also reports emergent meta-learning at test time in memory-augmented policies: the policy adapts within an episode as it infers the environment.

### 4.5 Theory

Domain randomization is not free. A too-wide distribution can make the policy conservative and slow. A too-narrow one leaves the real world out of support. "Understanding Domain Randomization" proves sharp bounds on the sim-to-real gap for MDPs with tunable parameters, showing that transfer can succeed under mild conditions without any real-world training samples, and highlighting the importance of **memory** (history-dependent policies) for good bounds ([2110.03239](https://arxiv.org/abs/2110.03239)). That theoretical point matches practice: adaptation modules that infer the environment from history (Section 5) work well precisely because they remember.

### 4.6 Practical notes

- Randomize what you cannot measure; identify what you can. Randomization is a substitute for knowledge, not a replacement for it.
- Randomize the residual, not everything. If system identification says the arm's mass is 2.1 kg, randomize 1.9 to 2.3 kg rather than 0 to 10 kg.
- Curriculum matters. ADR is one automatic curriculum; simpler schedules (expand every N iterations) often suffice.
- Check the support. Plot the real parameter estimates against the training ranges.

---

## 5. System Identification

### 5.1 The idea

System identification (sysID) estimates the parameters of the real system so the simulator matches it: masses, inertias, joint friction, damping, motor torque constants, latency, sensor delays, and the actuator's closed-loop response. If the simulator is calibrated, you can train with less randomization and get a policy that is both robust and precise.

The classical pipeline: excite the system with a trajectory, record inputs and outputs, fit a model (least squares, maximum likelihood, or a neural network), validate on held-out trajectories.

### 5.2 Actuator modeling: Hwangbo et al.

Legged robots are dominated by their actuators. Hwangbo et al. trained ANYmal in simulation and transferred with a **neural network actuator model trained on real robot data**, and compared it against two baselines: an ideal actuator (infinite bandwidth, zero latency) and an analytical model of the actual controller ([1901.08652](https://arxiv.org/abs/1901.08652)). The learned actuator net captured effects the analytical model missed, such as torque limits, latency and nonlinear response, and the resulting policies transferred better. The lesson: identify the part of the sim that dominates the gap. For a legged robot, that is the actuator, not the rigid-body dynamics.

### 5.3 SysID plus randomization: Tan et al.

For the Minitaur quadruped, Tan et al. improved the simulator with system identification, developed an accurate actuator model, simulated latency, randomized physical parameters, added perturbations, and designed a compact observation space ([1804.10332](https://arxiv.org/abs/1804.10332)). It is the canonical combination: identify the big terms, randomize the residual uncertainty, and design observations the real robot can actually compute.

### 5.4 Online adaptation: RMA

Rapid Motor Adaptation (RMA) splits the problem into a base policy and an adaptation module ([2107.04034](https://arxiv.org/abs/2107.04034)):

- In simulation, an environment-factor encoder sees privileged information (terrain height, friction, payload, center of mass, motor strength) and produces a latent `z`.
- The base policy π(a | x, z) is trained with RL using that latent.
- The adaptation module μ(z | history) is trained by supervised regression to recover `z` from a 50-step history of observations and actions, which the real robot has.
- At deployment the adaptation module runs at 10 Hz and the policy at 100 Hz.

The whole system is trained in simulation with no reference trajectories or real-world data. The adaptation module makes the policy robust in fractions of a second to novel terrain and payloads. The design is a general pattern: **privileged learning in sim, student distillation for deployment**.

### 5.5 Other sysID flavors

- **TuneNet** performs one-shot residual tuning: it adjusts simulator parameters so the simulated trajectory matches a short real trajectory ([1907.11200](https://arxiv.org/abs/1907.11200)).
- **DROPO** does offline domain randomization: it estimates a distribution over simulator parameters from an offline dataset, rather than hand-picking ranges ([2201.08434](https://arxiv.org/abs/2201.08434)).
- **Differentiable simulation** would make identification end-to-end, but contact discontinuities are the obstacle; MuJoCo's convex soft contact is one reason it remains the practical choice.

### 5.6 What to identify

In rough order of impact for manipulators and legged robots:

1. Actuator response (command to torque to motion), including latency.
2. Contact friction and restitution.
3. Mass and inertia of links and payloads.
4. Sensor noise, bias and calibration.
5. Camera extrinsics and intrinsics.

Everything else is usually a smaller term than these five.

---

## 6. Sim-to-Real Pipeline

### 6.1 The canonical recipe

1. **Model the robot and scene** in a simulator.
2. **Identify** the dominant real parameters (Section 5).
3. **Randomize** the residual uncertainty (Section 4), including visual randomization if the policy sees pixels.
4. **Train** with RL (often massively parallel) or imitation, usually with a curriculum.
5. **Distill or adapt** for deployment: teacher-student, adaptation module, or history-dependent policy.
6. **Validate** across held-out parameter settings, not just the nominal one.
7. **Deploy** with a safety envelope and measure success.
8. **Feed failures back** into identification, randomization, or real data.

### 6.2 Taxonomy

The survey of sim-to-real transfer in deep RL for robotics groups methods into domain randomization, domain adaptation, imitation learning, meta-learning and knowledge distillation ([2009.13303](https://arxiv.org/abs/2009.13303)). Newer surveys update the picture with foundation models ([2502.13187](https://arxiv.org/abs/2502.13187)), navigation and manipulation with physics simulators ([2505.01458](https://arxiv.org/abs/2505.01458)), and an explicit treatment of the reality gap ([2510.20808](https://arxiv.org/abs/2510.20808)).

The categories are complementary, not exclusive. A modern pipeline often uses all of them: DR for robustness, sysID for accuracy, distillation for real-time inference, and real data for the final correction.

### 6.3 Sim-and-real co-training

Pure sim-to-real is not the only option. If you have some real data, train on both. π0.5 combines simulation and real robot data with web data; Gemini Robotics fine-tunes a generalist VLA on small real datasets; Open X-Embodiment mixes robots. The modern rule is: simulation for breadth and safety, real data for the final distribution, and a shared representation to let them help each other.

### 6.4 Failure modes

- **Over-randomization.** The policy becomes slow and conservative because it never sees the nominal world.
- **Wrong randomization.** You randomize a parameter that is not the problem and miss the one that is.
- **Unmodeled latency.** A 20 ms delay is huge at 100 Hz and often ignored.
- **Visual gap.** A policy that relies on a simulator artifact (perfect segmentation, no shadows) fails instantly.
- **Evaluation leakage.** Testing on the same distribution used for tuning hides the gap.
- **Distribution mismatch in resets.** The simulator's initial states are cleaner than the real world's.

### 6.5 Measuring transfer

Useful metrics: success rate in sim under nominal and perturbed parameters, success rate on hardware, and the **gap** between them. Track the worst-case parameter setting, not just the mean. If the real robot's estimated parameters fall outside the sim distribution, the policy is being tested out of support.

---

## 7. Behavior Cloning Models

### 7.1 The baseline

Behavior cloning (BC) learns π(a | o) by maximum likelihood or regression on demonstrations:

```
L(θ) = - E_{(o, a) ~ D} [ log π_θ(a | o) ]
```

It is simple, stable, and needs no reward function. Its weakness is compounding error (Section 2.3) and its tendency to average conflicting actions when the demonstrations are multimodal.

### 7.2 Action chunking: ACT

ALOHA/ACT introduced action chunking: predict a sequence of future actions instead of one, with a transformer over multiple camera views and joint states ([2304.13705](https://arxiv.org/abs/2304.13705)). Chunking reduces the effective horizon and smooths the policy. With a low-cost bimanual rig, four cameras and only 10 minutes (50) of demonstrations, ACT solved 6 real tasks such as opening a translucent condiment cup and slotting a battery at 80-90% success. The paper is also a hardware paper: the point is that good data collection hardware plus a simple algorithm beats complicated pipelines.

### 7.3 Diffusion policy

Diffusion Policy models the action distribution with a denoising diffusion process, which handles multimodality and high-dimensional action sequences ([2303.04137](https://arxiv.org/abs/2303.04137)). It learns the score of the action distribution and samples actions by iterative denoising. Across 4 benchmarks it improves on prior state of the art with an average improvement of 46.9%. The key idea: when two demonstrations disagree (grab left vs right), a regression model averages them into a bad middle; a generative model can represent both modes.

Implicit behavioral cloning ([2109.00137](https://arxiv.org/abs/2109.00137)) makes the same point with an energy-based formulation: model the action implicitly and choose the action by optimization.

### 7.4 Generalist BC: Octo and OpenVLA

- **Octo** is an open-source generalist policy pretrained on 800k trajectories from Open X-Embodiment, with 27M and 93M parameter checkpoints, flexible task and observation definitions, and fine-tuning to new robots ([2405.12213](https://arxiv.org/abs/2405.12213)).
- **OpenVLA** is a 7B VLA built by fine-tuning a Llama 2 backbone with a fused DINOv2 and SigLIP vision encoder on 970k robot episodes ([2406.09246](https://arxiv.org/abs/2406.09246)). It reports a 16.5% absolute improvement in success over RT-2-X (55B) across 29 tasks, a striking data-and-architecture result: a 7B open model beating a 55B closed one on that evaluation.

### 7.5 What changed

The progression from a small CNN policy to a 7B transformer is not just scale. Action representation changed (discrete tokens, chunks, diffusion, flow), data changed (single robot to 22 embodiments), and evaluation changed (single task to task suites). But the core objective is still supervised learning on demonstrations, with all the distribution-shift caveats that implies.

---

## 8. VLA Policies

A vision-language-action model takes images and a language instruction and outputs actions. It inherits semantic knowledge from internet-scale pretraining and grounds it in robot data. Two milestones frame the idea.

### 8.1 RT-2 (2023)

RT-2 ([2307.15818](https://arxiv.org/abs/2307.15818)) made actions into text tokens. A robot action (end-effector deltas, gripper, and so on) is discretized and written as a short string, so a vision-language model can be trained on demonstrations and web data with the same next-token objective:

```
"pick up the can" + image  ->  "1 128 91 240 255"
```

The models: RT-2-PaLI-X at 55B parameters, a 5B variant, and RT-2-PaLM-E at 12B. The 55B model runs at 1 to 3 Hz and the 5B at around 5 Hz during evaluation. Over 6k robotic evaluations showed generalization to unseen objects and emergent semantic reasoning: the VLM's knowledge transfers to the robot because actions share the same token space as words. Co-fine-tuning on web and robot data was crucial; robot-only training lost the semantic generalization.

RT-2's lesson: **action tokenization lets robot learning borrow the VLM stack unchanged**. Its limit: discrete tokens are coarse, and high-frequency dexterous control needs something better.

### 8.2 π0 (2024)

π0 ([2410.24164](https://arxiv.org/abs/2410.24164)) keeps a pretrained VLM but adds a separate **action expert** that outputs continuous actions with **flow matching**, a variant of diffusion:

- The model is 3.3B parameters: 3B VLM plus a 300M action expert initialized from scratch.
- Actions are predicted as chunks of H = 50 steps via flow matching, which models a continuous action distribution with a learned velocity field.
- Control runs at up to 50 Hz, fast enough for dexterous tasks such as laundry folding.
- Pretraining used over 10,000 hours of robot data from 7 robot configurations and 68 tasks.
- After fine-tuning, it performs multi-stage tasks: laundry folding, clearing a table, putting dishes in a microwave, stacking eggs, assembling a box.

π0's lesson: **the VLM provides semantics, the action expert provides precision, and flow matching provides multimodality at control rate**. This is the architecture pattern most 2025 VLAs follow.

### 8.3 π0.5 (2025)

π0.5 ([2504.16054](https://arxiv.org/abs/2504.16054)) pushes the same family to open-world generalization. It co-trains on heterogeneous data: robot trajectories from many environments, web data, and high-level subtask prediction, with a hierarchical behavior (high-level subtasks, low-level actions, verbal instructions). The result: a mobile manipulator cleans kitchens and bedrooms in homes that were not in the training data, performing multi-stage behaviors lasting 10 to 15 minutes. The lesson: **breadth of data, including web and high-level supervision, buys generalization that robot-only data cannot.**

### 8.4 The 2025 wave

- **Gemini Robotics** ([2503.20020](https://arxiv.org/abs/2503.20020)) is a VLA built on Gemini 2.0, robust to object variation and open-vocabulary instructions, able to adapt to novel embodiments (bi-arm, high-DoF) and learn new short-horizon tasks from as few as 100 demonstrations.
- **GR00T N1** ([2503.14734](https://arxiv.org/abs/2503.14734)) is an open foundation model for humanoid robots with a dual-system design: a vision-language module (System 2) runs at 10 Hz to interpret the scene, and a diffusion transformer (System 1) generates motor actions in real time. It is trained on real robot trajectories, human videos, and synthetic data.

### 8.5 Design axes

| Axis | Options | Trade-off |
| --- | --- | --- |
| Action representation | discrete tokens, regression, diffusion, flow matching | tokens borrow the LLM stack but are coarse; flow gives precise multimodal chunks |
| Backbone | from-scratch transformer, VLM pretrained | VLM gives semantics and generalization; robot-only data gives precision |
| Control rate | 1-3 Hz (huge model) to 50 Hz (action expert) | latency vs semantic depth |
| Data | robot-only, cross-embodiment, web + robot co-training | breadth vs domain match |
| Hierarchy | flat policy vs high-level subtask + low-level action | long-horizon coherence vs simplicity |

---

## 9. What to Keep

- Embodied AI closes the loop through a body. The distribution shift that makes imitation hard is structural, not a bug.
- The robot learning loop is the unit: collect, train, evaluate, analyze, recollect.
- Simulation is the gym: MuJoCo for accurate articulated dynamics on CPU, Isaac Gym/Isaac Lab for massive GPU parallelism, Habitat for photorealistic embodied scenes, SAPIEN for articulated objects, robosuite and ManiSkill for standardized manipulation benchmarks.
- Domain randomization turns the reality gap into variation; automatic domain randomization grows the ranges with a curriculum; theory says memory-dependent policies are what make it work.
- System identification calibrates what you can measure, especially actuators and latency, and online adaptation handles what you cannot.
- The sim-to-real pipeline is identify, randomize, train, distill, validate, deploy, feedback.
- Behavior cloning is the simple baseline: action chunking, diffusion and flow matching fix multimodality, and generalist models (Octo, OpenVLA) scale it across embodiments.
- VLAs (RT-2 2023, π0 2024, π0.5 2025) unify vision, language and action: tokens for semantics, action experts for control rate, co-training for open-world generalization.

---

## Sources

Primary papers and docs used above:

- [1603.02199](https://arxiv.org/abs/1603.02199) Levine et al., Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection
- [1703.06907](https://arxiv.org/abs/1703.06907) Tobin et al., Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World
- [1710.06537](https://arxiv.org/abs/1710.06537) Peng et al., Sim-to-Real Transfer of Robotic Control with Dynamics Randomization
- [1804.10332](https://arxiv.org/abs/1804.10332) Tan et al., Sim-to-Real: Learning Agile Locomotion for Quadruped Robots
- [1808.00177](https://arxiv.org/abs/1808.00177) OpenAI, Learning Dexterous In-Hand Manipulation
- [1901.08652](https://arxiv.org/abs/1901.08652) Hwangbo et al., Learning agile and dynamic motor skills for legged robots
- [1904.01201](https://arxiv.org/abs/1904.01201) Savva et al., Habitat: A Platform for Embodied AI Research
- [1907.11200](https://arxiv.org/abs/1907.11200) TuneNet: One-Shot Residual Tuning for System Identification
- [1910.07113](https://arxiv.org/abs/1910.07113) OpenAI, Solving Rubik's Cube with a Robot Hand
- [2003.08515](https://arxiv.org/abs/2003.08515) Xiang et al., SAPIEN: A SimulAted Part-based Interactive ENvironment
- [2009.12293](https://arxiv.org/abs/2009.12293) Zhu et al., robosuite: A Modular Simulation Framework and Benchmark for Robot Learning
- [2009.13303](https://arxiv.org/abs/2009.13303) Zhao et al., Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: a Survey
- [2107.04034](https://arxiv.org/abs/2107.04034) Kumar et al., RMA: Rapid Motor Adaptation for Legged Robots
- [2107.14483](https://arxiv.org/abs/2107.14483) Mu et al., ManiSkill: Generalizable Manipulation Skill Benchmark with Large-Scale Demonstrations
- [2108.10470](https://arxiv.org/abs/2108.10470) Makoviychuk et al., Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning
- [2109.00137](https://arxiv.org/abs/2109.00137) Florence et al., Implicit Behavioral Cloning
- [2109.11978](https://arxiv.org/abs/2109.11978) Rudin et al., Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning
- [2110.03239](https://arxiv.org/abs/2110.03239) Duan et al., Understanding Domain Randomization for Sim-to-Real Transfer
- [2201.08434](https://arxiv.org/abs/2201.08434) Tiboni et al., DROPO: Sim-to-Real Transfer with Offline Domain Randomization
- [2212.06817](https://arxiv.org/abs/2212.06817) Brohan et al., RT-1: Robotics Transformer for Real-World Control at Scale
- [2301.04195](https://arxiv.org/abs/2301.04195) Mittal et al., Orbit: A Unified Simulation Framework for Interactive Robot Learning Environments
- [2303.04137](https://arxiv.org/abs/2303.04137) Chi et al., Diffusion Policy: Visuomotor Policy Learning via Action Diffusion
- [2304.13705](https://arxiv.org/abs/2304.13705) Zhao et al., Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
- [2307.15818](https://arxiv.org/abs/2307.15818) Brohan et al., RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control
- [2310.08864](https://arxiv.org/abs/2310.08864) Open X-Embodiment Collaboration, Open X-Embodiment: Robotic Learning Datasets and RT-X Models
- [2402.03824](https://arxiv.org/abs/2402.03824) Paolo et al., A Call for Embodied AI
- [2405.12213](https://arxiv.org/abs/2405.12213) Ghosh et al., Octo: An Open-Source Generalist Robot Policy
- [2406.09246](https://arxiv.org/abs/2406.09246) Kim et al., OpenVLA: An Open-Source Vision-Language-Action Model
- [2407.06886](https://arxiv.org/abs/2407.06886) A survey of embodied AI (IEEE/ASME Transactions on Mechatronics)
- [2410.24164](https://arxiv.org/abs/2410.24164) Black et al., π0: A Vision-Language-Action Flow Model for General Robot Control
- [2502.13187](https://arxiv.org/abs/2502.13187) A Survey of Sim-to-Real Methods in RL with Foundation Models
- [2503.14734](https://arxiv.org/abs/2503.14734) NVIDIA, GR00T N1: An Open Foundation Model for Generalist Humanoid Robots
- [2503.20020](https://arxiv.org/abs/2503.20020) Gemini Robotics Team, Gemini Robotics: Bringing AI into the Physical World
- [2504.16054](https://arxiv.org/abs/2504.16054) Physical Intelligence, π0.5: a Vision-Language-Action Model with Open-World Generalization
- [2505.01458](https://arxiv.org/abs/2505.01458) A Survey of Robotic Navigation and Manipulation with Physics Simulators in the Era of Embodied AI
- [2509.20021](https://arxiv.org/abs/2509.20021) Embodied AI survey (IEEE Circuits and Systems Magazine)
- [2510.20808](https://arxiv.org/abs/2510.20808) The Reality Gap in Robotics
- [1011.0686](https://arxiv.org/abs/1011.0686) Ross, Gordon & Bagnell, A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning
- [MuJoCo docs](https://mujoco.readthedocs.io/en/stable/overview.html) and Todorov, Erez & Tassa, MuJoCo: A physics engine for model-based control (IROS 2012)
