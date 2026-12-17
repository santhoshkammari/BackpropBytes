# Chapter 10: Sequence Models & Attention

This chapter follows sequence models from the RNN loop to attention, the Transformer, BERT and GPT, state space models like Mamba, and the tricks that make attention cheap and readable. It ends with reinforcement learning (the engine of RLHF) and a tour of Transformer variants.
After it, you can explain why attention replaced recurrence, build a Transformer block by hand, and pick the right architecture for a task.

```mermaid
flowchart LR
  S1["1. RNN, LSTM, GRU<br/>hidden state · gates · vanishing gradient"] --> S2["2. Seq2Seq and attention<br/>bottleneck · Bahdanau and Luong · score, softmax, sum"]
  S2 --> S3["3. Self-attention and the Transformer<br/>Q K V · multi-head · positions and masks"]
  S3 --> S4["4. BERT and GPT<br/>masked LM vs next token · scaling · in-context learning"]
  S4 --> S5["5. State space models and Mamba<br/>convolution and recurrence · HiPPO · selective scan"]
  S5 --> S6["6. Interpretability and efficiency<br/>probes and circuits · FlashAttention · KV cache"]
  S6 --> S7["7. Reinforcement learning<br/>MDP and Bellman · DQN · PPO and RLHF"]
  S7 --> S8["8. Transformer variant zoo<br/>Transformer-XL · Reformer · MoE · RWKV"]
```
