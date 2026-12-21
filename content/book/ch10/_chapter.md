# Chapter 10: Sequence Models & Attention

This chapter follows sequence models from the RNN loop to attention, the Transformer, BERT and GPT, state space models like Mamba, and the tricks that make attention cheap and readable. It ends with reinforcement learning (the engine of RLHF) and a tour of Transformer variants.
After it, you can explain why attention replaced recurrence, build a Transformer block by hand, and pick the right architecture for a task.

```mermaid
flowchart LR
    accTitle: Chapter 10: Sequence Models & Attention
    accDescr: Flowchart: 1. RNN, LSTM, GRU hidden state · gates · vanishing gradient; 2. Seq2Seq and attention bottleneck · Bahdanau and Luong · score, softmax, sum; 3. Self-attention and the ...
  S1["1. RNN, LSTM, GRU<br/>hidden state · gates · vanishing gradient"] --> S2["2. Seq2Seq and attention<br/>bottleneck · Bahdanau and Luong · score, softmax, sum"]
  S2 --> S3["3. Self-attention and the Transformer<br/>Q K V · multi-head · positions and masks"]
  S3 --> S4["4. BERT and GPT<br/>masked LM vs next token · scaling · in-context learning"]
  S4 --> S5["5. State space models and Mamba<br/>convolution and recurrence · HiPPO · selective scan"]
  S5 --> S6["6. Interpretability and efficiency<br/>probes and circuits · FlashAttention · KV cache"]
  S6 --> S7["7. Reinforcement learning<br/>MDP and Bellman · DQN · PPO and RLHF"]
  S7 --> S8["8. Transformer variant zoo<br/>Transformer-XL · Reformer · MoE · RWKV"]
```

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="Map of chapter 10. RNNs lead to seq2seq with attention, then to the Transformer, then to BERT and GPT. RNNs also lead to SSMs and Mamba, which Mamba-2 ties back to attention. The Transformer also leads to the efficiency section and the variant zoo. Reinforcement learning feeds RLHF for GPT models."><title>Map of chapter 10. RNNs lead to seq2seq with attention, then to the Transformer, then to BERT and GPT. RNNs also lead to SSMs and Mamba, which Mamba-2 ties back to attention. The Transformer also leads to the efficiency section and the variant zoo. Reinforcement learning feeds RLHF for GPT models.</title><desc>The main line runs from RNNs through attention to the Transformer and BERT/GPT; SSMs branch off the RNN, and RL joins through RLHF.</desc>
<defs><marker id="b1000aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1000ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1000ac" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="16" width="180" height="44" rx="6"/>
<text x="240.0" y="35" text-anchor="middle">1 RNN·LSTM·GRU</text>
<text class="s m" x="240.0" y="52" text-anchor="middle">hidden state, gates</text>
<rect class="bxa" x="16" y="96" width="190" height="44" rx="6"/>
<text x="111.0" y="115" text-anchor="middle">2 Seq2seq</text>
<text class="s m" x="111.0" y="132" text-anchor="middle">adds attention</text>
<rect class="bx" x="290" y="96" width="180" height="44" rx="6"/>
<text x="380.0" y="115" text-anchor="middle">5 SSM · Mamba</text>
<text class="s m" x="380.0" y="132" text-anchor="middle">selective scan, O(n)</text>
<rect class="bxa" x="16" y="176" width="190" height="44" rx="6"/>
<text x="111.0" y="195" text-anchor="middle">3 Transformer</text>
<text class="s m" x="111.0" y="212" text-anchor="middle">self-attention, QKV</text>
<rect class="bxa" x="10" y="256" width="140" height="44" rx="6"/>
<text x="80.0" y="275" text-anchor="middle">4 BERT · GPT</text>
<text class="s m" x="80.0" y="292" text-anchor="middle">two ways to train</text>
<rect class="bx" x="170" y="256" width="150" height="44" rx="6"/>
<text x="245.0" y="275" text-anchor="middle">6 Efficiency</text>
<text class="s m" x="245.0" y="292" text-anchor="middle">probes, Flash, KV</text>
<rect class="bx" x="340" y="256" width="130" height="44" rx="6"/>
<text x="405.0" y="275" text-anchor="middle">8 Variant zoo</text>
<text class="s m" x="405.0" y="292" text-anchor="middle">XL, MoE, RWKV</text>
<rect class="bxo" x="10" y="336" width="140" height="44" rx="6"/>
<text x="80.0" y="355" text-anchor="middle">7 RL</text>
<text class="s m" x="80.0" y="372" text-anchor="middle">MDP → PPO → RLHF</text>
<path class="la" d="M190,60 L118,92" marker-end="url(#b1000ab)"/>
<text class="s m" x="128" y="74" text-anchor="end">bottleneck</text>
<path class="ln" d="M290,60 L372,92" marker-end="url(#b1000aa)"/>
<text class="s m" x="342" y="74">linear RNN</text>
<path class="la" d="M111,140 V172" marker-end="url(#b1000ab)"/>
<text class="s m" x="120" y="162">drop recurrence</text>
<path class="ln dash" d="M380,140 V186 H210" marker-end="url(#b1000aa)"/>
<text class="s m" x="226" y="180">Mamba-2 ≈ attention</text>
<path class="ln" d="M206,204 H405 V252" marker-end="url(#b1000aa)"/>
<text class="s m" x="300" y="222">variants</text>
<path class="la" d="M60,220 V252" marker-end="url(#b1000ab)"/>
<path class="ln" d="M170,220 L236,252" marker-end="url(#b1000aa)"/>
<text class="s m" x="214" y="236">cost</text>
<path class="lo dash" d="M80,336 V304" marker-end="url(#b1000ac)"/>
<text class="s ok" x="90" y="324">RLHF tunes GPT</text>
</svg>
<figcaption>The main line runs from RNNs through attention to the Transformer and BERT/GPT; SSMs branch off the RNN, and RL joins through RLHF.</figcaption>
</figure>
