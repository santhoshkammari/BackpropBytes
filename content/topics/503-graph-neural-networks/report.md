# 503 — Graph neural networks

**Part:** Deep Learning > Graph Neural Networks
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## Why graphs need their own network

A graph is `G = (V, E)`: a set of nodes and a set of edges between them. Each node, edge or the whole graph can carry a feature vector. This covers molecules (atoms as nodes, bonds as edges), citation networks (papers and citations), social networks, recommender graphs, knowledge graphs, mesh and point-cloud geometry, and program/dataflow graphs (Sanchez-Lengeling et al., Distill 2021: https://distill.pub/2021/gnn-intro/).

The three prediction levels are node-level (is this paper a topic?), edge-level (will these two users interact?) and graph-level (is this molecule toxic?). One model class handles all three: a graph neural network (GNN) (Distill: https://distill.pub/2021/gnn-intro/).

The data does not look like a tensor. A node has a variable number of neighbors, and there is no canonical order for nodes. Two adjacency matrices that differ only by a node permutation describe the same graph, so a model must be permutation-invariant (for graph-level outputs) or permutation-equivariant (for node-level outputs): relabel the input and the outputs relabel the same way (Distill: https://distill.pub/2021/gnn-intro/; Xu et al. 2019: https://arxiv.org/abs/1810.00826).

An MLP on a padded adjacency matrix is a bad fit: it is O(N²) in the number of nodes, it bakes in an arbitrary node order, and it cannot reuse what it learned on a different graph. The GNN answer is to share one local function across every node and edge.

## Message passing: the one framework

Almost every modern GNN is an instance of message passing (Gilmer et al., "Neural Message Passing for Quantum Chemistry", ICML 2017: https://arxiv.org/abs/1704.01212). In PyTorch Geometric notation (https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html):

```text
x_i^(k) = γ^(k)( x_i^(k-1), ⨁_{j ∈ N(i)} φ^(k)( x_i^(k-1), x_j^(k-1), e_{j,i} ) )
```

- `φ` is the message function: what neighbor `j` sends to node `i`, optionally using the edge feature `e_{j,i}`.
- `⨁` is a differentiable, permutation-invariant aggregation: sum, mean or max.
- `γ` is the update function, usually an MLP, which combines the node's old state with the aggregated message.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="The message passing pipeline as tensors. Node features x of shape N by F and edge features e of shape E by D go into the message function, which produces one message per edge, E by M. Aggregation scatters those messages onto their target nodes, N by M. The update function combines that with the old node features to produce N by F prime.">
<defs><marker id="rmp1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Message passing as tensor operations</text>
<rect class="bxa" x="20" y="48" width="110" height="46" rx="5"/>
<text class="s mono" x="75" y="70" text-anchor="middle">x [N, F]</text>
<text class="s mono" x="75" y="86" text-anchor="middle">e [E, D]</text>
<rect class="bx" x="170" y="48" width="110" height="46" rx="5"/>
<text class="s mono" x="225" y="70" text-anchor="middle">φ: message</text>
<text class="s mono" x="225" y="86" text-anchor="middle">per edge</text>
<rect class="bx" x="320" y="48" width="100" height="46" rx="5"/>
<text class="s mono" x="370" y="70" text-anchor="middle">m [E, M]</text>
<text class="s mono" x="370" y="86" text-anchor="middle">E messages</text>
<path class="ln" d="M130,71 H170" marker-end="url(#rmp1a)"/>
<path class="ln" d="M280,71 H320" marker-end="url(#rmp1a)"/>
<rect class="bx" x="320" y="140" width="100" height="46" rx="5"/>
<text class="s mono" x="370" y="162" text-anchor="middle">⨁ scatter</text>
<text class="s mono" x="370" y="178" text-anchor="middle">sum/mean/max</text>
<path class="ln" d="M370,94 V140" marker-end="url(#rmp1a)"/>
<rect class="bx" x="170" y="140" width="110" height="46" rx="5"/>
<text class="s mono" x="225" y="162" text-anchor="middle">m_v [N, M]</text>
<text class="s mono" x="225" y="178" text-anchor="middle">one per node</text>
<path class="ln" d="M320,163 H280" marker-end="url(#rmp1a)"/>
<rect class="bxo" x="170" y="226" width="110" height="46" rx="5"/>
<text class="s mono" x="225" y="248" text-anchor="middle">γ: update</text>
<text class="s mono" x="225" y="264" text-anchor="middle">MLP</text>
<path class="ln" d="M225,186 V226" marker-end="url(#rmp1a)"/>
<rect class="bxa" x="320" y="226" width="100" height="46" rx="5"/>
<text class="s mono" x="370" y="248" text-anchor="middle">x' [N, F']</text>
<text class="s mono" x="370" y="264" text-anchor="middle">next layer</text>
<path class="ln" d="M280,249 H320" marker-end="url(#rmp1a)"/>
<text class="s m" x="20" y="120">edge_index [2, E] says</text>
<text class="s m" x="20" y="138">which rows of x are</text>
<text class="s m" x="20" y="156">gathered for each edge</text>
</svg>
<figcaption>The implementation view: gather source and target features per edge, compute one message per edge, scatter-add them onto target nodes, then update. All of it is sparse in E, never N².</figcaption>
</figure>

One layer reaches only direct neighbors. After `K` layers a node has seen its `K`-hop neighborhood, so depth is the GNN's receptive field (Distill: https://distill.pub/2021/gnn-intro/).

## GCN: from spectral convolution to a simple normalized sum

The graph Laplacian is `L = I - D^(-1/2) A D^(-1/2)`, with adjacency `A` and degree matrix `D`. A spectral graph convolution filters a signal `x` in the Laplacian eigenbasis: `g_θ ⋆ x = U g_θ(Λ) Uᵀ x`, where `L = U Λ Uᵀ`. That costs O(N²) and needs an eigendecomposition, too much for real graphs (Kipf & Welling 2017: https://arxiv.org/abs/1609.02907).

Chebyshev polynomials approximate the filter as `Σ_k θ'_k T_k(L̃) x`, which is K-localized and costs O(|E|) (Defferrard et al. 2016, cited in Kipf & Welling: https://arxiv.org/abs/1609.02907). Kipf and Welling take the first-order case `K = 1` and then a single shared parameter, leaving the propagation rule

```text
H' = σ( D̃^(-1/2) Ã D̃^(-1/2) H W ),   Ã = A + I,   D̃_ii = Σ_j Ã_ij
```

with `H` the `[N, C]` feature matrix and `W` a `[C, F]` learned filter (https://arxiv.org/abs/1609.02907). The trick `Ã = A + I` both keeps a node's own features and renormalizes the spectrum so repeated application stays stable.

Node-wise the same layer is (PyG `GCNConv` docs: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html):

```text
x_i' = Θᵀ Σ_{j ∈ N(i) ∪ {i}}  e_{j,i} / sqrt(d̂_i d̂_j) · x_j,   d̂_i = 1 + Σ_j e_{j,i}
```

This is why GCN is often described as a degree-normalized sum: a hub with 1000 neighbors sends each neighbor a message of size `1/sqrt(1000 · d_j)` instead of 1, so it cannot drown out a leaf. Two layers for semi-supervised node classification give the classic model `Z = softmax(Â ReLU(Â X W⁰) W¹)` (https://arxiv.org/abs/1609.02907). Cost is `O(|E| F C)`, linear in edges.

## GAT: learn the neighbor weights

GCN fixes each edge's weight from the degree. GAT (Veličković et al., ICLR 2018: https://arxiv.org/abs/1710.10903) learns it with masked self-attention. First apply a shared linear map `W h_i`; then score each edge with a shared small network `a`:

```text
e_ij    = LeakyReLU( aᵀ [ W h_i ‖ W h_j ] )
α_ij    = softmax_j(e_ij) = exp(e_ij) / Σ_{k ∈ N(i)} exp(e_ik)
h_i'    = σ( Σ_{j ∈ N(i)} α_ij W h_j )
```

The softmax runs only over the node's actual neighbors, so the graph structure is the mask. Multi-head attention runs `K` independent copies and concatenates them: `h_i' = ‖_{k=1..K} σ(Σ_j α_ij^k W^k h_j)`, giving `K · F'` features; the final prediction layer averages heads instead (https://arxiv.org/abs/1710.10903).

Why it works: the same attention function applies to any neighborhood size, it is parallel over edges, and it needs no global adjacency. It is inductive as well as transductive. Reported results: Cora 83.0%, Citeseer 72.5%, Pubmed 79.0%, and 0.973 micro-F1 on inductive PPI (https://arxiv.org/abs/1710.10903).

## GraphSAGE: inductive learning by sampling and aggregating

GraphSAGE ("SAmple and aggreGatE", Hamilton et al., NIPS 2017: https://arxiv.org/abs/1706.02216) targets the case where the graph keeps changing and test nodes were never seen during training. It learns aggregator functions rather than one embedding per node:

```text
h_N(v)^k = AGG_k({ h_u^(k-1) : u ∈ N(v) })
h_v^k    = σ( W^k · concat( h_v^(k-1), h_N(v)^k ) )
h_v^k    = h_v^k / ‖h_v^k‖₂
```

Three aggregators are compared: mean (the GCN-like variant), LSTM (applied to a random permutation, because an LSTM is not symmetric), and pooling (`max` over `σ(W_pool h_u + b)` per neighbor) (https://arxiv.org/abs/1706.02216). The concatenation with the node's own vector is a skip connection between search depths and matters a lot in their ablations.

The scalable part is neighborhood sampling: instead of all neighbors, draw a fixed number `S₁` at hop 1, `S₂` at hop 2, and so on. Batch cost is then `O(∏ S_k)` regardless of degree. Their defaults are `K = 2`, `S₁ = 25`, `S₂ = 10`, and `K = 2` beat `K = 1` by 10–15% while more depth gave marginal gains (https://arxiv.org/abs/1706.02216).

## PyTorch Geometric

<figure class="dg">
<svg viewBox="0 0 440 330" role="img" aria-label="PyTorch Geometric data shapes. A graph has x of shape N by F and edge_index of shape 2 by E. Gathering source features gives E by F, messages are aggregated back to N by M, and the layer returns N by F prime. For Cora, N is 2708, F is 1433, and edge_index is 2 by 10556.">
<defs><marker id="rdata1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">PyG: one graph is one Data object</text>
<rect class="bxa" x="20" y="48" width="120" height="42" rx="5"/>
<text class="s mono" x="80" y="68" text-anchor="middle">x [N, F]</text>
<text class="s mono" x="80" y="84" text-anchor="middle">node features</text>
<rect class="bxa" x="160" y="48" width="140" height="42" rx="5"/>
<text class="s mono" x="230" y="68" text-anchor="middle">edge_index [2, E]</text>
<text class="s mono" x="230" y="84" text-anchor="middle">[source; target]</text>
<rect class="bx" x="320" y="48" width="100" height="42" rx="5"/>
<text class="s mono" x="370" y="68" text-anchor="middle">y [N]</text>
<text class="s mono" x="370" y="84" text-anchor="middle">labels</text>
<text class="s m" x="20" y="120">Cora: N = 2708, F = 1433, 7 classes, edge_index [2, 10556]</text>
<text class="s m" x="20" y="138">masks: train 140, val 500, test 1000</text>
<rect class="bx" x="20" y="164" width="120" height="42" rx="5"/>
<text class="s mono" x="80" y="184" text-anchor="middle">x_j [E, F]</text>
<text class="s mono" x="80" y="200" text-anchor="middle">gather by edge</text>
<rect class="bx" x="160" y="164" width="140" height="42" rx="5"/>
<text class="s mono" x="230" y="184" text-anchor="middle">message [E, M]</text>
<text class="s mono" x="230" y="200" text-anchor="middle">per edge</text>
<rect class="bx" x="320" y="164" width="100" height="42" rx="5"/>
<text class="s mono" x="370" y="184" text-anchor="middle">⨁ [N, M]</text>
<text class="s mono" x="370" y="200" text-anchor="middle">per node</text>
<rect class="bxo" x="160" y="248" width="140" height="42" rx="5"/>
<text class="s mono" x="230" y="268" text-anchor="middle">x' [N, F']</text>
<text class="s mono" x="230" y="284" text-anchor="middle">next Data.x</text>
<path class="ln" d="M140,69 H160" marker-end="url(#rdata1a)"/>
<path class="ln" d="M230,90 V164" marker-end="url(#rdata1a)"/>
<path class="ln" d="M80,206 V248 H160" marker-end="url(#rdata1a)"/>
<path class="ln" d="M300,185 H320" marker-end="url(#rdata1a)"/>
<path class="ln" d="M230,206 V248" marker-end="url(#rdata1a)"/>
<text class="s m" x="20" y="300">E is the number of directed edges, not undirected.</text>
</svg>
<figcaption>PyG stores connectivity as a `[2, E]` index tensor, not an adjacency matrix. `x_j` is `x` gathered by the edge's source column; scatter brings messages back to nodes.</figcaption>
</figure>

`torch_geometric.data.Data` holds `x [N, F]`, `edge_index [2, E]` (COO, `torch.long`), optional `edge_attr [E, D]`, `y` and `pos` (https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html). There is no adjacency matrix and no fixed batch dimension: a `DataLoader` concatenates graphs into one block-diagonal batch and adds a `batch` vector mapping each node to its graph.

A full Cora training loop:

```python
import torch, torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

data = Planetoid("/tmp/Cora", "Cora")[0]

class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.c2 = GCNConv(data.num_features, 16), GCNConv(16, 7)

    def forward(self, x, ei):
        return self.c2(F.relu(self.c1(x, ei)), ei)

model = GCN()
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
for _ in range(200):
    opt.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    opt.step()

model.eval()
pred = model(data.x, data.edge_index).argmax(dim=1)
print((pred[data.test_mask] == data.y[data.test_mask]).float().mean())
```

PyG's own introduction reports 0.8150 accuracy for exactly this two-layer GCN on Cora (https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html).

Custom layers subclass `MessagePassing` and override `message()` (φ), the `aggr` scheme (⨁) and `update()` (γ); `propagate(edge_index, ...)` runs the three phases and does the scatter automatically. Appending `_i` or `_j` to a tensor name in `message()` lifts it to target or source nodes per edge, e.g. `x_j [E, F]` (https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html).

## Depth, smoothing and squashing

Two failure modes appear as layers stack:

- **Over-smoothing.** GCN's propagation is a form of Laplacian smoothing. Repeated application makes neighboring node features converge, so many layers give the same vector everywhere and accuracy falls (Li et al., AAAI 2018: https://arxiv.org/abs/1801.07606).
- **Over-squashing.** A K-hop neighborhood has exponentially many nodes, but all of its information must pass through a fixed-size vector at the target node. Long-range signals get compressed away, which hurts tasks that need distant interactions (Alon & Yahav, ICLR 2021: https://arxiv.org/abs/2006.05205).

Practical fixes: 2–3 layers by default, residual/skip connections, jumping-knowledge concatenation, normalization and dropout, and for long-range tasks graph rewiring or a graph transformer with structural encodings (Alon & Yahav: https://arxiv.org/abs/2006.05205; Distill: https://distill.pub/2021/gnn-intro/).

## Expressive power

A message-passing GNN that uses injective aggregation is at most as powerful as the 1-dimensional Weisfeiler-Lehman (1-WL) graph isomorphism test (Xu et al., ICLR 2019: https://arxiv.org/abs/1810.00826). The paper proves that sum aggregation with an MLP is injective and therefore reaches the 1-WL bound, while mean and max aggregation are strictly weaker. This is why GIN uses sum:

```text
h_v^(k) = MLP^(k)( (1 + ε^(k)) · h_v^(k-1) + Σ_{u ∈ N(v)} h_u^(k-1) )
```

(Xu et al.: https://arxiv.org/abs/1810.00826). The ceiling is real: 1-WL cannot tell a 6-cycle from two triangles, so neither can a plain message-passing GNN. Going beyond it needs positional/structural encodings, higher-order messages or subgraph methods.

## Where GNNs are used

- Molecules and materials: atoms as nodes, bonds as edges, graph-level regression for quantum properties (MPNN: https://arxiv.org/abs/1704.01212).
- Citation and social networks: semi-supervised node classification (GCN: https://arxiv.org/abs/1609.02907; GraphSAGE: https://arxiv.org/abs/1706.02216).
- Recommenders, fraud detection and knowledge graphs: large sparse graphs where neighbor sampling matters (GraphSAGE: https://arxiv.org/abs/1706.02216; Distill: https://distill.pub/2021/gnn-intro/).
- Chemistry, physics, traffic, fake-news detection: the application list in https://distill.pub/2021/gnn-intro/.
- Point clouds and meshes: dynamic k-NN graphs (EdgeConv: https://arxiv.org/abs/1801.07829).

## Cheatsheet

| Thing | Shape / value |
|---|---|
| Node features | `x [N, F]` |
| Connectivity | `edge_index [2, E]`, directed pairs |
| Cora | 2708 nodes, 5429 undirected edges, 1433 features, 7 classes |
| PyG Cora tensor | `edge_index [2, 10556]`, masks 140 / 500 / 1000 |
| GCN layer | `σ(D̃⁻¹ᐟ² Ã D̃⁻¹ᐟ² X W)` |
| GAT edge weight | `softmax_j LeakyReLU(aᵀ[W h_i ‖ W h_j])` |
| GraphSAGE batch | `O(∏ S_k)` sampled nodes |
| Depth | K layers = K hops; 2–3 typical |
| Expressiveness | ≤ 1-WL; GIN (sum + MLP) = 1-WL |

## Sources

- Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017: https://arxiv.org/abs/1609.02907
- Veličković et al., *Graph Attention Networks*, ICLR 2018: https://arxiv.org/abs/1710.10903
- Hamilton, Ying & Leskovec, *Inductive Representation Learning on Large Graphs* (GraphSAGE), NIPS 2017: https://arxiv.org/abs/1706.02216
- Gilmer et al., *Neural Message Passing for Quantum Chemistry*, ICML 2017: https://arxiv.org/abs/1704.01212
- Xu et al., *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019: https://arxiv.org/abs/1810.00826
- Li, Han & Wu, *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning*, AAAI 2018: https://arxiv.org/abs/1801.07606
- Alon & Yahav, *On the Bottleneck of Graph Neural Networks and its Practical Implications*, ICLR 2021: https://arxiv.org/abs/2006.05205
- Wang et al., *Dynamic Graph CNN for Learning on Point Clouds* (EdgeConv), 2018: https://arxiv.org/abs/1801.07829
- Sanchez-Lengeling et al., *A Gentle Introduction to Graph Neural Networks*, Distill 2021: https://distill.pub/2021/gnn-intro/
- PyTorch Geometric, *Introduction by Example*: https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html
- PyTorch Geometric, *Creating Message Passing Networks*: https://pytorch-geometric.readthedocs.io/en/latest/tutorial/create_gnn.html
- PyTorch Geometric, `GCNConv`, `GATConv`, `SAGEConv` docs: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html
