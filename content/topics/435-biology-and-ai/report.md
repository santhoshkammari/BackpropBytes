# 435 — Biology & AI

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Applied Domains
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers → read the abstract and architecture → cross-check numbers in two sources → point notes → grow report

## What we are looking at

Biology is now a sequence-data discipline. A human genome is about 3.1 billion bases; a single-cell experiment measures tens of thousands of genes in thousands of cells; a microscope slide is a gigapixel image; a protein is a string over 20 amino acids that folds into a 3-D shape. The data types differ, but the same ML questions repeat: how do I featurize it, predict from it, cluster it, order it, and - most of all - how do I know the prediction is right?

This note covers the areas in the syllabus, grouped:

- **Genomics and DNA features** - turning a 4-letter string into a matrix a model can read.
- **Gene expression prediction** - DNA sequence in, RNA/chromatin tracks out (Basenji, Enformer).
- **Gene expression predictor end-to-end** - the full pipeline from counts to a validated model, including perturbations.
- **Single-cell clustering** - cells × genes counts → graph → communities.
- **Trajectory inference** - ordering cells in time, from pseudotime to RNA velocity.
- **Medical imaging at cellular scale** - pathology and spatial omics.
- **Protein language models** - proteins as text, and what falls out of scaling.
- **AlphaFold 2/3** - the structure-prediction landmark and its successor.

## Deep reads

### Source 1: The human genome and ENCODE
**URL:** https://www.nature.com/articles/nature11247 (ENCODE, Nature 2012) · https://www.nature.com/articles/35057062 (draft genome, Nature 2001)

- The draft human genome (2001) and the finished sequence made the genome a data structure: ~3 billion bases of noncoding DNA with no obvious function for most of it.
- ENCODE (2012) systematically mapped transcription, TF association, chromatin structure and histone marks. Its abstract claims biochemical function assigned for **80% of the genome**, mostly outside protein-coding regions.
- The genome is mostly *regulatory*: coding exons are a small percentage, while promoters, enhancers, insulators and noncoding RNAs make up the rest.
- Consequence for ML: the interesting prediction target is not only "which protein" but "what is expressed, where, and how much".
- [checked]

### Source 2: DeepSEA - learning the regulatory code
**URL:** https://www.nature.com/articles/nmeth.3547 (Zhou & Troyanskaya, Nat Methods 2015)

- DeepSEA trains directly on large-scale chromatin-profiling data (DNase, TF ChIP, histone marks) and predicts chromatin effects from sequence.
- It is single-nucleotide sensitive: a one-base change can flip a predicted track, which is what makes it useful for variant prioritization.
- It was applied to eQTL and disease-associated variants, connecting a sequence model to human genetics.
- Architecture: convolutional layers over a one-hot sequence, multi-task sigmoid outputs. The pattern (conv stem → multi-track head) is still the shape of regulatory models in 2026.
- [checked]

### Source 3: Basenji2 and Enformer
**URL:** https://genome.cshlp.org/content/28/5/739 (Kelley et al., Genome Res 2018) · https://www.nature.com/articles/s41592-021-01252-x (Avsec et al., Nat Methods 2021)

- Basenji2 predicts cell-type-specific epigenetic and transcriptional profiles from DNA alone with dilated convolutions; its effective reach is about **20 kb**.
- Enformer replaces dilated convs with transformer blocks to reach **100 kb away** - a 5× larger receptive field - while still predicting human and mouse tracks.
- From the Enformer paper: **196 kb** input one-hot (A,C,G,T; N = all zeros), **5,313 human tracks** and **1,643 mouse tracks**, each output **896 bins** of **128 bp** = **114,688 bp**. Convolutional blocks pool 196 kb → **1,536 positions**, transformers work at 128 bp resolution, and a crop removes **320 bins** on each side.
- Enformer beat Basenji2 on all four assay types by Pearson correlation across 128 bp bins, and beat the best CAGI5 team on noncoding variant interpretation without extra training.
- Limitation: correlation on held-out regions is not causal understanding; the model is a very good track predictor, not an explanation of regulation.
- [checked]

### Source 4: BPNet - base-resolution binding
**URL:** https://www.nature.com/articles/s41588-021-00782-6 (Avsec et al., Nat Genet 2021)

- BPNet predicts base-resolution ChIP-nexus profiles of pluripotency TFs with dilated convolutions and a profile head (shape + counts), not a single scalar.
- Interpretation learns motif representations and "soft syntax": spacing, orientation and helical periodicity of cooperating TFs (Nanog binds with helical periodicity), validated by CRISPR point mutations.
- Lesson: the output head matters. A binding profile is a curve over positions, so the loss is a multinomial over positions plus a count loss.
- [checked]

### Source 5: AlphaGenome - the 2025 successor
**URL:** https://deepmind.google/science/alphagenome/ (Google DeepMind, 2025)

- AlphaGenome is a unified DNA model that predicts many modalities at once: expression (RNA-seq, CAGE, PRO-cap), splicing and splice sites, chromatin accessibility (DNase/ATAC), histone marks, TF binding and contact maps.
- In an evaluation of 24 genome tracks across all 11 modalities it outperformed the best alternative model in 22 of the 24.
- Stated limitation: mutations more than 100 kb away are still hard.
- This is the Enformer lineage arriving at a general-purpose regulatory model.
- [checked]

### Source 6: Single-cell RNA-seq and Drop-seq
**URL:** https://doi.org/10.1016/j.cell.2015.05.002 (Macosko et al., Cell 2015)

- Drop-seq encapsulates single cells in nanoliter droplets with barcoded beads, then sequences thousands of cells together while keeping the cell of origin.
- The paper profiled **44,808 mouse retinal cells** and found **39 transcriptionally distinct clusters** - a demonstration that clustering, not just sequencing, is the product.
- Counts are sparse, high-dimensional and noisy: the three properties that drive every downstream method choice.
- [checked]

### Source 7: Seurat and Scanpy
**URL:** https://www.nature.com/articles/nbt.3192 (Satija et al., Nat Biotechnol 2015) · https://genomebiology.biomedcentral.com/articles/10.1186/s13059-017-1382-0 (Wolf et al., Genome Biol 2018)

- Seurat was built for spatial reconstruction of single-cell data, but its bigger contribution was a usable workflow: normalization, variable genes, PCA, graph clustering, markers.
- Scanpy (2018) is the Python equivalent, built on AnnData. It handles >1 million cells and includes preprocessing, clustering, pseudotime, differential expression and simulation.
- Modern best-practice tutorial (Luecken & Theis, Mol Syst Biol 2019): QC → normalization → feature selection → dimensionality reduction → clustering → annotation, with data correction in between.
- [checked]

### Source 8: scVI - a probabilistic cell model
**URL:** https://www.nature.com/articles/s41592-018-0229-2 (Lopez et al., Nat Methods 2018)

- scVI is a variational autoencoder for raw counts with a negative-binomial observation model; it aggregates information across similar cells and genes, and explicitly models batch effects and low sensitivity in the latent space.
- Default latent dimension in scvi-tools is 10; the point is not the number but that the latent space is a *denoised*, batch-aware cell representation usable for clustering, visualization and integration.
- Deep generative models became the standard way to integrate batches (scVI, Harmony, sysVI, contrastiveVI).
- [checked]

### Source 9: Leiden - why the clustering algorithm changed
**URL:** https://www.nature.com/articles/s41598-019-41695-z (Traag et al., Sci Rep 2019)

- Louvain can produce **badly connected communities**, and in the worst case disconnected ones. The paper measured up to **25% badly connected** and **16% disconnected** communities in its experiments.
- Leiden fixes this with a refinement step and proves it yields *connected* communities.
- It also has a resolution parameter, which is what `resolution=1.0` in Scanpy/Seurat exposes: higher = more, smaller clusters.
- [checked]

### Source 10: UMAP and t-SNE
**URL:** https://arxiv.org/abs/1802.03426 (McInnes et al., 2018) · https://www.jmlr.org/papers/v9/vandermaaten08a.html (van der Maaten & Hinton, 2008)

- Both project high-dimensional cells to 2-D for visualization; neither is a clustering method.
- t-SNE preserves local neighborhoods and is good at separating clusters, but global distances are not meaningful.
- UMAP builds a fuzzy topological graph and optimizes a low-dimensional layout; it is faster and preserves more global structure, but the apparent cluster sizes and gaps can be artifacts of its parameters.
- Rule: cluster in the graph/PCA space, use UMAP only to *look* at it. Do not compute cluster statistics from the 2-D embedding.
- [checked]

### Source 11: Trajectory inference - Monocle, Slingshot, PAGA, Palantir
**URL:** https://www.nature.com/articles/nmeth.4402 (Monocle 2, Nat Methods 2017) · https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-018-4772-0 (Slingshot, BMC Genomics 2018) · https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1663-x (PAGA, Genome Biol 2019) · https://www.nature.com/articles/s41587-019-0068-4 (Palantir, Nat Biotechnol 2019)

- Monocle (2014) ordered cells by pseudotime along a minimum spanning tree in PCA space. Monocle 2 uses **reversed graph embedding** (DDRTree) to learn a principal graph instead of a tree.
- Slingshot clusters cells first, builds an MST on cluster centroids, then fits a principal curve per lineage - so branching is explicit.
- PAGA builds an abstract graph between clusters whose edges are connectivity estimates, preserving the global topology at different resolutions; it is a map, not a full trajectory.
- Palantir uses diffusion maps, identifies terminal states as absorbing states, and assigns each cell a probability of reaching each fate (plus entropy as a plasticity score).
- Diffusion pseudotime (DPT, Nat Methods 2016) is the simplest principled ordering: random-walk distances from a root cell.
- [checked]

### Source 12: RNA velocity and CellRank
**URL:** https://www.nature.com/articles/s41586-018-0414-6 (La Manno et al., Nature 2018) · https://www.nature.com/articles/s41587-020-0591-3 (scVelo, Nat Biotechnol 2020) · https://www.nature.com/articles/s41592-021-01346-6 (CellRank, Nat Methods 2022)

- A cell snapshot is static. RNA velocity gets direction from the splice kinetics: unspliced (u) pre-mRNA is made, spliced (s) mRNA is mature and degrades. The ratio u/s tells whether a gene is turning up or down.
- The naive steady-state model assumes common splicing rates. scVelo solves the full dynamics with a likelihood model, which handles transient states.
- CellRank turns velocity (or any directed graph) into a Markov chain over cells and computes fate probabilities, entropy and driver genes.
- Limitation: velocity is model-dependent and sensitive to intron capture, kNN smoothing and the assumed kinetics.
- [checked]

### Source 13: Cellular-scale imaging - Cellpose, HoVer-Net, MERFISH, CODEX
**URL:** https://www.nature.com/articles/s41592-020-01018-x (Cellpose, Nat Methods 2021) · https://doi.org/10.1016/j.media.2019.101563 (HoVer-Net, Med Image Anal 2019) · https://www.science.org/doi/10.1126/science.aaa6090 (MERFISH, Science 2015) · https://doi.org/10.1016/j.cell.2018.07.010 (CODEX, Cell 2018)

- Cellpose is a generalist segmenter trained on a highly varied dataset with **over 70,000 segmented objects**; it needs no retraining for a new image type. Under the hood a U-Net predicts spatial flows, and masks are recovered by following the flow field.
- HoVer-Net segments and classifies nuclei in H&E histology simultaneously, using horizontal/vertical distance maps to separate touching nuclei. It is the pathology cousin of Cellpose.
- MERFISH images RNA directly with error-robust barcodes: **100-1000 RNA species** in hundreds of cells in the 2015 paper; later versions scale to whole-transcriptome panels.
- CODEX iteratively stains tissue with DNA-barcoded antibodies and images dozens of protein markers at once, then quantifies single cells in packed tissue.
- Why "cellular scale": pathology slides are gigapixels, but the unit that matters (a nucleus, a cell, a transcript) is microns. The ML problem is instance segmentation + classification + neighborhood analysis.
- [checked]

### Source 14: Protein language models - ESM, ProtTrans, ProGen, ProteinMPNN
**URL:** https://www.pnas.org/doi/10.1073/pnas.2016239118 (ESM-1b, PNAS 2021) · https://www.science.org/doi/10.1126/science.ade2574 (ESM-2/ESMFold, Science 2023) · https://www.science.org/doi/10.1126/science.ads0018 (ESM-3, Science 2025) · https://doi.org/10.1109/TPAMI.2021.3095381 (ProtTrans, TPAMI 2022) · https://www.nature.com/articles/s41587-022-01618-2 (ProGen, Nat Biotechnol 2023) · https://www.science.org/doi/10.1126/science.add2187 (ProteinMPNN, Science 2022)

- The protein alphabet has ~20 amino acids; UniRef holds hundreds of millions of sequences. That is a text corpus, so masked language modeling applies directly: mask a residue, predict it from context.
- ESM-1b was trained on **86 billion amino acids across 250 million sequences**; the learned representations capture secondary and tertiary structure without being told about geometry.
- ProtTrans trained BERT/XLNet/Electra/T5-style models on up to **393 billion amino acids** using thousands of GPUs/TPUs.
- ESM-2 scaled to **15 billion parameters**. The same representations drive ESMFold: single-sequence structure prediction. The ESM Metagenomic Atlas predicted **>617 million structures, >225 million of them high-confidence**.
- ESM-3 (2025) is multimodal over sequence, structure and function, with **98 billion parameters**, trained for **1.07 × 10^24 FLOPs** on 2.78 billion proteins / 771 billion unique tokens.
- ProGen is a generative model trained on **280 million sequences from >19,000 families**, with control tags for function.
- ProteinMPNN is inverse folding (structure → sequence) and reports **52.4% sequence recovery vs 32.9% for Rosetta** on native backbones.
- [checked]

### Source 15: AlphaFold 2
**URL:** https://www.nature.com/articles/s41586-021-03819-2 (Jumper et al., Nature 2021)

- Inputs: the sequence, a multiple sequence alignment (MSA) of homologs, and template structures. Outputs: 3-D coordinates plus per-residue confidence (pLDDT) and pairwise confidence (PAE).
- Two representations: MSA (N_seq × N_res) and pair (N_res × N_res). The **Evoformer** exchanges information between them. Key operations: MSA row/column attention, **triangle multiplicative update** (two edges update the missing third edge) and triangle attention.
- The structure module uses **invariant point attention (IPA)**: attention with 3-D points attached to queries/keys/values, so it is aware of geometry while staying equivariant. Then it updates residue frames.
- **Recycling** feeds the output back as input for a few extra passes; it gives a marked accuracy gain for little training cost.
- Training losses include FAPE (frame-aligned point error), distogram, pLDDT and masked-MSA prediction.
- CASP14 result: **median GDT_TS 92.4**, comparable to experimental structures, and best predictions on 88 of 97 targets. This is the "landmark application" of graph/attention ideas from the sequence-transformer lineage.
- [checked]

### Source 16: AlphaFold 3
**URL:** https://www.nature.com/articles/s41586-024-07487-w (Abramson et al., Nature 2024)

- AlphaFold 3 is a unified atom-level model for complexes: proteins, nucleic acids, small molecules, ions and modified residues in one framework.
- Architecture: the **Pairformer** (a simpler successor of the Evoformer) updates single and pair representations with attention; the MSA is summarized into the pair representation by a separate module upstream. A **diffusion module** then generates atom coordinates by starting from a cloud and denoising it, conditioned on those representations. This replaces the structure module's direct frame prediction with generative diffusion.
- Reported gains: far better protein-ligand accuracy than docking tools, much higher protein-nucleic-acid accuracy than nucleic-acid-specific predictors, and better antibody-antigen accuracy than AlphaFold-Multimer v2.3.
- The diffusion step means the model can hallucinate plausible atoms in disordered regions; it is a structure *sampler*, not a measurement.
- [checked]

### Source 17: The open ecosystem - RoseTTAFold, ColabFold, OpenFold, AFDB
**URL:** https://www.science.org/doi/10.1126/science.abj8754 (RoseTTAFold) · https://www.nature.com/articles/s41592-022-01488-1 (ColabFold) · https://www.nature.com/articles/s41592-024-02272-z (OpenFold) · https://alphafold.ebi.ac.uk/ (AFDB)

- RoseTTAFold is a three-track network: 1-D sequence, 2-D distance map and 3-D coordinates are transformed and integrated, approaching AlphaFold's CASP14 accuracy.
- ColabFold combines MMseqs2 homology search with AlphaFold2 or RoseTTAFold: **40-60× faster search**, close to 1,000 structures per day on one GPU.
- OpenFold is a trainable, memory-efficient reimplementation that matches AlphaFold2 from scratch, and then studies generalization.
- The AlphaFold Protein Structure Database (EMBL-EBI + DeepMind) released hundreds of millions of predicted structures covering UniProt proteomes - the point where structure prediction became infrastructure rather than a paper result.
- [checked]

### Source 18: What still fails - biology AI challenges
**URL:** https://www.nature.com/articles/s41586-023-06221-2 (Wang et al., Nature 2023) · https://royalsocietypublishing.org/doi/10.1098/rsif.2017.0387 (Ching et al., J R Soc Interface 2018)

- Data: small n, huge p, batch effects, missing labels, class imbalance, patient privacy. Genomics is the extreme case of "more features than samples".
- Distribution shift: a model trained on one tissue, donor, scanner or sequencing protocol often fails on the next.
- Evaluation: random splits leak (overlapping genomic windows, same donor in train and test); a benchmark can reward memorization. Held-out chromosomes, donors and proteins are the honest splits.
- Interpretability: clinicians and biologists need to know *why*, and attention/saliency maps are not explanations.
- Wet-lab loop: predictions must be tested; the cost of the assay, not the GPU, is often the bottleneck.
- Safety and ethics: protein design is dual-use, genetic data is identifying, and clinical deployment needs regulation.
- [checked]

---

## The shared shape

Every one of these problems is a function approximation over a structured object:

| Domain | Object | Typical input | Typical output | Standard metric |
|---|---|---|---|---|
| Genomics | DNA string | one-hot L×4 | tracks, motifs, variants | AUPRC, Pearson |
| Expression | DNA + cell type | L×4 + one-hot cell | 896 × 5,313 values | Pearson per track |
| Single cell | counts matrix | cells × genes | cluster labels | ARI, NMI |
| Trajectory | cells in PCA | n × 50 | pseudotime, branches | correlation with known order |
| Imaging | microscope image | H×W×C | masks, cell types | Dice, AJI, PQ |
| Protein LM | amino-acid string | L tokens | embedding, structure | pLDDT, TM-score |
| AlphaFold | sequence + MSA | N_seq × L, L × L | 3-D coordinates | GDT_TS, lDDT, TM-score |

The recurring engineering move: **turn the biological object into a tensor with an inductive bias that matches it.** DNA gets 1-D convolutions and long-range attention; cells get a graph; proteins get equivariant geometry; images get 2-D U-Nets.

## Genomics and DNA features

The genome is a string over `{A, C, G, T}` with a few billion characters. The first decision is always the encoding.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A DNA string A C G T A C is one-hot encoded as a 4 by 6 matrix with one 1 per column, and counted into a sparse 6-mer vector with 4,096 slots.">
<text class="h" x="20" y="22">DNA: letters → numbers</text>
<rect class="bx" x="20" y="40" width="32" height="28"/><text class="mono" x="36" y="59" text-anchor="middle">A</text>
<rect class="bx" x="56" y="40" width="32" height="28"/><text class="mono" x="72" y="59" text-anchor="middle">C</text>
<rect class="bx" x="92" y="40" width="32" height="28"/><text class="mono" x="108" y="59" text-anchor="middle">G</text>
<rect class="bx" x="128" y="40" width="32" height="28"/><text class="mono" x="144" y="59" text-anchor="middle">T</text>
<rect class="bx" x="164" y="40" width="32" height="28"/><text class="mono" x="180" y="59" text-anchor="middle">A</text>
<rect class="bx" x="200" y="40" width="32" height="28"/><text class="mono" x="216" y="59" text-anchor="middle">C</text>
<text class="s m" x="20" y="88">one-hot (4 rows):</text>
<text class="s mono m" x="12" y="112" text-anchor="end">A</text>
<text class="s mono m" x="12" y="136" text-anchor="end">C</text>
<text class="s mono m" x="12" y="160" text-anchor="end">G</text>
<text class="s mono m" x="12" y="184" text-anchor="end">T</text>
<rect class="bxa" x="20" y="96" width="32" height="22"/><text class="s mono" x="36" y="112" text-anchor="middle">1</text>
<rect class="bx" x="56" y="96" width="32" height="22"/><text class="s mono" x="72" y="112" text-anchor="middle">0</text>
<rect class="bx" x="92" y="96" width="32" height="22"/><text class="s mono" x="108" y="112" text-anchor="middle">0</text>
<rect class="bx" x="128" y="96" width="32" height="22"/><text class="s mono" x="144" y="112" text-anchor="middle">0</text>
<rect class="bxa" x="164" y="96" width="32" height="22"/><text class="s mono" x="180" y="112" text-anchor="middle">1</text>
<rect class="bx" x="200" y="96" width="32" height="22"/><text class="s mono" x="216" y="112" text-anchor="middle">0</text>
<rect class="bx" x="20" y="120" width="32" height="22"/><text class="s mono" x="36" y="136" text-anchor="middle">0</text>
<rect class="bxa" x="56" y="120" width="32" height="22"/><text class="s mono" x="72" y="136" text-anchor="middle">1</text>
<rect class="bx" x="92" y="120" width="32" height="22"/><text class="s mono" x="108" y="136" text-anchor="middle">0</text>
<rect class="bx" x="128" y="120" width="32" height="22"/><text class="s mono" x="144" y="136" text-anchor="middle">0</text>
<rect class="bx" x="164" y="120" width="32" height="22"/><text class="s mono" x="180" y="136" text-anchor="middle">0</text>
<rect class="bxa" x="200" y="120" width="32" height="22"/><text class="s mono" x="216" y="136" text-anchor="middle">1</text>
<rect class="bx" x="20" y="144" width="32" height="22"/><text class="s mono" x="36" y="160" text-anchor="middle">0</text>
<rect class="bx" x="56" y="144" width="32" height="22"/><text class="s mono" x="72" y="160" text-anchor="middle">0</text>
<rect class="bxa" x="92" y="144" width="32" height="22"/><text class="s mono" x="108" y="160" text-anchor="middle">1</text>
<rect class="bx" x="128" y="144" width="32" height="22"/><text class="s mono" x="144" y="160" text-anchor="middle">0</text>
<rect class="bx" x="164" y="144" width="32" height="22"/><text class="s mono" x="180" y="160" text-anchor="middle">0</text>
<rect class="bx" x="200" y="144" width="32" height="22"/><text class="s mono" x="216" y="160" text-anchor="middle">0</text>
<rect class="bx" x="20" y="168" width="32" height="22"/><text class="s mono" x="36" y="184" text-anchor="middle">0</text>
<rect class="bx" x="56" y="168" width="32" height="22"/><text class="s mono" x="72" y="184" text-anchor="middle">0</text>
<rect class="bx" x="92" y="168" width="32" height="22"/><text class="s mono" x="108" y="184" text-anchor="middle">0</text>
<rect class="bxa" x="128" y="168" width="32" height="22"/><text class="s mono" x="144" y="184" text-anchor="middle">1</text>
<rect class="bx" x="164" y="168" width="32" height="22"/><text class="s mono" x="180" y="184" text-anchor="middle">0</text>
<rect class="bx" x="200" y="168" width="32" height="22"/><text class="s mono" x="216" y="184" text-anchor="middle">0</text>
<text class="s m" x="20" y="212">L bases → L × 4 floats (N is all zeros)</text>
<text class="h" x="280" y="48">6-mer counts</text>
<rect class="bx" x="280" y="58" width="180" height="30" rx="5"/>
<text class="s mono" x="370" y="78" text-anchor="middle">4^6 = 4,096 slots</text>
<rect class="bx" x="280" y="100" width="20" height="24"/><text class="s mono" x="290" y="117" text-anchor="middle">0</text>
<rect class="bx" x="302" y="100" width="20" height="24"/><text class="s mono" x="312" y="117" text-anchor="middle">0</text>
<rect class="bxa" x="324" y="100" width="20" height="24"/><text class="s mono" x="334" y="117" text-anchor="middle">3</text>
<rect class="bx" x="346" y="100" width="20" height="24"/><text class="s mono" x="356" y="117" text-anchor="middle">0</text>
<rect class="bx" x="368" y="100" width="20" height="24"/><text class="s mono" x="378" y="117" text-anchor="middle">0</text>
<rect class="bxa" x="390" y="100" width="20" height="24"/><text class="s mono" x="400" y="117" text-anchor="middle">1</text>
<rect class="bx" x="412" y="100" width="20" height="24"/><text class="s mono" x="422" y="117" text-anchor="middle">0</text>
<rect class="bx" x="434" y="100" width="20" height="24"/><text class="s mono" x="444" y="117" text-anchor="middle">0</text>
<text class="s m" x="280" y="148">sparse: most windows use few k-mers</text>
<text class="s m" x="280" y="184">also: GC content, conservation,</text>
<text class="s m" x="280" y="202">ATAC / histone tracks, motif hits</text>
<text class="s m" x="20" y="244">A sequence model consumes a matrix,</text>
<text class="s m" x="20" y="262">never the letters themselves.</text>
</svg>
<figcaption>Two encodings of the same string: a dense one-hot matrix (one 1 per column) and a sparse k-mer count vector whose length grows as 4^k.</figcaption>
</figure>

Feature choices, in the order they usually appear:

- **One-hot** (L × 4): exact, no information lost, but very long and no notion of "similar base".
- **k-mer counts** (4^k): captures local words; 6-mers = 4,096, 9-mers = 262,144. Sparse and lossy at long k.
- **Learned embeddings**: a conv stem learns motifs directly from one-hot; DNA language models (DNABERT, Nucleotide Transformer, HyenaDNA, Evo) learn contextual embeddings on top.
- **Experimental tracks**: ATAC-seq, ChIP-seq, histone marks, conservation scores, gene annotations - the features ENCODE spent a decade producing.
- **Task-specific labels**: eQTLs, MPRA activity, ClinVar pathogenic variants.

The modeling tension: regulatory elements can be 100 kb away from the gene they control, so the model must be both local (motifs, base pairs) and long-range (enhancer-promoter). That is exactly the conv-stem-then-transformer design Enformer landed on. Pure attention on 200 kb costs O(L²); pure convolution cannot see far enough without a deep stack. Hybrids, dilated convs, state-space models (Hyena, Mamba) and sparse attention are all attempts to buy long context cheaply.

## Gene expression prediction

The task: given a DNA window and a cell type, predict the measured expression or chromatin profile.

**Lineage:**
1. **DeepSEA (2015)** - 1-D conv over one-hot, sigmoid over many chromatin tracks, trained on ENCODE. Variant effects by in-silico mutagenesis.
2. **Basenji / Basenji2 (2018)** - dilated convolutions over ~131 kb, 128 bp bins, multi-task regression on CAGE and chromatin tracks. Effective reach ~20 kb.
3. **Enformer (2021)** - conv stem + transformer blocks over ~196 kb, 896 bins of 128 bp, 5,313 human tracks. Reach ~100 kb.
4. **BPNet (2021)** - base-resolution profile prediction for TF binding; interpretation of motif syntax.
5. **AlphaGenome (2025)** - unified multi-modality model in the same lineage.

**What the numbers mean.** Enformer's output is a tensor of shape (896, 5,313): one value per 128 bp bin per track. That is 4.76 million predicted numbers per 200 kb window. The loss is a Poisson or MSE-on-log-counts objective per track, and the evaluation is Pearson correlation across bins, per track, on held-out chromosomes.

**Why 128 bp bins?** Experimental tracks (CAGE, ChIP) are often binned or low-resolution, and pooling reduces the sequence length 128× before the expensive transformer. The trade-off: the model cannot resolve a single TF footprint at the output; base-resolution needs a different head (BPNet).

**Variant effect prediction.** Run the model on the reference and alternate sequence, subtract the tracks, and you get a predicted expression change for every SNP. Enformer outperformed the best CAGI5 team on this task without extra training. This is the bridge to genetics: fine-mapping, eQTL colocalization, MPRA validation.

**Where it goes wrong.** Correlation on held-out chromosomes can be high while the model uses shortcuts (GC content, mappability, promoter proximity). A good sanity check is evaluating on genes/regions with shuffled labels, checking whether the predicted enhancer-promoter contacts match Hi-C/contact maps, and testing whether the *variant effects* (not just the tracks) correlate with MPRA.

## Gene expression predictor end-to-end

This is the full pipeline, not just the model.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="End-to-end gene expression predictor: DNA one-hot plus ATAC and cell type go into a conv-transformer, which outputs 896 bins by 5,313 tracks; the output is compared with CAGE or RNA-seq targets by a Poisson or MSE loss, then evaluated on held-out chromosomes and with variant-effect tests.">
<defs><marker id="d435ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Expression predictor, end to end</text>
<rect class="bxa" x="20" y="40" width="280" height="40" rx="6"/>
<text class="s mono" x="160" y="65" text-anchor="middle">DNA one-hot + ATAC + cell type</text>
<text class="s m" x="320" y="65">L × 4 (+ tracks)</text>
<path class="ln" d="M160,80 V100" marker-end="url(#d435ca)"/>
<rect class="bxa" x="20" y="104" width="280" height="40" rx="6"/>
<text x="160" y="129" text-anchor="middle">conv stem → transformer</text>
<text class="s m" x="320" y="129">128 bp bins</text>
<path class="ln" d="M160,144 V164" marker-end="url(#d435ca)"/>
<rect class="bxo" x="20" y="168" width="280" height="40" rx="6"/>
<text class="s mono" x="160" y="193" text-anchor="middle">896 bins × 5,313 tracks</text>
<text class="s m" x="320" y="193">log1p expression</text>
<path class="ln" d="M160,208 V228" marker-end="url(#d435ca)"/>
<rect class="bx" x="20" y="232" width="280" height="40" rx="6"/>
<text x="160" y="257" text-anchor="middle">loss: Poisson / MSE on log counts</text>
<rect class="bx" x="320" y="168" width="140" height="40" rx="6"/>
<text class="s mono" x="390" y="185" text-anchor="middle">CAGE / RNA-seq</text>
<text class="s mono" x="390" y="201" text-anchor="middle">targets</text>
<path class="la" d="M320,188 H304" marker-end="url(#d435ca)"/>
<path class="ln" d="M160,272 V292" marker-end="url(#d435ca)"/>
<rect class="bxo" x="20" y="296" width="440" height="42" rx="6"/>
<text class="s mono" x="240" y="313" text-anchor="middle">eval: held-out chromosomes · Pearson per track</text>
<text class="s mono" x="240" y="329" text-anchor="middle">variant effect vs MPRA / eQTL</text>
</svg>
<figcaption>The model is one box in the middle. The pipeline around it - targets, loss, honest splits, variant-level evaluation - decides whether the result means anything.</figcaption>
</figure>

The steps, with the decisions that matter:

1. **Data collection.**
   - Genome sequence (GRCh38) + gene annotation (GENCODE).
   - Expression targets: CAGE (cap analysis, promoter-level), RNA-seq (gene-level), ATAC/ChIP (regulatory), or single-cell counts.
   - Cell types: one-hot, or a learned embedding, or a separate track per cell type.
2. **Preprocessing.**
   - One-hot encode the window (L × 4); N → all zeros.
   - Bin the targets to the output resolution (128 bp), `log1p` transform, normalize per track.
   - Mask low-coverage bins; filter tracks with too few nonzero bins.
3. **Splitting (the step that decides credibility).**
   - Random bin splits leak: neighboring bins overlap almost completely.
   - Use held-out chromosomes (Enformer's approach), or held-out genes, or held-out individuals.
   - For variants: hold out whole linkage-disequilibrium blocks.
4. **Model.**
   - Conv stem for local motifs → pooling → transformer for long range → per-bin per-track head.
   - Multi-task by default: sharing representations across tracks is the main regularizer.
   - Loss: Poisson/NB for counts, MSE/Huber on log counts for continuous tracks.
5. **Evaluation.**
   - Track level: Pearson/Spearman across bins, per track; report the distribution, not the mean.
   - Region level: gene expression correlation for held-out genes.
   - Variant level: correlation of predicted effect with MPRA/eQTL; AUPRC for prioritizing causal variants.
   - Sanity: label shuffling, GC-content-only baseline, and a "predict the mean track" baseline.
6. **Interpretation & deployment.**
   - Saliency / in-silico mutagenesis / motif discovery, validated by MPRA.
   - Downstream: fine-mapping, enhancer prioritization, noncoding variant triage.

**The single-cell version of "expression prediction".** Instead of predicting tracks from DNA, you predict the transcriptome response to a perturbation:

- **Perturb-seq** (Dixit et al., Cell 2016): pool CRISPR perturbations, read out with scRNA-seq, get a transcriptome per perturbed cell.
- **GEARS** (Roohani et al., Nat Biotechnol 2024): predicts perturbation responses by combining a gene-ontology graph with perturbation embeddings; evaluated on seen/unseen perturbations.
- **Foundation models**: Geneformer and scGPT pretrain on tens of millions of cells, then fine-tune for cell-type annotation, perturbation prediction or gene-network inference.
- **Caveat**: a 2023 benchmark of zero-shot use found that these models often fail to beat simple baselines without fine-tuning. The lesson repeats - a strong pretraining story is not evidence without a task-specific evaluation.

## Single-cell clustering

A scRNA-seq experiment gives a matrix X of shape (cells, genes), sparse, with entries that are counts. The goal is to group cells by type/state without labels.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Single-cell clustering pipeline: cells by genes counts, QC, normalization and log1p, 2,000 highly variable genes, PCA to 50 components, a k-nearest-neighbor graph, Leiden clustering at resolution 1, UMAP and marker genes, then evaluation with ARI and NMI. Batch integration with Harmony or scVI happens before the graph.">
<defs><marker id="d435da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">From counts to clusters</text>
<rect class="bxa" x="20" y="38" width="300" height="34" rx="6"/>
<text class="s mono" x="170" y="59" text-anchor="middle">cells × genes count matrix (sparse)</text>
<text class="s m" x="336" y="59">~10k cells × 20k genes</text>
<path class="ln" d="M170,72 V88" marker-end="url(#d435da)"/>
<rect class="bx" x="20" y="92" width="300" height="34" rx="6"/>
<text class="s mono" x="170" y="113" text-anchor="middle">QC → normalize 1e4 → log1p</text>
<text class="s m" x="336" y="113">mito %, min genes</text>
<path class="ln" d="M170,126 V142" marker-end="url(#d435da)"/>
<rect class="bx" x="20" y="146" width="300" height="34" rx="6"/>
<text class="s mono" x="170" y="167" text-anchor="middle">2,000 HVG → PCA 50</text>
<text class="s m" x="336" y="167">Harmony / scVI here</text>
<path class="ln" d="M170,180 V196" marker-end="url(#d435da)"/>
<rect class="bx" x="20" y="200" width="300" height="34" rx="6"/>
<text class="s mono" x="170" y="221" text-anchor="middle">kNN graph (k=15) → Leiden</text>
<text class="s m" x="336" y="221">resolution 1.0</text>
<path class="ln" d="M170,234 V250" marker-end="url(#d435da)"/>
<rect class="bx" x="20" y="254" width="300" height="34" rx="6"/>
<text class="s mono" x="170" y="275" text-anchor="middle">UMAP + marker genes → annotate</text>
<text class="s m" x="336" y="275">CD3D, CD19, ...</text>
<text class="s m" x="20" y="308">evaluate: ARI / NMI vs labels, batch mixing, marker coherence</text>
</svg>
<figcaption>The standard graph-based workflow. The clustering happens on the kNN graph in PCA space; UMAP is only the picture at the end.</figcaption>
</figure>

**Why a graph?** Cells are points in ~50-D space after PCA. A kNN graph turns geometry into topology: each cell connects to its 15 nearest neighbors. Leiden then finds densely connected communities in that graph by optimizing modularity (with a resolution parameter). This is the same community-detection idea used for social networks, applied to cells.

**The choices that matter:**

- **Normalization**: total-count scaling (`1e4`) + `log1p` is the default; it stabilizes variance. Alternatives: analytic Pearson residuals (sctransform), or letting scVI learn the count distribution.
- **HVG selection**: 2,000-3,000 genes; including all 20k genes mostly adds noise. Use `seurat_v3` (variance-stabilizing) or `cell_ranger` flavor.
- **PCA components**: 30-50; more is not always better. Look at the elbow/variance ratio.
- **k for the graph**: 10-30; too small fragments clusters, too large merges them.
- **Resolution**: the main knob. 0.4 → few broad types, 1.0 → standard, 2.0 → subtypes. Always check marker genes, not just the picture.
- **Batch integration**: Harmony (iterative clustering + correction), scVI (probabilistic), BBKNN (graph-level). Integrate when the same cell type differs by donor/protocol; over-integration erases real biology.

**Evaluation without labels**: silhouette score, modularity, marker-gene enrichment, and stability under resampling. **With labels**: adjusted Rand index (ARI) and normalized mutual information (NMI). ARI corrects for chance agreement, which is why it is preferred over raw accuracy.

**Annotation**: cluster markers (CD3D = T cells, CD19/MS4A1 = B cells, LYZ = monocytes), then label transfer from a reference atlas or a foundation model embedding. The cluster is a hypothesis; the marker is the evidence.

## Trajectory inference

Clustering gives discrete types. Many biological processes are continuous: differentiation, cell cycle, immune activation, disease progression. Trajectory inference orders cells along that continuum.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A branching trajectory: cells start at a root with pseudotime 0, pass a branch point, and end at two tips with pseudotime 1. Below, a PAGA graph connects clusters with edges weighted by connectivity, and RNA velocity gives each cell a direction from unspliced and spliced counts.">
<defs><marker id="d435ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Ordering cells in time</text>
<path class="gr" d="M50,170 H200"/>
<path class="gr" d="M200,170 C260,170 300,110 380,90"/>
<path class="gr" d="M200,170 C260,170 300,230 380,250"/>
<circle class="fa" cx="50" cy="170" r="6"/>
<circle class="fa" cx="90" cy="170" r="6"/>
<circle class="fm" cx="130" cy="170" r="6"/>
<circle class="fm" cx="170" cy="170" r="6"/>
<circle class="fa" cx="200" cy="170" r="7"/>
<circle class="fm" cx="250" cy="164" r="6"/>
<circle class="fm" cx="300" cy="124" r="6"/>
<circle class="fo" cx="380" cy="90" r="7"/>
<circle class="fm" cx="250" cy="176" r="6"/>
<circle class="fm" cx="300" cy="216" r="6"/>
<circle class="fo" cx="380" cy="250" r="7"/>
<text class="s mono m" x="30" y="196">root t=0</text>
<text class="s mono m" x="182" y="196">branch</text>
<text class="s mono ok" x="392" y="86">tip t=1</text>
<text class="s mono ok" x="392" y="254">tip t=1</text>
<text class="s m" x="20" y="286">PAGA: clusters as nodes, connectivity as edge weight</text>
<circle class="bxa" cx="80" cy="320" r="18"/><text class="s mono" x="80" y="325" text-anchor="middle">C1</text>
<circle class="bxa" cx="170" cy="302" r="14"/><text class="s mono" x="170" y="307" text-anchor="middle">C2</text>
<circle class="bxa" cx="170" cy="342" r="14"/><text class="s mono" x="170" y="347" text-anchor="middle">C3</text>
<circle class="bxa" cx="262" cy="320" r="20"/><text class="s mono" x="262" y="325" text-anchor="middle">C4</text>
<path class="ln" d="M98,315 L156,304"/>
<path class="ln" d="M99,327 L156,338"/>
<path class="ln" d="M184,308 L244,316"/>
<path class="ln" d="M184,337 L245,326"/>
<text class="h" x="300" y="300">RNA velocity</text>
<text class="s m" x="300" y="320">u = unspliced, s = spliced</text>
<text class="s m" x="300" y="338">u/s ratio → direction per cell</text>
</svg>
<figcaption>Trajectory methods disagree on the details but share the output: an ordering (pseudotime), a topology (branches), and optionally a direction (velocity).</figcaption>
</figure>

**The method families:**

| Method | Core idea | Strength | Weakness |
|---|---|---|---|
| DPT (2016) | diffusion map + random-walk distance from root | simple, principled | one root, no explicit branches |
| Monocle (2014/2017) | MST, then reversed graph embedding (DDRTree) | classical, widely used | sensitive to noise; needs root |
| Slingshot (2018) | cluster → MST on centroids → principal curves | explicit lineages | depends on clustering |
| PAGA (2019) | connectivity graph between clusters | topology-preserving map | not a full pseudotime by itself |
| Palantir (2019) | diffusion maps + absorbing terminal states | fate probabilities | needs terminal states |
| scVelo (2020) | spliced/unspliced dynamics | direction from data | kinetic assumptions |
| CellRank (2022) | Markov chain over cells | combines velocity + trajectory | inherits input errors |

**Concepts you need:**

- **Pseudotime**: distance from a root cell along the graph, not real time. It is monotone in the process, not calibrated.
- **Root choice**: from a known stem/progenitor marker or the earliest sample. Everything downstream depends on it.
- **Branching**: a bifurcation is a cell state with two outgoing fates. Encode as a tree or a principal graph.
- **Fate probability**: the chance a cell ends in each terminal state (Palantir, CellRank).
- **Cyclic processes**: cell cycle has no root. Standard trajectory inference assumes a DAG, so cycles need special handling.

**Evaluation**: compare the inferred order with known collection time points, with held-out marker genes, or with a knockdown experiment. There is no ground-truth pseudotime; a benchmark suite (Open Problems in Single-Cell Analysis) exists precisely because metrics disagree.

## Medical imaging at cellular scale

Two very different "cellular scale" imaging problems share the same ML stack:

1. **Histopathology**: a whole-slide image (WSI) of stained tissue, gigapixels, where the objects are nuclei and cells.
2. **Spatial omics**: multiplexed images (proteins or RNA) where each pixel/spot carries tens to thousands of molecular measurements.

**Histopathology pipeline:**
- Tile the WSI into patches (256 × 256 or 512 × 512).
- Segment nuclei (U-Net, StarDist, HoVer-Net, Cellpose).
- Classify cell types and tissue regions.
- Aggregate patches to a slide-level prediction (attention MIL, transformers).
- Tasks: tumor detection, grading, mutation prediction, survival.

CAMELYON16 (JAMA 2017) is the reference point: in a challenge of hundreds of whole-slide images, deep-learning algorithms had AUCs from 0.556 to 0.994, and the best algorithm (AUC 0.994) performed significantly better than 11 pathologists in a time-limited simulation (mean AUC 0.810). The catch in the conclusion: the pathologists were rushed; against a pathologist with unlimited time the algorithm was comparable, not better. That is exactly the kind of caveat you must read.

**Multiplexed imaging:**
- **MIBI** (Nat Methods 2014): mass cytometry + ion beam, 32 proteins at subcellular resolution.
- **CODEX** (Cell 2018): DNA-barcoded antibodies, iterative cycles, dozens of markers.
- **MERFISH** (Science 2015): error-robust barcodes, 100-1,000 RNA species; whole-transcriptome panels later.
- **Visium**: barcoded spots (~55 µm, multiple cells) over a tissue section.
- **Xenium / MERFISH / CosMx**: subcellular RNA in tissue.

**What the models do**: cell segmentation, cell-type assignment, neighborhood analysis (is a T cell next to a tumor cell?), and spatial domain discovery (graph clustering of spots). The data is a point cloud with features plus coordinates - a graph problem wearing an image's clothes.

**Challenges**: staining and scanner variation (domain shift), gigapixel memory, few labeled slides, patch-level labels that are noisy (a slide label doesn't tell which patch was malignant), and the gap between a cell's appearance and its molecular state.

## Protein language models

A protein is a string over an alphabet of ~20 amino acids. Databases (UniRef, MGnify) hold hundreds of millions of sequences, so the NLP recipe transfers: tokenize residues, mask, predict, scale.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Two lanes. Top: a protein sequence is masked and passed through a protein language model to embeddings, and ESMFold turns that into a 3D structure. Bottom: AlphaFold takes a sequence, builds an MSA and pair representation, runs Evoformer with triangle updates, then invariant point attention to produce 3D coordinates and confidence; AlphaFold 3 replaces this with Pairformer and diffusion over molecules.">
<defs><marker id="d435fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Protein language model</text>
<rect class="bx" x="20" y="36" width="26" height="24"/><text class="s mono" x="33" y="53" text-anchor="middle">M</text>
<rect class="bx" x="50" y="36" width="26" height="24"/><text class="s mono" x="63" y="53" text-anchor="middle">K</text>
<rect class="bx" x="80" y="36" width="26" height="24"/><text class="s mono" x="93" y="53" text-anchor="middle">T</text>
<rect class="bxa" x="110" y="36" width="26" height="24"/><text class="s mono" x="123" y="53" text-anchor="middle">A</text>
<rect class="bx" x="140" y="36" width="26" height="24"/><text class="s mono" x="153" y="53" text-anchor="middle">Y</text>
<rect class="bx" x="170" y="36" width="26" height="24"/><text class="s mono" x="183" y="53" text-anchor="middle">G</text>
<text class="s m" x="210" y="53">… L residues</text>
<text class="s m" x="20" y="82">mask 15% → predict the residue</text>
<path class="ln" d="M120,86 V104" marker-end="url(#d435fa)"/>
<rect class="bxa" x="20" y="108" width="210" height="36" rx="6"/>
<text class="s mono" x="125" y="131" text-anchor="middle">transformer (ESM-2, 15B)</text>
<path class="la" d="M230,126 H250" marker-end="url(#d435fa)"/>
<rect class="bxo" x="254" y="108" width="206" height="36" rx="6"/>
<text class="s mono" x="357" y="131" text-anchor="middle">embedding L × d</text>
<rect class="bx" x="254" y="156" width="206" height="32" rx="6"/>
<text class="s mono" x="357" y="177" text-anchor="middle">ESMFold → 3D structure</text>
<text class="s m" x="20" y="166">single sequence, no MSA</text>
<text class="h" x="20" y="214">AlphaFold 2 / 3</text>
<rect class="bx" x="20" y="228" width="92" height="30" rx="5"/><text class="s mono" x="66" y="248" text-anchor="middle">sequence</text>
<rect class="bx" x="126" y="228" width="120" height="30" rx="5"/><text class="s mono" x="186" y="248" text-anchor="middle">MSA N_seq × L</text>
<rect class="bx" x="260" y="228" width="100" height="30" rx="5"/><text class="s mono" x="310" y="248" text-anchor="middle">pair L × L</text>
<path class="ln" d="M112,243 H120" marker-end="url(#d435fa)"/>
<path class="ln" d="M246,243 H254" marker-end="url(#d435fa)"/>
<path class="ln" d="M186,258 V276" marker-end="url(#d435fa)"/>
<path class="ln" d="M310,258 V276" marker-end="url(#d435fa)"/>
<rect class="bxa" x="20" y="280" width="220" height="38" rx="6"/>
<text class="s mono" x="130" y="304" text-anchor="middle">Evoformer: MSA + triangles</text>
<rect class="bxo" x="254" y="280" width="206" height="38" rx="6"/>
<text class="s mono" x="357" y="304" text-anchor="middle">IPA → 3D + pLDDT</text>
<path class="la" d="M240,299 H250" marker-end="url(#d435fa)"/>
<text class="s m" x="20" y="340">AF3: Pairformer → diffusion; DNA, RNA, ligands, ions</text>
<text class="s m" x="20" y="360">CASP14 median GDT 92.4 (AF2)</text>
</svg>
<figcaption>Same input (a sequence), two uses: a language model learns representations from raw sequences; a folding model adds evolutionary and geometric structure to reach coordinates.</figcaption>
</figure>

**The pretraining objective.** Masked language modeling: choose ~15% of residues, replace most with `[MASK]`, some with a random residue, some unchanged; predict the original. Loss = cross-entropy over 20+ classes. No labels needed, which is why the whole of UniRef is usable.

**What emerges.** ESM-1b's embeddings linearly separate secondary-structure classes and capture contact maps from attention. The scaling paper's claim is that structure and function emerge with scale - no 3-D supervision, just sequence statistics.

**What the embeddings are used for:**
- Structure prediction: ESMFold (LM + folding trunk), faster than MSA-based AF2 but often less accurate.
- Variant effect: zero-shot likelihood of a mutant vs wild type; used for clinical variant triage (ESM variants, AlphaMissense is a different approach).
- Function annotation, GFP design (ESM3 generated a bright fluorescent protein far from known ones), enzyme engineering.
- Inverse folding: ProteinMPNN takes backbone coordinates and generates sequences that fold back.

**The limits**: natural sequences are the training distribution, so designed proteins sit outside it; the model has no explicit physics; long proteins and complexes are harder; and a likelihood is not a mechanism. The TAPE benchmark exists to keep claims comparable.

## AlphaFold 2/3

AlphaFold 2 is the landmark application of attention and graph reasoning to a scientific problem. It is worth understanding as a system, not a leaderboard number.

**The problem.** Input: a sequence of L amino acids. Output: 3-D coordinates for every atom, plus confidence. The physical task is folding, but the information the model actually exploits is evolutionary: homologous sequences co-vary when two residues touch, so the MSA contains a shadow of the structure.

**AlphaFold 2 - the architecture:**

1. **Inputs.**
   - MSA: N_seq aligned sequences of length L (from JackHMMER/HHblits searches).
   - Pair representation: L × L, initialized from residue identities and relative positions.
   - Templates: known structures of homologs (optional).
2. **Evoformer (repeated blocks).**
   - MSA row attention (within a sequence) and column attention (across sequences at one position).
   - Pair updates: **triangle multiplicative update** (edge i→j and j→k update edge i→k) and **triangle attention** (attention around a triangle). These enforce the geometry of a distance graph: the triangle inequality is a hard constraint that attention alone doesn't know.
   - Outer product: MSA ↔ pair exchange.
3. **Structure module.**
   - **Invariant point attention (IPA)**: attention where queries/keys/values carry 3-D points in local frames, so scores are invariant to global rotation/translation while the update is equivariant.
   - Backbone frames (rotation + translation) updated iteratively; side-chain torsion angles predicted.
4. **Recycling**: the whole network runs a few times, feeding coordinates and representations back. Cheap accuracy.
5. **Losses & confidence**: FAPE on backbone frames, distogram, pLDDT (per-residue confidence 0-100), PAE (predicted alignment error between domains).
6. **Result**: CASP14 median GDT_TS 92.4; the confidence is calibrated enough to flag bad regions.

Why it worked: the pair representation is a learned distance graph, triangle updates respect geometry, IPA respects symmetry, and the MSA gives evolutionary couplings. Each piece is an inductive bias matched to the problem.

**AlphaFold 3 - what changed:**

- **Unified atoms**: proteins, DNA, RNA, ligands, ions and modified residues are all tokens with atoms.
- **Pairformer**: a simpler successor of the Evoformer that updates single and pair representations with attention, with the MSA summarized upstream. The paper frames it as simpler than the Evoformer.
- **Diffusion module**: instead of predicting frames directly, it starts from random atom positions and denoises, conditioned on the Pairformer representations. This is a generative model of coordinates.
- **Results**: far more accurate protein-ligand poses than docking, better protein-nucleic-acid predictions, better antibody-antigen than AF-Multimer 2.3.
- **Cost/benefit**: diffusion gives realistic geometry and uncertainty, but it can produce stereochemical violations and hallucinate ordered structure in disordered regions. It is not a substitute for experiment.

**The ecosystem:** RoseTTAFold (three-track), ColabFold (fast MSA search + free hosting), OpenFold (trainable open reproduction), AFDB (hundreds of millions of structures), and AlphaFold-Multimer for complexes. The 2024 Nobel Prize in Chemistry went to Hassabis and Jumper for protein structure prediction and to David Baker for protein design. The scientific impact: structure prediction became a commodity, which shifted biology toward the harder problems - dynamics, complexes, function, design.

## Biology AI challenges

A checklist to apply to any claim in this area:

- **Data.** Small n, large p, batch effects, missing labels, class imbalance, noise, privacy. Genomics has 3 billion features and often a few hundred samples.
- **Leakage.** Random splits leak because neighboring genomic windows, cells from the same donor, or patches from the same slide are nearly duplicates. Use chromosome/donor/slide/protein splits.
- **Distribution shift.** New tissue, new scanner, new species, new sequencing chemistry. A model that only works on its training distribution is a lookup table.
- **Metrics.** Correlation on tracks is not utility. A variant-effect model needs variant-level validation (MPRA, eQTL, clinical labels).
- **Interpretability.** Attention maps and saliency are hypotheses. Validate them with perturbation experiments.
- **Multimodality.** A cell has sequence, expression, chromatin, image and spatial position. Fusing them without losing signal is an open problem.
- **Wet-lab loop.** Assays are slow and expensive; the model is often the cheap part. Active learning and closed-loop design matter.
- **Safety and ethics.** Protein design is dual-use, genetic data identifies people, and clinical models need regulation and prospective trials.
- **Reproducibility.** Public code, weights, data splits and seeds. The field has improved (OpenFold, ColabFold) but many numbers are still unreproduced.

The pattern across all eight areas: the model is rarely the bottleneck now. The data, the split, the evaluation and the biological follow-up are.

## Code

A minimal DNA one-hot encoder plus a tiny track predictor, to show the tensor shapes:

```python
import torch, torch.nn as nn, torch.nn.functional as F
BASES = "ACGT"

def one_hot(dna):                      # (L,) -> (4, L)
    idx = torch.tensor([BASES.find(b) + 1 for b in dna])  # N -> 0
    return F.one_hot(idx, 5)[:, 1:].T.float()

model = nn.Sequential(
    nn.Conv1d(4, 128, 15, padding=7), nn.GELU(),
    nn.TransformerEncoderLayer(128, 8, batch_first=True),
    nn.Linear(128, 5313),               # one value per track per bin
)
x = one_hot("ACGT" * 500).unsqueeze(0)   # (1, 4, 2000)
print(model(x.transpose(1, 2)).shape)    # (1, 2000, 5313)
```

The single-cell workflow, in the same spirit:

```python
import scanpy as sc
adata = sc.read_10x_mtx("filtered_feature_bc_matrix/")   # cells x genes
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=50)
sc.pp.neighbors(adata, n_neighbors=15)
sc.tl.leiden(adata, resolution=1.0)
sc.tl.umap(adata)
sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon")
```

## Recall

1. Why does Enformer need transformer blocks instead of just more dilated convolutions?
2. Why is clustering done on the kNN graph rather than on the UMAP embedding?
3. What information does RNA velocity add that pseudotime alone does not have?
4. Why do triangle updates matter in AlphaFold's Evoformer?
5. Why can a DNA-track model with high held-out correlation still be useless for variant interpretation?

<details><summary>Answers</summary>

1. Dilated convolutions need many layers to reach 100 kb; transformers connect any two positions in one layer, so the receptive field (and the ability to model enhancer-promoter interactions) grows much faster.
2. UMAP preserves neighborhoods for display but distorts global distances and densities; the kNN graph in PCA space is the actual object Leiden optimizes. Clustering the 2-D picture gives unstable clusters.
3. Direction. Pseudotime gives an ordering along a tree but not which way is forward; velocity uses spliced/unspliced ratios to estimate the time derivative of each gene and thus points cells toward their future state.
4. The pair representation is a distance graph; triangle updates enforce that if i is close to j and j is close to k, i and k are constrained too. Attention alone has no such geometric prior.
5. Correlation on tracks can come from promoters, GC content or mappability, so the model may predict expression well while its *differences* under a SNP are wrong. Variant-level tests (MPRA, eQTL) check the effect, not the track.

</details>

## Sources

- Human genome (2001): https://www.nature.com/articles/35057062
- ENCODE (2012): https://www.nature.com/articles/nature11247
- GENCODE (2012): https://doi.org/10.1101/gr.135350.111
- DeepSEA (2015): https://www.nature.com/articles/nmeth.3547
- Basenji (2018): https://doi.org/10.1101/gr.227819.117
- Enformer (2021): https://www.nature.com/articles/s41592-021-01252-x · preprint full text: https://www.biorxiv.org/content/10.1101/2021.04.07.438649v1.full
- BPNet (2021): https://www.nature.com/articles/s41588-021-00782-6
- AlphaGenome (2025): https://deepmind.google/science/alphagenome/ · https://en.wikipedia.org/wiki/AlphaGenome
- Drop-seq (2015): https://doi.org/10.1016/j.cell.2015.05.002
- Seurat (2015): https://www.nature.com/articles/nbt.3192
- Scanpy (2018): https://genomebiology.biomedcentral.com/articles/10.1186/s13059-017-1382-0
- scVI (2018): https://www.nature.com/articles/s41592-018-0229-2 · docs: https://docs.scvi-tools.org/en/stable/user_guide/models/scvi.html
- Leiden (2019): https://www.nature.com/articles/s41598-019-41695-z
- UMAP (2018): https://arxiv.org/abs/1802.03426
- t-SNE (2008): https://www.jmlr.org/papers/v9/vandermaaten08a.html
- Monocle 2 (2017): https://www.nature.com/articles/nmeth.4402
- Slingshot (2018): https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-018-4772-0
- PAGA (2019): https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1663-x
- Palantir (2019): https://www.nature.com/articles/s41587-019-0068-4
- DPT (2016): https://www.nature.com/articles/nmeth.3971
- RNA velocity (2018): https://www.nature.com/articles/s41586-018-0414-6
- scVelo (2020): https://www.nature.com/articles/s41587-020-0591-3
- CellRank (2022): https://www.nature.com/articles/s41592-021-01346-6
- Cellpose (2021): https://www.nature.com/articles/s41592-020-01018-x
- HoVer-Net (2019): https://doi.org/10.1016/j.media.2019.101563
- MERFISH (2015): https://www.science.org/doi/10.1126/science.aaa6090
- CODEX (2018): https://doi.org/10.1016/j.cell.2018.07.010
- MIBI (2014): https://www.nature.com/articles/nmeth.2869
- CAMELYON16 / JAMA (2017): https://doi.org/10.1001/jama.2017.14585
- ESM-1b (2021): https://www.pnas.org/doi/10.1073/pnas.2016239118
- ESM-2 / ESMFold (2023): https://www.science.org/doi/10.1126/science.ade2574
- ESM-3 (2025): https://www.science.org/doi/10.1126/science.ads0018 · preprint: https://www.biorxiv.org/content/10.1101/2024.07.01.600583v1.full
- ProtTrans (2022): https://doi.org/10.1109/TPAMI.2021.3095381
- ProGen (2023): https://www.nature.com/articles/s41587-022-01618-2
- ProteinMPNN (2022): https://www.science.org/doi/10.1126/science.add2187
- RFdiffusion (2023): https://www.nature.com/articles/s41586-023-06415-8
- TAPE (2019): https://arxiv.org/abs/1906.08230
- AlphaFold 2 (2021): https://www.nature.com/articles/s41586-021-03819-2
- AlphaFold 3 (2024): https://www.nature.com/articles/s41586-024-07487-w
- RoseTTAFold (2021): https://www.science.org/doi/10.1126/science.abj8754
- ColabFold (2022): https://www.nature.com/articles/s41592-022-01488-1
- OpenFold (2024): https://www.nature.com/articles/s41592-024-02272-z
- AlphaFold DB: https://alphafold.ebi.ac.uk/
- Opportunities and obstacles for deep learning in biology (2018): https://royalsocietypublishing.org/doi/10.1098/rsif.2017.0387
- Scientific discovery in the age of AI (2023): https://www.nature.com/articles/s41586-023-06221-2
- Best practices for scRNA-seq (2019): https://www.embopress.org/doi/full/10.15252/msb.20188746
- Benchmark of batch correction (2020): https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1850-9
- Zero-shot foundation models in single cell (2023): https://www.biorxiv.org/content/10.1101/2023.10.16.561085

---

<!-- Continue appending research findings as we go -->
