# Joint RL Fine-Tuning of LLMs with Learnable KV Cache Compression

## Executive summary

A large body of recent work has made **KV cache memory** the primary bottleneck for long-context, high-throughput LLM inference, motivating a fast-growing literature on **KV cache compression** via (i) **architectural KV reduction** (e.g., MQA/GQA, cross-layer KV sharing, and latent-KV approaches), (ii) **quantization** (scalar and increasingly **vector quantization**), (iii) **token eviction / sparse cache policies**, and (iv) **low-rank/offloading** systems and memory managers. citeturn9view0turn2search2turn4search0turn13view1turn12view2turn1search3turn9view8

In parallel, the modern post-training stack for alignment and task optimization uses **reinforcement learning over LLM generations**, most commonly PPO with an explicit **KL-to-reference** penalty and additional reward shaping/normalization choices that critically affect stability. citeturn7search4turn7search2turn8search1turn13view3turn13view4

However, **directly combining RL fine-tuning with *learnable* KV cache compression where (a) compression parameters are trained jointly and (b) compression rate/cost is included in the RL objective** appears only weakly explored in the public literature: most KV methods are **training-free** inference techniques (e.g., KIVI, TurboQuant, GEAR, many eviction strategies), and the learnable KV papers typically do **separate training** for the compression component (e.g., LeanK) or change the attention architecture during pretraining/uptraining rather than integrating compression into an RL reward. citeturn9view0turn13view1turn3search1turn5search6turn2search1turn10view0

Technically, joint training is feasible, but the key design challenge is **mismatch between training-time attention (full-sequence) and inference-time incremental decoding (KV cache)**—you must ensure gradients and credit assignment reflect how compression affects future tokens. A clean solution is **compression-aware attention** in training (compress K/V before attention everywhere), optionally combined with **decode-mode rollouts** for on-policy RL, and a **Lagrangian/constrained RL** objective to manage memory bits/latency. citeturn7search2turn13view3turn15search0turn9view11

The most compelling novelty opportunities are: **differentiable compression-aware attention kernels**, **adaptive per-token/per-layer bit allocation**, **hierarchical KV (multi-tier + recurrent summaries)**, and **meta-learning a compression policy conditioned on prompt/task + decoding state**—all trained under **multi-objective or constrained RL** with explicit memory/latency budgets. citeturn16search0turn4search2turn4search1turn13view4


## Problem framing and system view

### Why KV compression and RL interact strongly

**KV caching** stores per-layer key/value activations from past tokens to avoid recomputing attention context during autoregressive decoding, but KV memory scales roughly linearly with sequence length and batch size and becomes a major bottleneck in long-context or high-throughput serving. citeturn2search2turn9view0turn1search3turn14view1

Separately, **RL fine-tuning** (RLHF-style or verifiable-reward RL) has a well-known tendency to change generation behavior in ways that affect inference cost—most notably, **outputs can become longer**, increasing decoding time and KV cache usage. citeturn9view11turn15search0

So joint optimization is natural: you want to maximize task/alignment reward *while paying for* (or respecting constraints on) **KV cache memory and/or latency**.

image_group{"layout":"carousel","aspect_ratio":"16:9","query":["transformer KV cache diagram autoregressive decoding keys values","grouped query attention multi query attention diagram KV cache reduction","vector quantization codebook diagram neural compression","LLM inference KV cache memory bottleneck GPU diagram"],"num_per_query":1}

### Target research problem (formalized)

We can model an RL rollout as generating tokens \(y_{1:T}\) given prompt \(x\), under a policy \(\pi_\theta\) (the LLM) and a **KV compression module** \(C_\phi\) applied to cached keys/values. The environment reward is a combination of:

- **Task/alignment reward**: \(R_\text{task}(x, y_{1:T})\) (e.g., preference model score; verifiable reward; tool-use success). citeturn7search4turn13view4  
- **Stability/regularization**: often a **KL penalty** to a reference model in PPO-style RLHF. citeturn7search4turn7search2  
- **Compression cost**: a differentiable or measurable proxy \(Cost_\text{KV}(C_\phi, x, y_{1:T})\), such as expected bits written to cache, cache residency, bandwidth, or decode latency.

The core request is: **learn \(\theta\) and \(\phi\) jointly**, and incorporate compression in the RL objective, preferably with rigorous constrained optimization.


## Literature survey of KV cache compression

This section emphasizes primary, recent work (≈2021–2026) and organizes methods by *what they compress*: **(A) structure/architecture**, **(B) precision (quantization)**, **(C) token/time sparsity (eviction/pruning)**, and **(D) low-rank/offloading/hierarchical memory**.

### Representative papers and what they contribute

The table below focuses on papers most relevant to “jointly learnable compression + training objectives,” while still covering core KV compression techniques used in practice.

#### KV cache compression papers (selection)

| Paper (year) | Core idea & method | Learnable? | Reported datasets / evals | Metrics reported | Relevance to joint RL + learnable KV |
|---|---|---:|---|---|---|
| **KIVI** (2024) citeturn9view0 | Training-free **2-bit asymmetric scalar quantization**: per-channel for K, per-token for V; hardware-friendly implementation. citeturn9view0turn0search20 | No (tuning-free) | Models incl. Llama/Falcon/Mistral; throughput evals on inference workloads. citeturn9view0turn0search20 | Peak memory reduction, throughput speedups, quality retention. citeturn9view0 | Strong baseline; shows K vs V quantization asymmetry that a learnable module could generalize. |
| **Coupled Quantization (CQ)** (2024) citeturn1search1turn1search9 | Extremely low-bit KV via **coupling channels** (entropy/interdependence) rather than independent scalar quantization. citeturn9view1 | No | LLM quality/throughput at very low bits; focuses on “1 bit per channel” regime. citeturn9view1turn1search9 | Quality vs compression; throughput. citeturn1search9 | Suggests “bits as scarce resource” framing useful for Lagrangian RL. |
| **TurboQuant** (ICLR 2026) citeturn13view1turn13view2 | **Online vector quantization** with random rotations; addresses **inner-product bias** via residual correction (QJL); data-oblivious. citeturn13view1 | No (algorithmic) | KV quantization + nearest-neighbor/search; reports “quality neutrality” around ~3.5 bits/channel. citeturn13view1 | Distortion/quality; retrieval metrics; bits/channel. citeturn13view1 | Shows that *vector* quantization can be practical for KV at scale; informative for learnable VQ modules. |
| **RotateKV** (2025) citeturn12view0turn12view1 | **Rotation-based** outlier-aware KV quantization; focuses on robustness at very low bits by reducing outliers and considering RoPE interactions. citeturn12view0 | No (tuning-free) | Wikitext-2 perplexity, GSM8K, LongBench-style long context and NIAH-type evals. citeturn12view0turn12view1 | PPL, downstream accuracy, memory reduction, speedup. citeturn12view0turn12view1 | Highlights “outliers + positional encoding” as key failure modes; suggests auxiliary metrics for RL reward constraints. |
| **GEAR** (2024) citeturn9view2turn3search1 | KV compression as **quantization + error recovery**: low-rank approximation of quantization error + sparse correction for outliers. citeturn3search1 | No (inference recipe) | Multiple models/datasets; emphasizes near-lossless at 4-bit and robustness at high ratios. citeturn3search1turn3search4 | Accuracy vs compression; throughput; peak memory. citeturn3search1 | Provides a composable baseline: “compression + learned residual corrector” is a natural joint-train target. |
| **Residual VQ for KV** (2024) citeturn9view7 | **Residual vector quantization** of K/V groups; learns codebook via EMA; minimal changes to compress K/V projections. citeturn9view7 | Codebook is learned (but often offline) | Focus on KV VQ; discusses relations to VQ and sparse autoencoders literature. citeturn9view7 | Quality vs rate at various residual depths. citeturn9view7 | Directly relevant: a codebook-based compressor can be made differentiable and co-trained with RL. |
| **CommVQ** (2025) citeturn9view6turn5search9 | **Additive quantization + lightweight encoder + codebook**, designed to respect RoPE commutativity for long-context inference. citeturn9view6 | Yes (encoder, codebook) | Long-context tasks; focuses on KV memory bottleneck and efficient decoding. citeturn9view6turn5search9 | Accuracy vs compression; runtime overhead. citeturn9view6 | One of the clearest templates for “learnable KV compression module” usable inside RL. |
| **NSNQuant** (NeurIPS 2025) citeturn13view0 | Calibration-free low-bit KV **vector quantization** via normalization/shift/normalize + Hadamard transform; single reusable codebook. citeturn13view0 | Typically not learned per-model (codebook reuse), but VQ structure | Reports strong 1–2 bit performance and throughput gains. citeturn13view0 | Throughput gains, quality retention across settings. citeturn13view0 | Motivates “distribution-shift robust” compression objectives and evaluation beyond one calibration set. |
| **MiniCache** (2024) citeturn10view4turn1search2 | Compress KV across **depth** (adjacent layer redundancy): disentangle magnitude/direction; merge/interpolate; token retention for distinct pairs. citeturn1search2 | No (training-free) | Multiple models (LLaMA-2/3, Phi-3, Mistral, Mixtral) and ShareGPT throughput tests. citeturn1search2turn10view4 | Compression ratio, throughput, memory footprint, near-lossless quality. citeturn1search2 | Suggests learnable “cross-layer sharing/gating” modules; also implies compression signals vary by depth. |
| **FastGen: Model tells you what to discard** (ICLR 2024) citeturn4search0turn14view1 | **Profile attention heads** & apply head-specific policies: evict long-range contexts for local heads, discard non-special tokens for special-token heads, etc. citeturn14view1 | Mostly no (profiling-based) | Multiple tasks; emphasizes negligible quality loss with reduced KV memory. citeturn4search0turn14view1 | Memory reduction; quality retention. citeturn14view1 | Close to RL: head-specific decisions resemble a policy; can be learned and rewarded. |
| **H2O** (NeurIPS 2023) citeturn9view5turn1search11 | KV eviction via **heavy hitters** + recency; formulated as dynamic submodular problem with guarantees. citeturn1search3 | No | OPT/LLaMA/GPT-NeoX across tasks; system throughput/latency comparisons. citeturn1search3turn1search11 | Throughput/latency; quality; “keep % heavy hitters”. citeturn1search3 | A strong non-learned baseline; also suggests sparse-cache kernels and how to measure “attention importance.” |
| **Compactor** (2025) citeturn4search1turn9view9 | Query-agnostic KV compression via **approx. leverage scores**; includes **context-calibrated compression**; releases vLLM-oriented kernels. citeturn4search1turn4search13 | No | LongBench + RULER tasks; models incl. Qwen2.5 and Llama 3.1 families. citeturn4search1 | KV memory reduction (avg), quality retention; calibration procedure. citeturn4search1 | Particularly relevant for evaluation protocols: “calibrate maximum compression per context” converts to a constraint signal. |
| **LaCache** (ICML 2025) citeturn4search2turn4search6 | Ladder-shaped pattern storing KV **across layers + time**, plus **iterative compaction** of older cache under fixed budget. citeturn4search2 | No | Perplexity (WikiText2/PG19), LongBench, NIAH. citeturn4search2turn4search14 | Quality vs fixed cache budget; continuous generation without OOM. citeturn4search2 | Directly aligns with constrained RL (“fixed cache budget”) and hierarchical cache ideas. |
| **ThinK** (ICLR 2025) citeturn10view5turn5search22 | **Query-driven channel pruning** of K cache (channel dimension redundancy); greedy selection to minimize attention weight loss. citeturn5search22 | No (criterion-driven) | Long-sequence datasets; integrates with KIVI for additive gains. citeturn10view5turn5search22 | Memory reduction, accuracy, compatibility with quantization. citeturn10view5 | Channel-pruning is a natural “continuous knob” for learnable gating + RL reward. |
| **LeanK** (2025) citeturn5search6turn0search5 | **Learned static channel mask** for K cache with two-stage training to satisfy sparsity ratio + alignment constraints. citeturn5search6 | Yes (mask learned) | Reports substantial K and some V memory reductions and decoding speedups. citeturn5search14turn5search6 | Memory reduction, speedup, accuracy retention. citeturn5search14 | One of the most relevant “learnable KV compression” priors; key comparison for novelty. |
| **ShadowKV** (2024/2025) citeturn9view8turn3search9 | System: **low-rank key storage + value offloading**; sparse reconstruction during decode; aims to avoid CPU offload latency pitfalls. citeturn9view8 | No | Long-context/high-throughput serving experiments. citeturn9view8turn3search9 | GPU memory footprint, latency/throughput, quality. citeturn9view8 | Shows a system-level “memory tiering” design space that RL could control (what to keep on GPU). |
| **OjaKV** (2025) citeturn11view2 | Online, context-aware **low-rank approximation** updated by Oja’s rule (stochastic PCA) during inference—no calibration/fine-tuning. citeturn11view2 | No | Focus on low-rank attention framing and adaptive subspaces. citeturn11view2 | Compression vs accuracy; runtime overhead. citeturn11view2 | Suggests a learnable “online adapter” approach; can be hybridized with RL (compression policy + subspace). |
| **LESS: recurrence + cache compression** (ICML 2024) citeturn16search0turn16search8 | Add a nearly free **constant-sized cache** (recurrence) alongside eviction-based methods to keep global access to old info. citeturn16search0 | No | Tasks needing recall of many tokens. citeturn16search0 | Quality vs cache budget. citeturn16search0 | Highly relevant to “hierarchical KV” and “summary memory” modules as learnable components. |
| **Cross-Layer Attention (CLA)** (NeurIPS 2024) citeturn10view0turn2search4 | Architectural KV reduction: share KV heads between adjacent layers; yields additional KV cache reduction beyond MQA. citeturn10view0 | Requires training | SlimPajama training; reports perplexity vs KV bytes/token Pareto. citeturn10view1turn10view0 | Validation perplexity vs KV bytes/token. citeturn10view1 | A strong “compression-by-design” baseline; helps separate what must be learned vs can be bolted-on. |
| **GQA uptraining** (2023) citeturn2search5turn2search1 | Uptrain multi-head checkpoints into MQA/GQA variants using small fraction of compute; interpolates quality vs KV head sharing. citeturn2search5 | Training required | Language model checkpoints; focuses on speed/quality. citeturn2search5turn2search1 | Quality vs inference speed; head-sharing factor. citeturn2search1 | Establishes “KV reduction can be trained” precedent; informs parameterization for learnable compression. |
| **MQA** (2019) citeturn3search0 | Decode efficiency via a single KV “write head” shared across query heads. citeturn3search0 | Training required | Seq2seq/translation setting. citeturn3search0 | Decode speed; quality. citeturn3search0 | Foundational KV-reduction mechanism; still relevant as baseline architecture. |
| **PagedAttention / vLLM** (2023) citeturn2search2turn2search10 | Memory management system: paging KV blocks to reduce fragmentation; enables higher throughput serving. citeturn2search2 | No | Serving benchmarks vs FasterTransformer/Orca. citeturn2search2turn2search10 | Throughput/latency; memory utilization. citeturn2search2 | Critical infrastructure baseline: KV compression must interact with paging/sparse layouts. |
| **DeepSeek-V2 (MLA)** (2024) citeturn12view2turn12view3 | Architectural KV reduction: cache a **latent vector** representing compressed KV; reports large KV cache reduction and throughput increases. citeturn12view2 | Training required | Reports long-context capability (128K); includes SFT and RL phases. citeturn12view2turn12view3 | KV reduction %, throughput, overall performance metrics. citeturn12view2 | Strong prior for “learnable KV compression integrated into the model”; joint RL+compression should compare against MLA-like designs. |

### Takeaways from the KV compression literature

**Quantization dominates recent KV compression** because it reduces both **storage** and (sometimes) **memory bandwidth** at decode time, and can be made hardware-friendly (KIVI) or information-theoretically motivated (TurboQuant). citeturn9view0turn13view1turn12view0

**Vector quantization is gaining traction** for KV caches because scalar quantization struggles at very low bits (outliers/bias), while VQ variants can trade compute for fidelity and provide more rate–distortion headroom (Residual VQ, CommVQ, NSNQuant, TurboQuant). citeturn9view7turn9view6turn13view0turn13view1

**Eviction/pruning methods** (H2O, FastGen, Compactor, LaCache, ThinK/LeanK, and many 2025–2026 variants) emphasize that “not all tokens or channels matter equally,” motivating **adaptive policies**—which are conceptually close to RL actions, even if the published methods are often heuristic or training-free. citeturn1search3turn14view1turn4search1turn4search2turn10view5turn5search6

**Architecture-level compressed KV** (MQA/GQA/CLA/MLA) provides large, clean wins but typically requires pretraining/uptraining or architectural changes; this becomes a key baseline question: can a *post-training* joint RL+compression method approach those benefits without full retraining? citeturn3search0turn2search5turn10view0turn12view2


## Learnable compression methods for KV caches

This section maps general “learnable compression” families to KV cache constraints: **online compression**, **low latency**, compatibility with **RoPE**, and ability to support **attention computation** without expensive decompression.

### Compression families and KV-specific considerations

#### Learnable quantization (scalar / groupwise)

A learnable scalar quantizer typically parameterizes per-group or per-channel **scale/zero-point** (or non-uniform bins) and uses straight-through estimators or soft quantization during training. While many KV quantizers are tuning-free, their analyses imply **systematic asymmetries** (K per-channel; V per-token) that are natural to turn into learnable parameterizations. citeturn9view0turn12view0turn13view3

Key KV-specific issues:
- **Inner-product bias** matters because attention uses dot products; TurboQuant explicitly addresses inner-product distortion/bias with residual correction. citeturn13view1  
- **Outliers** (especially in keys) dominate low-bit failure; RotateKV targets outlier structure and RoPE interactions. citeturn12view0turn12view1  

#### Learnable pruning / sparsification

Channel pruning of KV (ThinK) and learned channel masks (LeanK) suggest a path: learn **soft gates** \(g\in[0,1]\) per channel/head/layer (and optionally per token), then push sparsity with L0/L1 penalties or hard-concrete relaxations; at inference, compile into structured sparsity that the kernel can exploit. citeturn10view5turn5search6

KV-specific issues:
- Token-level sparsity creates **irregular memory access** patterns; Compactor explicitly releases kernels for non-contiguous sparse KV layouts, and vLLM’s paged memory system is a relevant substrate. citeturn4search1turn2search2  

#### Autoencoders / low-rank bottlenecks (learned or adaptive)

A “KV autoencoder” can be as simple as **linear low-rank projections** stored in cache, with on-the-fly reconstruction, aligning with MLA-style “latent KV” cache. citeturn12view3  
Alternatively, adaptive low-rank methods like OjaKV show that online-updated subspaces can be used without calibration data. citeturn11view2

KV-specific issues:
- Reconstruction cost must not nullify memory savings; ShadowKV and OjaKV focus on practical decode-time overheads. citeturn9view8turn11view2  

#### Vector quantization (VQ), residual VQ, additive quantization, product quantization (PQ)

Several KV compression methods now use VQ-style codebooks:
- Residual VQ for KV caches learns a codebook via EMA and compresses K/V groups. citeturn9view7  
- CommVQ uses additive quantization and explicitly considers RoPE-commutativity. citeturn9view6  
- TurboQuant is an online VQ/quantization approach rooted in source-coding theory and distortion-rate bounds. citeturn13view1turn13view2  
- NSNQuant aims to make VQ calibration-free by transforming distributions to be more standard-normal-like. citeturn13view0  

PQ-style constraints (“split vector into subvectors, quantize separately”) are attractive for KV because they enable **fast table-lookup inner products**—but RoPE and attention score correctness introduce constraints that recent methods handle explicitly (e.g., commutativity constraints; bias correction). citeturn9view6turn13view1

#### Learned hashing

Learned hashing is conceptually well-suited for **coarse retrieval of candidate tokens** in a large cache (“which cached tokens to attend to”), then performing accurate attention on a subset. This is functionally similar to systems that approximate attention scores and then gather top-K tokens; for example, A2ATS describes GPU-side codebook assignment and attention score approximation, followed by selective attention. citeturn5search21

### Candidate parameterizations for a jointly trained KV compressor

| Compressor type | Parameterization to learn jointly | Differentiability strategy | KV-specific benefits | KV-specific risks |
|---|---|---|---|---|
| Groupwise scalar quantizer | per-layer/head/group scales; optional learned rotation | STE / soft quantization during training | Simple; close to KIVI and many kernels | Inner-product bias; outliers; RoPE sensitivity citeturn13view1turn12view0 |
| Learned rotations / transforms | per-head orthogonal-ish transform; low-rank rotations | differentiable linear layers; constrain orthogonality | Reduces outliers; improves low-bit robustness | Adds matmul cost; may complicate fused kernels citeturn12view0 |
| Soft channel pruning | gates \(g_{l,h,d}\) or \(g_{l,h,d}(x)\) | hard-concrete, Gumbel-sigmoid, or L1+threshold | Real memory reduction if structured; aligns with ThinK/LeanK | Kernel support needed; stability if gates change rapidly citeturn10view5turn5search6 |
| Token eviction policy | keep-probabilities per token/layer/head | policy gradient (discrete) or continuous relaxations | Directly controls cache length | Irregular memory; may harm recall on long-context tasks citeturn1search3turn4search1turn4search2 |
| KV autoencoder / latent cache | learned encoder \(E_\phi\), decoder \(D_\phi\) | fully differentiable | Large compression; compatible with attention redesign | Decode-time reconstruction cost; mismatch vs existing checkpoints citeturn12view3turn9view8 |
| VQ / residual VQ / additive quantization | learned codebooks, assignment temperature, entropy model | straight-through + commitment; soft-to-hard anneal | Strong rate–distortion; explicit bits proxy via entropy | Codebook collapse; assignment instability under RL updates citeturn9view7turn9view6turn13view1 |


## RL for LLM fine-tuning and reward shaping

### RLHF-style pipelines and PPO

The canonical RLHF pipeline (as popularized by InstructGPT) performs (1) supervised fine-tuning from demonstrations, (2) reward model training from pairwise rankings, and (3) RL fine-tuning (often PPO) to maximize reward while staying close to a reference policy via a KL penalty. citeturn7search4turn10view2

PPO optimizes a clipped surrogate objective that allows multiple SGD epochs over on-policy samples while limiting destructive policy updates. citeturn7search2turn7search6

Open reproductions and engineering reports (e.g., “The N+ Implementation Details…”) emphasize that RLHF outcomes are extremely sensitive to implementation details (advantage estimation, normalization, clipping, KL control, entropy bonuses, etc.). citeturn8search1turn10view3

### Reward shaping and auxiliary rewards

Recent work has explicitly studied RLHF reward shaping and its interaction with instability and “reward hacking” failure modes, arguing for principles like **bounding rewards** and carefully managing thresholds. citeturn13view3turn9view12

Other recent work (TIPS) frames a turn-level shaping reward as potential-based shaping to improve long-horizon stability in tool-using/search-augmented settings, with strong empirical gains over PPO/GRPO baselines. citeturn13view4

These results matter for compression-aware RL because adding a compression penalty changes reward scale/shape; without care, it can:
- destabilize PPO’s critic/advantage estimates, or
- shift optimization toward pathological shortcuts (e.g., extremely short but unhelpful outputs).

### RL frameworks and tooling

Public RLHF tooling often uses libraries such as TRL from entity["company","Hugging Face","ml company, new york, us"], which implements PPO and other post-training variants and provides practical guidance on memory/distributed training integration. citeturn7search3turn7search7turn7search19


## Prior work combining compression with training objectives or RL

### Compression-aware training (non-RL) and architectural KV reduction

A major portion of KV memory savings comes from **changing attention structure** (MQA/GQA/CLA) or caching **latent compressed representations** (MLA), which requires training/uptraining and effectively bakes compression into the forward function rather than post-hoc compressing activations. citeturn3search0turn2search5turn10view0turn12view3

This matters for novelty assessment: a joint RL+compression system should compare against:
- “architecture change” baselines (GQA/CLA/MLA-like)  
- “inference-only compression” baselines (KIVI, TurboQuant, GEAR, FastGen, H2O, Compactor, LaCache) citeturn9view0turn13view1turn3search1turn14view1turn1search3turn4search1turn4search2turn12view2

### RL-based model compression (classical) vs “RL over KV compression”

Classic work uses RL to navigate compression design spaces (e.g., AMC automates compression/acceleration design decisions by RL), but these methods typically target **weights/architecture** rather than **activation caches** and do not integrate with RLHF reward models for language. citeturn6search3

Still, AMC-style framing is directly reusable: **compression decisions as actions** with reward trading off accuracy and efficiency.

### RL that explicitly penalizes inference cost (length / latency)

Several 2025–2026 “reasoning efficiency” RL papers incorporate **length penalties** or truncation-based constraints because response length increases inference cost and also increases RL rollout token cost. citeturn9view11turn15search0turn15search13

This is closely analogous to KV cache cost because KV size grows with output length and context, and indeed Lazy Length Penalties explicitly calls out increased **KV-cache usage** as a consequence of lengthening under RL. citeturn9view11

However, these works typically control *sequence length* rather than learning *representation-level KV compression parameters*, leaving a gap for “compression-aware RL” at the memory representation level.

### Constrained / multi-objective RLHF

Recent work explores constrained formulations of preference-based RLHF (e.g., constraints for safety/fairness). This supports the methodological legitimacy of treating “KV memory budget” as a constraint rather than an ad-hoc penalty. citeturn6search5

The key research opportunity is to transfer constrained-RLHF machinery to **compute/memory constraints** (cache bits, bandwidth, latency), where the constraint signals are measurable during rollout.


## Technical feasibility analysis for joint RL + learnable KV compression

### Where to insert learnable compression modules

There are four insertion points, each with different differentiability and systems implications:

**Cache write-time compression (most direct).**  
At each decode step and layer, after computing \(K_t, V_t\), apply \(C_\phi\) before storing. This matches inference reality and naturally defines a “bits written” cost. citeturn9view0turn2search2

**Cache read-time approximation (attention-score domain).**  
Compute approximate attention scores using compressed K representations (e.g., VQ/PQ lookup), then optionally refine on a subset—similar in spirit to approximate-and-gather pipelines. citeturn5search21turn4search1

**Compression-aware attention inside training forward pass (best gradient match without incremental decode).**  
During training (SFT or PPO update scoring), compute full-sequence attention but replace K/V with compressed versions \(K' = C_\phi(K)\), \(V' = C_\phi(V)\) before attention. This avoids step-by-step decode in the backward pass, but still teaches the policy to operate under compression noise.

**Architectural latent KV (MLA-like).**  
Replace KV cache storage with learned latent representations, with learned up/down projections; this is a larger architectural change but provides the cleanest “learned compression.” citeturn12view3

### Differentiability options

- **Fully differentiable transforms** (linear projections/autoencoders/low-rank): standard backprop is stable, but runtime overhead can be material. citeturn12view3turn9view8  
- **Quantization**: typically uses STE or soft quantization. TurboQuant shows that non-learned transforms can achieve excellent results, but learnable variants risk distribution shift and training instability. citeturn13view1turn13view0  
- **Discrete pruning/eviction**: either use (a) relaxations (hard-concrete, Gumbel-softmax), or (b) treat decisions as RL actions (policy gradient), which adds variance but may better reflect true discrete costs. citeturn1search3turn6search3turn6search5  

### Training stability risks specific to RL + compression

1. **Non-stationary forward pass**: PPO already struggles when the environment/reward changes; if KV compression parameters \(\phi\) change rapidly, the “effective MDP” changes, increasing PPO instability. This echoes reward-shaping sensitivity established in RLHF reward-shaping studies. citeturn13view3turn7search2  

2. **Credit assignment delay**: compression errors at time \(t\) influence token probabilities later; naive auxiliary losses that only measure reconstruction error may fail to align with downstream RL reward.

3. **Reward scaling and hacking**: adding a compression penalty changes reward scale and may create degenerate strategies (verbosity collapse, refusal-like behaviors, or “short but wrong”), directly connected to findings on reward shaping and constrained optimization in RLHF. citeturn13view3turn6search5turn15academia31  

### Memory/compute trade-offs and latency

A KV compressor is only useful if it reduces one or more of:
- **Peak GPU memory** (enables larger batch, longer context, fewer OOMs)  
- **Memory bandwidth per token** (improves decode throughput)  
- **Wall-clock latency** (especially at small batch sizes) citeturn9view0turn2search2turn12view0turn13view1turn9view8  

But it may add:
- compute overhead (encoding/decoding, rotations, codebook lookup)  
- kernel complexity (sparse layouts, dequantization paths)  
- engineering effort (custom CUDA/Triton kernels, paged memory integration) citeturn2search2turn4search1turn9view0turn13view1  

A practical joint-RL research plan should therefore report **both** algorithmic metrics (reward, perplexity) and **systems metrics** (tokens/s, KV memory GB, bandwidth proxies), as done in many KV papers (KIVI, RotateKV, ShadowKV, vLLM). citeturn9view0turn12view0turn9view8turn2search2


## Concrete joint training formulations and experimental design

### Joint objectives: multi-objective, constrained RL, and Lagrangians

Below are concrete formulations that directly implement “compression parameters learned jointly, and compression rate included in the RL reward.”

#### Weighted-sum reward augmentation (simplest)

Define a per-trajectory reward:
\[
R_\text{total} = R_\text{task}(x,y) \;-\; \beta \,\mathrm{KL}(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)) \;-\; \lambda \, Cost_\text{KV}(x,y;\phi)
\]

- \(\beta\) is standard in PPO-based RLHF to avoid drifting too far from a reference. citeturn7search4  
- \(Cost_\text{KV}\) can be expected bits written to cache, average bits/token, or measured decode latency proxy.  
- Reward shaping work suggests bounding or normalizing rewards to avoid instabilities and hacking, which becomes more important once cost terms are added. citeturn13view3turn9view12  

This is easy to implement but tuning \(\lambda\) is nontrivial and may not satisfy hard budgets.

#### Constrained RL with Lagrangian dual updates (recommended)

Solve:
\[
\max_{\theta,\phi}\; \mathbb{E}[R_\text{task}] \quad \text{s.t.}\quad \mathbb{E}[Cost_\text{KV}] \le B
\]

Use a Lagrangian:
\[
\mathcal{L}(\theta,\phi,\lambda) = \mathbb{E}[R_\text{task}] - \lambda(\mathbb{E}[Cost_\text{KV}] - B)
\]
and update \(\lambda\) online (primal-dual) to enforce the constraint.

This parallels constrained RLHF formulations studied for other constraints (fairness/safety), supporting the methodological validity of “cache budget as a constraint.” citeturn6search5

#### Rate–distortion-style objective for codebook compressors (VQ/PQ)

If the compressor supports an entropy model, approximate expected code length:
\[
Cost_\text{KV} \approx \sum_{t,l}\; \mathbb{E}[-\log_2 p_\phi(z_{t,l})]
\]
and add a distortion proxy relevant to attention:
- attention-logit error,  
- output-logit KL between compressed and uncompressed forward passes, or  
- perplexity loss under compression-aware teacher forcing.

This aligns with the rate–distortion perspective emphasized by TurboQuant and VQ-based KV methods. citeturn13view1turn9view7turn9view6turn13view0

### Practical cost definitions for KV cache compression

A robust RL reward needs a cost term that correlates with real serving constraints. Good candidates:

1. **Bits written per generated token** (exact for fixed-bit quantization; approximate for variable-bit/VQ with entropy).  
2. **Peak KV memory (GB)** during rollout (relevant for batch feasibility).  
3. **Bandwidth proxy**: bytes read from HBM per token (can be approximated from cache layout + sparsity and quantization).  
4. **Measured latency** (ms/token) in an instrumented decode loop (noisy but directly meaningful). citeturn2search2turn9view0turn12view0turn4search1turn9view8  

### Architecture and training-loop diagrams

#### System architecture (compressor inside attention)

```mermaid
flowchart TB
  X[Prompt tokens x] --> P[LLM policy πθ]
  P -->|prefill| KV0[Compute K,V per layer]
  KV0 --> C[Learnable KV compressor Cφ]
  C --> KV[Compressed KV cache (paged / sparse / quantized)]
  KV -->|decode step t| A[Attention using compressed KV]
  A --> Y[Next-token distribution]
  Y -->|sample| T[Generated tokens y1:T]
  T --> R[Reward: R_task - β KL - λ Cost_KV]
  R --> U[PPO update θ and φ]
```

#### Joint training loop (PPO-style)

```mermaid
flowchart LR
  D[Prompts batch] --> G[Rollout decode with Cφ active]
  G --> L[Logprobs, values, costs]
  L --> S[Compute advantages / returns]
  S --> O[PPO optimize θ,φ on surrogate objective]
  O --> K[Update dual λ (if constrained RL)]
  K --> D
```

### Experimental protocols (defaults + realistic baselines)

Because the user request leaves datasets/models open-ended, the following defaults are designed to be *standard, reproducible, and directly stress KV caches*.

#### Proposed default model/task suite

- **Base model sizes**: 7B and 13B class (one “mid-size,” one “large-enough” to stress KV).  
- **Context lengths**: 8K → 32K for development; 64K+ for stress tests (depending on model support).  
- **Tasks**:
  - Long-context understanding: **LongBench** and **RULER** families (retrieval + aggregation + multi-hop). citeturn16search3turn16search2  
  - “Needle-in-a-haystack” style probes (as used by many long-context papers, including RULER variants). citeturn16search2  
  - RLHF reproduction sanity check: TL;DR-style summarization pipelines (per open reproductions). citeturn8search1turn8search2  

#### Baselines (must include)

**No-compression baselines**
- SFT-only policy and PPO/RLHF policy (no KV compression). citeturn7search4turn8search1  

**Inference-only KV compression baselines (training-free)**
- KIVI; TurboQuant; RotateKV; GEAR; MiniCache; H2O; Compactor; LaCache; ShadowKV. citeturn9view0turn13view1turn12view0turn3search1turn10view4turn1search3turn4search1turn4search2turn9view8  

**Learnable KV baselines (not RL-joint)**
- LeanK (learned K-channel pruning) and CommVQ (learnable encoder+codebook). citeturn5search6turn9view6  

**Architecture baselines (if feasible)**
- GQA/CLA/MLA-like variants (or closest available checkpoints) to compare “post-training compression” vs “compression-by-design.” citeturn2search5turn10view0turn12view3  

### Ablations that isolate the contribution

| Ablation | What it tests | Expected insight |
|---|---|---|
| Train \(\theta\) only (freeze \(\phi\)) vs joint \(\theta,\phi\) | Whether compression parameters truly need co-training | If joint helps, the policy adapts to compression noise rather than only suffering it |
| Add cost as reward penalty vs constrained dual method | Penalty tuning vs principled budget satisfaction | Whether you can hit a strict KV budget reliably |
| Compression-aware full attention vs decode-mode cache compression during scoring | Training/inference mismatch | How much sequential decode is needed for correct gradients |
| Fixed-bit (e.g., 4-bit) vs adaptive bits (per-layer/token) | Benefit of adaptivity | Whether “adaptive compression” yields better Pareto frontier |
| Cost = bits vs cost = measured latency | Proxy accuracy | Whether bits is sufficient or latency needs direct inclusion |

### Hyperparameters and implementation details (practical defaults)

#### PPO/RLHF settings (starting points)

- PPO clip range: 0.2 baseline (adjust as needed) aligned with common PPO practice. citeturn7search2  
- KL coefficient \(\beta\): begin with conservative KL control per RLHF conventions; tune via maintaining target KL. citeturn7search4  
- Reward normalization/bounding: implement reward clipping or normalization consistent with reward-shaping guidance to avoid reward hacking / instability when adding cost terms. citeturn13view3turn9view12  

#### Compression curriculum (stability)

A widely effective pattern in compression and RL practice is **curriculum**:
- start with mild compression (e.g., 8-bit or 20% pruning),  
- gradually tighten toward target budget,  
- optionally use context-calibrated compression (Compactor-style) to avoid collapsing on “hard contexts.” citeturn4search1turn15academia31turn15search0  

This is strongly suggested by efficiency-RL literature where naive length penalties can destabilize training, motivating careful optimization recipes. citeturn15search0turn9view11  

#### Framework/hardware

- Training framework: TRL (PPO) is a practical baseline for RLHF-style pipelines. citeturn7search3turn7search19  
- Serving/inference measurement: vLLM (PagedAttention) is an appropriate substrate for realistic KV memory behaviors and fragmentation effects. citeturn2search2turn2search10  
- Hardware targets: A100/H100-class GPUs for throughput/long-context tests (TurboQuant and many KV papers report H100-style wins and long-context stress). citeturn13view1turn12view0turn9view0

### Evaluation metrics: what to report and why

| Metric group | Specific metrics | Why it’s necessary |
|---|---|---|
| Language quality (intrinsic) | Perplexity on standard corpora; validation loss | Sensitive to compression noise; used in CLA/MiniCache/RotateKV etc. citeturn10view1turn10view4turn12view0 |
| Long-context capability | LongBench score; RULER task scores | KV compression often fails first on long-context retrieval/aggregation. citeturn16search3turn16search2turn4search1 |
| RL performance | Task reward / RM score; win-rate vs baseline; success metrics | Primary objective of RL fine-tuning. citeturn7search4turn8search1turn13view4 |
| Compression rate | bits/value; bits/token; effective compression ratio; retained token %; retained channels % | Needed to plot Pareto frontier and enforce budgets. citeturn9view0turn13view1turn10view5turn5search6 |
| Attention fidelity | attention-logit error; top-k attention overlap; retrieval hit-rate for “salient tokens” | Helps understand failure modes beyond end-task score. citeturn13view1turn12view0turn1search3turn4search1 |
| Systems | tokens/sec; ms/token; peak GPU memory; batch size at fixed memory | Compression is ultimately a systems optimization. citeturn2search2turn9view0turn12view0turn9view8 |

### Suggested visualizations for analysis

1. **Pareto frontier:** task reward (or LongBench) vs KV bytes/token (or bits/token), similar in spirit to CLA’s perplexity vs KV bytes/token plots. citeturn10view1  
2. **Training curves:** reward, KL, cost, and entropy over RL steps; highlight stability regimes, referencing reward-shaping findings. citeturn13view3turn15search0  
3. **Compression allocation heatmaps:** per-layer bit-width or sparsity; compare to known depth effects (MiniCache’s depth redundancy). citeturn1search2turn10view4  
4. **Attention preservation:** top-k attention overlap vs compression; relate failures to outliers/RoPE issues (RotateKV) or inner-product bias (TurboQuant). citeturn12view0turn13view1  


## Novelty assessment and strategies to increase novelty

### What appears novel relative to prior art

Based on surveyed public work, the following combination appears underexplored:

- **Jointly learnable KV compression parameters** (\(\phi\))  
- **Optimized together with RL fine-tuning** of the policy (\(\theta\))  
- **With compression cost explicitly in the RL objective** (penalty or constraint)

Existing work typically covers only parts:
- training-free inference compression (KIVI, TurboQuant, GEAR, eviction methods) citeturn9view0turn13view1turn3search1turn1search3  
- learned KV compression but not integrated into RL reward (LeanK, CommVQ, MLA-like architectures) citeturn5search6turn9view6turn12view3  
- RL efficiency work penalizing length rather than compressing KV representations (DLER, Lazy Length Penalties, adaptive reward shaping) citeturn15search0turn9view11turn15academia31  

So a strong contribution is to **unify** these into a coherent constrained RL framework with a demonstrable **reward–compression Pareto improvement** over inference-only compression and over RL-only length penalties.

### How to push novelty further (high-value directions)

1. **Differentiable compression-aware attention kernels**  
Instead of compressing KV and then reconstructing, design attention that natively operates on compressed representations (e.g., additive quantization dot products; bias-corrected inner products), extending the motivations in TurboQuant/CommVQ. citeturn13view1turn9view6  

2. **Adaptive per-token / per-layer compression (policy-conditioned)**  
Learn a compressor that allocates bits/sparsity based on prompt type, layer depth, and decoding step—motivated by head/layer heterogeneity in FastGen and depth redundancy in MiniCache. citeturn14view1turn1search2  

3. **Hierarchical KV + recurrent summaries**  
Combine eviction/pruning with a constant-sized summary memory (LESS) and a ladder/hierarchical cache (LaCache), but make the summary writer and eviction policy learnable and trained under RL. citeturn16search0turn4search2turn1search3  

4. **Meta-learned compression policies**  
Treat compression controls (bit-widths, keep ratios) as a policy trained across tasks; use a higher-level optimizer to adapt compression to new tasks/contexts, echoing “policy over compression decisions” ideas from classical RL compression while targeting KV. citeturn6search3turn10view5turn4search1  

5. **Curriculum + dual control for stability**  
Leverage findings from RL efficiency/length-penalty work: progressively tighten constraints and use dual updates for budgets; include reward bounding/normalization per RLHF reward-shaping guidance. citeturn15search0turn13view3turn4search1  

### Key links (papers and implementations)

```text
KV cache compression (core):
- KIVI (ICML 2024): https://arxiv.org/abs/2402.02750
- TurboQuant (ICLR 2026): https://openreview.net/forum?id=tO3ASKZlok
- RotateKV (IJCAI 2025): https://www.ijcai.org/proceedings/2025/0690.pdf
- GEAR (2024): https://arxiv.org/abs/2403.05527
- FastGen / Adaptive KV compression (ICLR 2024): https://arxiv.org/abs/2310.01801
- H2O (NeurIPS 2023): https://arxiv.org/abs/2306.14048
- Compactor (2025): https://arxiv.org/abs/2507.08143
- LaCache (ICML 2025): https://arxiv.org/abs/2507.14204
- MiniCache (NeurIPS 2024): https://arxiv.org/abs/2405.14366
- LESS (ICML 2024): https://arxiv.org/abs/2402.09398
- CommVQ (2025): https://arxiv.org/abs/2506.18879
- LeanK (2025): https://arxiv.org/abs/2508.02215

RLHF / RL for LLMs (core):
- InstructGPT (NeurIPS 2022): https://arxiv.org/abs/2203.02155
- PPO (2017): https://arxiv.org/abs/1707.06347
- N+ RLHF PPO implementation details (2024): https://arxiv.org/abs/2403.17031
- Reward shaping to mitigate reward hacking in RLHF (2025): https://arxiv.org/abs/2502.18770
- Lazy length penalties for reasoning RL (2026): https://arxiv.org/abs/2505.12284
- DLER length-penalty RL recipe (2025): https://arxiv.org/abs/2510.15110

Systems substrate:
- vLLM / PagedAttention (2023): https://arxiv.org/abs/2309.06180
- TRL library docs: https://huggingface.co/docs/trl/en/index
```

