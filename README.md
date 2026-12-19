# CoINA — Communication-Native Attention

A minimal, standalone **PyTorch implementation of communication-native attention** that separates query generation, private-state scoring, and attention aggregation. It includes a numerical equivalence test and a small, reproducible learning benchmark.

The implementation is based on the architecture introduced in:

> Cyril Shih-Huan Hsu and Chrysa Papagianni. **CoINA: Bridging Privacy and Performance in Multi-Domain Service Function Chain Partitioning with Communication-Native Attention.** arXiv:2612.14070, 2026. Accepted for publication at the 2027 IEEE International Conference on Computer Communications (INFOCOM). [Read the paper](https://arxiv.org/abs/2612.14070).

The name **CoINA** also draws inspiration from the ancient Greek word [*koinon*](https://en.wikipedia.org/wiki/Koinon) (κοινόν; plural *koina*, κοινά), meaning "something held in common." Historically, it referred to associations of communities cooperating toward shared objectives while retaining their autonomy. This reflects the design philosophy of CoINA: enabling autonomous entities to pursue common objectives through task-relevant communication and coordinated decision-making while maintaining control over their private information.

This repository isolates the attention mechanism from its original application. It contains no networking, service-chain, or reinforcement-learning dependencies. For simplicity, it implements **single-head scaled dot-product scoring only**.

## Contents

- [Installation](#installation)
- [How CoINA works](#how-coina-works)
- [Quick start](#quick-start)
- [PyTorch API](#pytorch-api)
- [Experiment 1: numerical equivalence](#experiment-1-numerical-equivalence)
- [Experiment 2: request-conditioned candidate selection](#experiment-2-request-conditioned-candidate-selection)
- [Results and interpretation](#results-and-interpretation)
- [Scope and limitations](#scope-and-limitations)
- [Citation and license](#citation-and-license)

## Installation

Python 3.10+ and PyTorch 2.6+ are required. The experiments were verified on Python 3.12 with PyTorch 2.6.0+cpu; no GPU or external dataset is necessary.

After downloading or cloning this repository:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (instead):
# .venv\Scripts\Activate.ps1

python -m pip install -e ".[plot]"
```

The `plot` extra installs Matplotlib to reproduce the figures. For the attention module alone, use `python -m pip install -e .`. If you want CPU-only PyTorch, install it first using `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## How CoINA works

In conventional cross-attention, the output depends on state-dependent keys and values:

```math
Y_{\mathrm{standard}} = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V_{\mathrm{state}}.
```

CoINA distributes the compatibility computation. Let $`B`$ be the batch size, $`N`$ the number of query tokens, $`M`$ the number of private-state providers, $`d`$ the query/key dimension, and $`d_v`$ the value dimension.

1. **Query provider:** an application-defined encoder produces $`Q=f_Q(X)`$ of shape $`(B,N,d)`$.
2. **Private-state providers:** each provider $`u`$ holds its private input $`s_u`$, encodes a key $`k_u=f_{K,u}(s_u)`$, and computes one compatibility logit for each query, $`\lambda_{i,u} = \frac{q_i^\top k_u}{\sqrt{d}}`$.

   Each provider returns only its logits, not its private input or encoded key. Encoders can be independently parameterized and accept heterogeneous private-state dimensions.

3. **Aggregator:** the receiver stacks the logits into $`\Lambda\in\mathbb{R}^{B\times N\times M}`$, normalizes across providers, and combines them with its locally stored trainable value matrix $`V\in\mathbb{R}^{M\times d_v}`$: $`A=\mathrm{softmax}_u(\Lambda),\qquad Y=AV`$.

   Each row $`v_u`$ is associated with a provider and is independent of its current private state. It is still learned by end-to-end training.

![How CoINA works: the query provider sends queries to private scorers, which return logits; the aggregator computes softmax weights and combines them with learnable values to produce the attention context.](assets/how-coina-works.gif)

For each sample, the query provider sends $`Nd`$ scalars to each private provider and each provider returns $`N`$ scalar logits. The state-independent value matrix never needs to be transmitted by the private providers. These counts describe the **forward computation only**, not training traffic.

The query provider and aggregator may be the same entity or different entities. In this implementation, all three roles are simulated in a single PyTorch process to make the architecture and gradients easy to inspect.

## Quick start

An example with two providers whose private states have different dimensions:

```python
import torch
from torch import nn
from coina import DomainScorer, LogitAggregator

# Dimensions: B=4 samples, N=3 requests, d=8, M=2 providers, dv=12.
B, N, d, dv = 4, 3, 8, 12

# Party 1: application-defined query encoder (no bias term).
query_encoder = nn.Linear(6, d, bias=False)

# Party 2: each provider owns its encoder and private state.
# The two providers need not use the same input dimension.
providers = nn.ModuleList([
    DomainScorer(nn.Linear(5, d, bias=False), attention_dim=d),
    DomainScorer(nn.Linear(9, d, bias=False), attention_dim=d),
])

# Party 3: learns state-independent values and aggregates the returned logits.
aggregator = LogitAggregator(num_domains=len(providers), value_dim=dv)

x = torch.randn(B, N, 6)
private_states = [torch.randn(B, 5), torch.randn(B, 9)]

# Only queries are made available to providers.
Q = query_encoder(x)                              # (4, 3, 8)

# Each provider returns its own compatibility logits.
local_logits = [
    provider(Q, state)                            # each (4, 3)
    for provider, state in zip(providers, private_states)
]
logits = torch.stack(local_logits, dim=-1)         # (4, 3, 2)

# Aggregator receives only the logits.
Y = aggregator(logits)                            # (4, 3, 12)
assert Y.shape == (B, N, dv)

# The scores and value dictionary are trainable end-to-end.
optimizer = torch.optim.AdamW(
    list(query_encoder.parameters())
    + list(providers.parameters())
    + list(aggregator.parameters()),
    lr=1e-3,
)
optimizer.zero_grad(set_to_none=True)
loss = Y.square().mean()  # replace with your application's downstream loss
loss.backward()
optimizer.step()
```

The query encoder is deliberately application-defined. Replace the encoders with neural networks suited to your inputs, as long as all queries and keys have the same attention dimension $`d`$. The output dimension $`d_v`$ may differ from $`d`$.

## PyTorch API

The reusable package is kept deliberately small in [`coina/attention.py`](coina/attention.py). Neither class is tied to a particular dataset or task.

| Component | Constructor | Input | Output |
|---|---|---|---|
| Query encoder | Any `nn.Module` | Application-defined input | `(B, N, d)` |
| `DomainScorer` | `(encoder, attention_dim)` | Queries `(B, N, d)`, private state accepted by encoder | Logits `(B, N)` |
| `LogitAggregator` | `(num_domains, value_dim)` | Stacked logits `(B, N, M)` | Context `(B, N, dv)` |

- A domain's encoder must produce exactly one key per sample, of shape `(B, d)`.
- Different domains can use different encoder architectures and private-state feature dimensions.
- The aggregator's trainable value dictionary is exposed as `aggregator.values` (shape `(M, dv)`).
- Domain order must be stable when stacking local logits: column `u` corresponds to row `u` of the value matrix.
- The core does not apply softmax at each provider. Normalization occurs jointly across providers at the aggregator.
- Standard PyTorch autograd, `state_dict()`, optimizers, and device/dtype transfers work normally when used within one process.
- The attention scorer itself is dot-product-only. A nonlinear private-state **encoder** is allowed; this is separate from the compatibility function.

## Experiment 1: numerical equivalence

Script: [`test_equivalence.py`](test_equivalence.py)

```bash
python test_equivalence.py
```

**Goal:** test whether centralized and distributed computation are numerically identical *when the scoring function and value matrix are identical*.

The test generates random queries and private states; constructs identical bias-free query and independently parameterized key projections; and uses the same learnable value dictionary in both paths.

- Centralized reference: PyTorch's `torch.nn.functional.scaled_dot_product_attention`.
- Distributed path: independent `DomainScorer` modules return logits to a `LogitAggregator`.

Both paths use the same inputs and weights. In addition to comparing the context tensors, the test compares parameter gradients using the same upstream gradient. It asserts closeness in float32 and float64 and exits nonzero if either check fails.

The recorded CPU results ([raw output](results/equivalence.txt)) are:

| Metric | Float32 | Float64 |
|---|---:|---:|
| Maximum absolute output error | 4.47e-08 | 2.22e-16 |
| Mean absolute output error | 6.89e-09 | 1.81e-17 |
| Maximum absolute parameter-gradient error | 4.77e-07 | 6.66e-16 |
| Result | Pass | Pass |

Minor floating-point differences are expected because the two implementations use different operation orders.

**Important:** this experiment establishes numerical equivalence when scoring functions and values are identical. It does **not** claim that CoINA with state-independent values is generally numerically equivalent to conventional cross-attention with state-dependent values. The compatibility function used in the original paper is a domain-local MLP rather than scaled dot-product scoring; it is not implemented here.

## Experiment 2: request-conditioned candidate selection

Script: [`benchmark_retrieval.py`](benchmark_retrieval.py)

**Goal:** examine how state-independent learnable values affect downstream classification performance and parameter count, without requiring the model to reconstruct private states.

### Synthetic dataset

For every sample, generate eight private states. Provider $`u`$ holds a random binary key $`k_u\in\{-1,+1\}^{20}`$ and an independently sampled eight-dimensional one-hot distractor $`p_u`$:

```math
s_u=[k_u;p_u]\in\mathbb{R}^{28}.
```

For each of two queries per sample:

1. Sample a ground-truth provider index $`u^{\ast}`$ uniformly.
2. Copy the selected provider's key and independently flip each bit with probability 0.22, producing $`\tilde{k}`$.
3. Append an independent eight-dimensional one-hot query distractor $`r`$, giving $`x=[\tilde{k};r]\in\mathbb{R}^{28}`$.

4. Use $`u^{\ast}`$ as the classification target.

The noisy key makes matching nontrivial, and distractors contain no information about the target. Fresh private states and corresponding queries are regenerated during training; the private-state distractors are sampled independently of the query distractors. Both models learn the compatibility relationship through the classification objective, rather than receiving Hamming distances or correct compatibility scores.

| Input or output | Shape |
|---|---|
| Query inputs | `(B, 2, 28)` |
| Private states | `(B, 8, 28)` |
| Projected queries | `(B, 2, d)` |
| Projected keys | `(B, 8, d)` |
| Attention logits | `(B, 2, 8)` |
| Attention context | `(B, 2, d)` |
| Classification logits | `(B, 2, 8)` |
| Ground-truth party indices | `(B, 2)` |

Uniform random guessing obtains 12.5% expected accuracy. A separate Bayes reference uses the known bit-flip distribution and ignores distractors. It predicts the most probable source domain using the original keys, achieving 86.35% on the fixed test set. This reference is not supplied to either learned model and is not a guaranteed upper bound on this finite sample.

### Model comparison

Both models use single-head scaled dot-product attention, the same bias-free linear query projection, the same type of independently parameterized bias-free two-layer key encoder (linear, ReLU, linear), and the same two-layer classification head. All weights are trained end-to-end on cross-entropy over target indices. The nonlinear **key encoder** should not be confused with the paper's MLP-based compatibility scorer; both experiments here use dot-product scoring.

| | Conventional cross-attention | CoINA |
|---|---|---|
| Query projection | Linear | Linear |
| Key encoder | Linear | Linear |
| Compatibility scoring | Centralized scaled dot product | Local scaled dot product |
| Values | State-dependent linear projection per provider | State-independent trainable vector per provider |
| Attention normalization | Over providers | Over collected logits |
| Downstream head | Same classifier | Same classifier |

In the conventional model, the private state is available to the centralized baseline to generate keys and values. In CoINA, the local state is given only to its corresponding scorer, and the aggregator consumes only logits. The training script simulates this mathematical boundary in one process.

### Training configuration

| Setting | Value |
|---|---|
| Domains / queries per sample | 8 / 2 |
| Key / distractor dimensions | 20 / 8 (on both sides) |
| Bit-flip probability | 22% |
| Hidden dimensions | 8, 16, 32, 64 |
| Training steps per configuration | 1,500 |
| Batch size | 96 samples |
| Optimizer | AdamW (learning rate 0.002, weight decay 0.0001) |
| Seeds | 0–9 |
| Held-out data | 8,192 samples / 16,384 query labels |
| Test-set seeds | 2027 for keys/noise, 3027 for query distractors |

The data streams are deterministically initialized separately from model parameters; each model sees the same sequence of training examples for the same run seed. All models and widths use one fixed, independently generated test set. Results are reported across ten seeds (80 training runs in total). The models use equal training steps and matching hidden widths, not identical parameter counts.

### Running the experiment

A quick smoke test (not a meaningful accuracy estimate):

```bash
python benchmark_retrieval.py --widths 8 --seeds 0 1 --steps 2 --batch-size 8 --output results/smoke.csv
```

Reproduce all 80 runs with their original settings (may take several minutes on CPU):

```bash
python benchmark_retrieval.py --model both --widths 8 16 32 64 --seeds 0 1 2 3 4 5 6 7 8 9 --steps 1500 --batch-size 96 --output results/benchmark_run.csv
python plot_results.py results/benchmark_run.csv --output results/accuracy_run
```

The default training settings are identical to the full command above. You can also use `--model standard` or `--model coina` to run a single architecture, and control CPU threads using `--threads`. Plotting requires both architectures and at least two complete seeds per width. The included reference results are stored separately and are not overwritten by default.

## Results

The included [seed-level CSV](results/benchmark.csv) contains all 80 measured training runs; each accuracy is a fraction between 0 and 1. Regenerate the figure directly from these recorded results without retraining:

```bash
python plot_results.py results/benchmark.csv --output results/accuracy_run
```

![Test accuracy by hidden dimension and actual parameter count; error bars are one sample standard deviation over ten training seeds.](results/accuracy_vs_parameters.png)

[Vector version (SVG)](results/accuracy_vs_parameters.svg)

Mean test accuracy ± sample standard deviation, in percent:

| Hidden dim. | Conventional | CoINA | CoINA − conventional (pp) |
|---:|---:|---:|---:|
| 8 | 35.12 ± 5.02 | 39.92 ± 3.42 | +4.80 |
| 16 | 62.02 ± 5.37 | 62.19 ± 5.31 | +0.17 |
| 32 | 77.03 ± 4.07 | 75.96 ± 1.98 | −1.07 |
| 64 | 82.63 ± 0.12 | 77.69 ± 2.38 | −4.94 |

Actual trainable parameter counts:

| Hidden dim. | Conventional | CoINA | Reduction |
|---:|---:|---:|---:|
| 8 | 4,528 | 2,736 | 39.6% |
| 16 | 10,200 | 6,616 | 35.1% |
| 32 | 25,000 | 17,832 | 28.7% |
| 64 | 68,424 | 54,088 | 21.0% |

## Scope and limitations

- This is a generic implementation of the communication-native **dot-product** mechanism, not the complete system in the paper.
- The communication boundary is simulated with separate PyTorch modules in one process; this code does not implement RPC, a distributed training protocol, secure aggregation, or cryptography. Remote deployment would need explicit transport and backward-gradient handling.
- The learning benchmark is a synthetic matching/selection problem with fixed providers, fixed training budgets, and unoptimized hyperparameters. It is meant to provide an educational and reproducible comparison, not replicate the paper's full experiments.
- The recorded results are CPU measurements from PyTorch 2.6.0+cpu. Small numerical or optimization differences may arise with other versions/hardware.

## Citation and license

Please cite the original paper if you use or build on this implementation:

```bibtex
@misc{hsu2026coina,
  title         = {CoINA: Bridging Privacy and Performance in Multi-Domain
                   Service Function Chain Partitioning with
                   Communication-Native Attention},
  author        = {Hsu, Cyril Shih-Huan and Papagianni, Chrysa},
  year          = {2026},
  eprint        = {2612.14070},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.14070}
}
```
The implementation is provided under the [MIT License](LICENSE).

Contact: [Cyril Shih-Huan Hsu](mailto:c.hsu@fz-juelich.de)
