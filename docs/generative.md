# What is being optimized?

All models here are independent PyTorch implementations. Family names describe mechanisms, not identical implementations of the optimization schedules, baselines, or experiments in the linked papers. No assembly recordings, third-party weights or borrowed source code are required.

## Filtering, prediction, generation

For the [binary RTRBM](https://proceedings.neurips.cc/paper/2008/file/9ad6aaed513b73148b7d49f70afcfb32-Paper.pdf), `W` has shape `[hidden, visible]`, `U` has shape `[target, source]`, and `r` is a deterministic posterior mean. Each time step has its own normalization constant:

```text
B[0] = b_init                       A[t] = a
B[t] = b + U r[t-1]                 r[t] = sigmoid(B[t] + W v[t])
S(v) = A[t]·v + sum softplus(B[t] + W v)
log p(v[t] | prefix) = S(v[t]) - log Z(A[t], B[t])
```

The initial bias replaces `b` at the first step. `RBM` removes **both** the recurrent edges and the distinct initial bias. To hold the initial bias convention fixed for an ablation, start with an `RTRBM`, zero `U` under `torch.no_grad()` and set `U.requires_grad_(False)` before training. `visible_feedback=True` adds a second pathway from the previous hidden mean to the visible bias (the [2012 music formulation](https://icml.cc/2012/papers/590.pdf)). Each sequence begins from scratch, including during shuffled training. Do not mix recordings across a sequence boundary.

- `model(x)` filters the **observed** sequence. `reconstruct(x)` uses the current observation, including its effect on the current posterior. It is not a forecast or a likelihood. Plug-in decoders are not generally exact posterior expectations.
- `sample(batch_size, steps, k=10)` generates from scratch. `forecast(prefix, steps, k=10)` only returns new observations. At each new step a zero-initialized chain runs `k` hidden/visible Gibbs updates at fixed history, then the state advances **once**, using the generated observation. These are approximate draws; verify mixing for your application.
- `log_prob(x)` sums log densities/probabilities over time, returning one scalar per example. `loss(x, method='exact')` is mean negative log likelihood per frame. Exact normalization is exponential, explicitly size-limited, and for verification. A finite Gaussian density can exceed 1. Fractional binary inputs are accepted as mean-field training features for CD, not as exact observations.
- `loss(x, method='cd', k=1)` minimizes `mean(S(negative) - S(data))` with detached negative particles, but gradients through the **same observed history in both terms**. Autograd differentiates through the full deterministic recurrence. This scalar is a gradient surrogate, not NLL. Use `loss` directly with a custom optimizer if desired.
- `fit(x, method='pcd')` keeps a separate particle per training sequence and time position across epochs, including shuffled partial batches. This is a persistent approximation to a changing conditional distribution. Each call resets the optimizer and the persistent bank. `fit` uses Adam, global gradient clipping and returns one average objective per epoch. Save the constructor arguments alongside a `state_dict`; parameters alone do not describe the model or restore optimizer, data order and RNG state.

## Connectivity and temporal state

Use `temporal_lags=(1, 2, 4)` for independent terms `U[d] r[t-d]` when a history exists. For multiple lags `U` is `[lag index, target, source]`, in the supplied lag order. `recurrence='diagonal'` removes all cross-unit terms in U. It does not imply independent observed channels. A weight is not a causal effect.

The [structured model](https://proceedings.mlr.press/v32/mittelman14.pdf) shares a block mask between `W` and all `U` matrices. For a known graph use:

```python
import torch
from temporal_boltzmann import SRTRBM
model = SRTRBM(4, 2, visible_groups=[0, 0, 1, 1], hidden_groups=[0, 1],
               graph=torch.tensor([[1., 0.], [1., 1.]]))
```

Rows receive input from columns. The implementation accepts directed binary masks. Omit `graph` for trainable logistic gates, with diagonal gates fixed at one. Without group IDs, contiguous groups are assigned numerically, not estimated from anatomy. Use `model.memory.graph()` to see effective gates. `fit(..., graph_penalty=...)` shrinks off-diagonal logits toward −3 with an absolute penalty. This uses a fixed sigmoid slope; there is no temperature schedule. `sparsity='l1'`, `'squared_l1'` or `'group_lasso'` specifies, respectively, the entrywise L1 norm, sum of squared row L1 norms or sum of row L2 norms of effective W. Set **`penalty_weight` in fit** to apply this penalty. None is a sparsity penalty on U itself. Masks are dense operations, not sparse kernels.

`RNNRBM` uses a separate tanh RNN to drive both biases; `memory_size` need not match hidden width. `LSTMRTRBM` retains the direct recurrence and adds an LSTM readout, following the two paths in [Lyu et al., Eq. 4](https://ml.cs.tsinghua.edu.cn/~jun/pub/lstm-music.pdf). Here the bypass reads the observed frame. `recurrence='attention'` adds a causal, content-weighted summary of past means and costs quadratic time; this is a design option, not the supervised attention readout. `CRBM` uses lagged visible frames only. `EchoStateCRBM` uses a frozen orthogonal tanh reservoir with a contractive recurrent weight, not a trained memory or a mixture of reservoirs.

## Continuous observations and spikes

`GaussianRTRBM` uses `S(v) = −0.5 ||(v−a)/σ||² + sum softplus(b + W(v/σ))`. Thus `v|h` has mean `a + σ(Wᵀh)` and diagonal variance `σ²`. The conditional scale is one by default. `VarianceGaussianRTRBM` trains one log scale per feature, clipped to [−6,6] on use; no staged training is implied. Exact normalization integrates out v and enumerates binary h. Standardize with training data only.

For `SSRTRBM` the hidden means are **spike probabilities**, not slab means. Let `f = W v`. The spike logits are `b + μ f + f²/(2α) − Φ(v²)/2`. When active the slab has mean `μ + f/α` and variance `1/α`. Visible precision is `λ + Φᵀh`. This is the [Mittelman Eq. 28](https://proceedings.mlr.press/v32/mittelman14.pdf) family with an additional linear visible bias and a conservative constraint: `Φ_ij = W_ij² (softplus(raw_ij) + n_visible/α)`. By Cauchy–Schwarz this bounds the negative quadratic after integrating out the slabs, leaving at least `λ I`. Blocked W entries also remove the corresponding Φ effects in `SSSRTRBM`. This constraint reduces flexibility compared with a free Φ; learned soft masks enter Φ quadratically. The exact small-model normalizer sums Gaussian integrals over spike configurations via Cholesky. Reconstruction uses the active slab prior mean, while sampling uses the conditional slab law.

`RTGBRBM` uses the standardized Gaussian parameterization above and implements [Watanabe & Inoue Eqs. 12–13](https://doi.org/10.1007/s44230-023-00026-2): signs of U determine positive/negative literals and `sigmoid(row_sum(U))` gives the reported rule probability. `rule_forecast` thresholds the last posterior and samples matched rule heads (unmatched heads are false). Rules with long conjunctions may rarely fire. `pruned(keep)` returns a reduced copy ranked by that probability. Neither heuristic is the probabilistic forecast itself.

## Conditioning and transfer

`HDRBM(V,H,C)` uses subject-level covariates `[B,C]` to adjust the transition to `U + sum_c x_c D_c`, leaving the initial bias and measurement parameters shared. Pass `covariates=...` to every operation. This is a deterministic-filter implementation of the heterogeneity mechanism in [Kim et al.](https://doi.org/10.1093/biomtc/ujae115), not their statistical inference pipeline. Optional `categories=[2,3]` means two categorical items represented as concatenated one-hot blocks with `V=5`. Missing observations must be handled outside this model.

`RTMRBM((V1,V2),H)` uses column partitions of one W for the [shared audio/visual energy](https://doi.org/10.1109/CVPR.2016.389). Use `model.fit(model.pack(x,y))`; `model.complete(x,None)` returns both streams with x clamped at every Gibbs step. This is a causal approximate completion, not smoothing over future evidence.

For [assembly transfer](https://elifesciences.org/articles/98489), `TransferRTRBM(source.W)` copies an independent `[H,V]` spatial matrix, not the source hidden law. The default `w_lr_scale=.01` permits slower spatial updates. Use `0` to freeze W. This does not reproduce the original paper’s optimization code, sparsity conventions, checkpoints or data. Distinguish transferring a static dReLU matrix into a binary model from fitting dReLU units within the recurrent model.

## Deep models

`RTDBN(V,[H1,H2])` greedily trains each layer with observed lower-layer probabilities. `stack(x)` keeps time; `encode(x)` averages the last layer over time. Only the bottom layer may have Gaussian inputs. This is an encoder with a tied reconstruction path, not a normalized deep joint likelihood.

`AdaptiveRTDBN` is an explicit adaptation of the [growth/pruning approach](https://arxiv.org/abs/1807.03953). `fit` pretrains the stack. Each `adapt` call then fits the top RNN-RBM, removes units with low mean activation (retaining at least one), and may duplicate the most changed remaining feature with a perturbed weight row. It uses `||ΔW_i||₂ |Δb_i|` as a drift proxy, not the paper's full walking-distance history. A new layer is trained if total drift and reconstruction MSE exceed `depth_change` and `depth_error` under `max_layers`. Growth defaults to disabled: set finite thresholds. Recreate external optimizers after morphology changes; restore the resulting widths **and memory sizes** when reloading resized models via `AdaptiveRTDBN(**model.config())`.

`DenoisingRTDBN.denoise_fit` corrupts observed inputs with a random mask and fine-tunes the tied stack against the clean frames. This is an experimental design, not a reproduction of the 2017 denoising paper. Use on modest full batches.

## Direct standard deviations and two-phase training

[Sharif & LaHaye, Eqs. 2 and 5–7](https://arxiv.org/html/2610.24829) use a different parameterization from `VarianceGaussianRTRBM`. In `RTVarianceGaussianRBM`, the visible mean is `a + Wᵀh` and the posterior is `sigmoid(B + W(v/σ²))`. The first hidden bias is `b + U h0`, with learned `h0`. Internally it passes `W/σ` to the standardized equations. The weights and transition start with standard deviation 0.01. The distinction matters for initialization and gradient updates even when a reparameterization gives the same density.

`fit_staged(x)` uses CD-1 SGD on the time-summed objective with a sampled Gaussian negative particle, global gradient norm limit 1, and direct standard deviations constrained to [0.1, 10]. The default freezes σ for 15 epochs then trains it for 15. Use `temporal_scale=1` instead of `0.01` for equal learning rates on the initial state, U and other parameters. `fit` is the ordinary Adam route. When writing a custom training loop, project the scales yourself after optimizer steps. `RTDBN(..., visible="variance_gaussian")` selects this bottom layer; its ordinary greedy `fit` does not apply the staged schedule.

## Continuous hidden units: transfer versus joint learning

`RBM(V,H,hidden="drelu")` has a continuous hidden law inspired by [van der Plas et al., Eq. 13](https://doi.org/10.7554/eLife.83139). On each half-line s the hidden potential is `γ_s h²/2 + θ_s h` with positive precision; θ on the negative side multiplies **signed h**. At field I the hidden score is the log of the sum of the two half-Gaussian integrals of `exp(Ih − V(h))`. Its derivative with respect to I is the conditional mean. `DReLU` evaluates the integrals and draws directly from the conditional half-line mixture. The default is the unit Gaussian limit; the two sides can learn separately.

```python
import torch
from temporal_boltzmann import RBM, RTRBM, TransferRTRBM

x = torch.rand(12, 6, 8).round()
source = RBM(8, 3, hidden="drelu", sparsity="squared_l1")
source.fit(x, epochs=2, penalty_weight=0.001)
transfer = TransferRTRBM(source.W)
transfer.fit(x, epochs=2, w_lr_scale=0.01)
joint = RTRBM(8, 3, hidden="drelu", sparsity="squared_l1")
joint.fit(x, epochs=2, penalty_weight=0.001)
```

The second path, `joint`, propagates **signed conditional means** instead of binary probabilities. It is an experimental extension, **not** what the 2024 zebrafish paper trained. Binary visible enumeration still supplies an exact small-model reference after integrating the hidden variables. Gaussian visibles with dReLU hiddens are deliberately excluded: positive hidden precisions alone cannot ensure a normalizable joint continuous model. Monitor state magnitudes during long rollouts; these means are unbounded and no global contraction is imposed. Row sparsity is optional; the full compositional training and normalization procedure of the static paper is not reproduced.
