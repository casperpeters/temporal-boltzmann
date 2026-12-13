# Stochastic binary TRBM

`TRBM` is a small-system reference for the one-lag model in Sutskever, Hinton
and Taylor (2008), §3, equations (4)–(5). The previous **binary hidden vector**
sets the next RBM's bias. In the RTRBM, by contrast, a real-valued conditional
mean crosses time (§4, algorithms 2–3).[7]

```python
import torch
from temporal_boltzmann.trbm import TRBM

model = TRBM(n_visible=2, n_hidden=3, device="cpu").double()
x = torch.tensor([[[1, 0], [1, 1], [0, 1]]], dtype=torch.float64)
means = model(x)                       # (1, 3, 3), filtered hidden probabilities
log_p = model.log_prob(x)              # (1,), nats per sequence
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
optimizer.zero_grad()
model.loss(x).backward()               # scalar -log_p.mean(), no time averaging
optimizer.step()
draws = model.sample(batch_size=4, steps=5)  # (4, 5, 2), binary floats
```

Inputs are nonempty `(batch, time, visible)` tensors of zeros and ones on the
model's device, with its floating-point dtype. Each sequence starts afresh.

## Model and exact inference

For current visible vector `v`, hidden vector `h` and previous hidden vector
`r`, the conditional RBM has log weight

```text
s(v,h;r) = aᵀv + hᵀWv + hᵀ(b + Ur).
```

`W` has shape `(H,V)` and `U` has shape `(H,H)` with current units in rows.
At the first frame replace **all** of `b + Ur` by `b_init`. This parameter is
the total first-frame bias, equivalent to adding the paper's initial offset to
its ordinary hidden bias. Each previous state has its own normalizer.[7]

The implementation enumerates only the `K = 2^H` hidden vectors. Summing out
all visible bits gives `c(h) = sum_i softplus(a_i + (Wᵀh)_i)`. This yields a
hidden Markov model with the following probabilities:

```text
π(h)    = softmax_h [hᵀb_init + c(h)]
A(r,h)  = softmax_h [hᵀ(b + Ur) + c(h)]
e(v|h)  = product_i Bernoulli(v_i; sigmoid(a_i + (Wᵀh)_i)).
```

At the first frame the prediction is `π`; subsequently it is `q_previous @ A`.
Multiply by `e(v|h)` and sum over `h` to get the probability of this frame given
its prefix. Normalize the product to obtain `q(h)`, the **full** filtered
posterior. `forward` reports `sum_h q(h) h`; the next prediction uses `q`, not
this mean. Future observations do not affect past outputs. `log_prob` sums the
log frame probabilities. Both computations use differentiable log-space sums,
centering shared offsets at the all-zero hidden state to reduce roundoff.

`sample` draws the initial state from `π`, then follows the transition row of
each sampled state. At each frame it draws visible bits from `e` given that
frame's hidden state. This reverses the within-frame drawing order of algorithm
2 without changing the joint law.[7] No Gibbs burn-in, contrastive divergence
or approximate filtering is needed.

## Cost and limits

The transition table has `K²` entries. After building the tables, filtering
costs `O(B T K V + B (T−1) K²)` operations; autograd can retain a batch of
state pairs per transition. The implementation raises `ValueError` if:

- `H > 10` or `K V > 2^24` (emission table);
- filtering would require `B T K > 2^24` or `B (T−1) K² > 2^24`;
- sampling would require `B K > 2^24` (batched transition rows).

These are element-count guards on exponential workspaces, not a guarantee of
available memory. Inputs and generated sequences still occupy `B T V` values.
Reduce the batch first; splitting a sequence into separate calls resets history.

## Sources

[7] https://proceedings.neurips.cc/paper/2008/file/9ad6aaed513b73148b7d49f70afcfb32-Paper.pdf — Sutskever et al. (2008). The Recurrent Temporal Restricted Boltzmann Machine. NeurIPS.
