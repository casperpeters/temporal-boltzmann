# Discriminative classifiers

`RTDRBM`, `SCRBM` and `GatedSCRBM` predict **one class per time step**
(logits `[B,T,C]`, targets `[B,T]`). `ARTRBM` predicts **one class per
sequence** (logits `[B,C]`, targets `[B]`). These modules minimize
cross-entropy directly; they require neither negative samples nor ROC thresholds.

Inputs are nonempty finite floating tensors `[B,T,V]` matching the model's
dtype and device. Targets are `torch.long` class indices in `[0,C)` on the
same device. There is no padding mask.

```python
import torch
from temporal_boltzmann import RTRBM
from temporal_boltzmann.classifiers import ARTRBM, RTDRBM, SCRBM, GatedSCRBM

x = torch.rand(4, 6, 3)
y = torch.randint(5, (4, 6))
for model in (RTDRBM(3, 8, 5), SCRBM(3, 8, 5), GatedSCRBM(3, 8, 5)):
    model.loss(x, y).backward()     # scalar, teacher-forced
    probabilities = model(x).softmax(-1)  # [4,6,5], no labels needed

encoder = RTRBM(3, 8)
classifier = ARTRBM(encoder, 8, 5)
classifier.loss(x, torch.randint(5, (4,))).backward()
logits = classifier(x)                       # [4,5]
weights = classifier.attention_weights(x)    # [4,6]
```

## Local class scores and feedback

Write $h$ for the previous recurrent state, $U_k$ for row $k$ of
`class_weight` (shape `[C,H]`), and $b_t$ for the class bias. The input and
recurrent projections produce a field $a_t$. Marginalizing the binary hidden
units in a local classification RBM gives the following negative free energy
(up to class-independent terms).[11][22]

$$
\begin{aligned}
a_t &= W x_t + R h + c, \\
\ell_{tk} &= b_{tk} + \sum_j \operatorname{softplus}(a_{tj} + U_{kj}), \\
p_t &= \operatorname{softmax}_k(\ell_t), \\
g_t &= \sigma(a_t + U^\top q_t).
\end{aligned}
$$

`model(x)` returns $\ell$ and uses $q_t=p_t$ to carry uncertainty forward,
as in Algorithm 1 of both papers.[11][22] It applies the sigmoid **after**
forming the expected label field, not to each class separately. No `argmax`
feeds back into the state. `model(x, labels=y)` instead uses the one-hot
$q_t$ for the observed $y_t$, **after** scoring time $t$. Thus changing a
label can only affect later logits. The argument, not `.train()` or `.eval()`,
selects teacher forcing.

`loss(x, y)` uses teacher forcing and averages $-\log p_t[y_t]$ over batch
and time. This is the local conditional objective (Eq. 14 in [11], Eq. 12 in
[22]) with gradients through the full recurrence. The binary sum is exact at
a given state. Passing a single deterministic state is not exact marginalization
over all hidden and label histories of a joint model. Use `model(x)` when
measuring performance without previously observed labels.

- **SCRBM** uses $b_t=b$ and $h_t=g_t$ (Sec. III, Eqs. 4–7 and Algorithm 1).[22]
  We reset $h_0$ to zero on every call. The score includes $R h$ in the
  hidden field as required by the local energy (4), even though (7) does not
  show that term explicitly.
- **RTDRBM** uses $b_t=b+D h$ and $h_t=g_t$ (Sec. 3, Eqs. 7–9 and
  Algorithm 1).[11] The learned `hidden_to_class` projection $D$ provides a
  direct path absent from SCRBM. The learned initial state starts at zero.
  We interpret the class bias additively in the log score and include $R h$
  only once, not both as a separate term and within a time-varying hidden bias.

## GatedSCRBM: output-gate variant

The default is the output-gated version in Eqs. 15–23.[22] In the alternative `gate="input"` (Eqs. 24–27) the label-conditioned gate instead multiplies the candidate in the cell update; the other sigmoid gate multiplies the squashed updated cell. In the score above, $a_t$ is the **output gate
preactivation**, $b_t=b$, and $g_t$ is the label-conditioned output gate.
`cell_gates` produces three other affine projections of the concatenation of
$x_t$ and $h$: input $i_t$, forget $f_t$, and candidate $d_t$. Starting from
zero hidden and cell states, the update is

$$
\begin{aligned}
s_t &= \sigma(f_t)\odot s_{t-1} + \sigma(i_t)\odot d_t, \\
h_t &= g_t\odot\tanh(s_t).
\end{aligned}
$$

The candidate is affine, **without** an extra `tanh` (Eqs. 18 and 22).[22]
A conventional LSTM followed by a class projection would not implement this
score or its feedback path. The teacher-forcing option is our training choice;
the paper's prediction update uses the soft class distribution.[22]

## ARTRBM: sequence attention

[Zhang et al., Eqs. 8–9, 15 and Algorithm 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC5982540/) weight hidden features across **time** and train with cross-entropy. For their bias-free attention energy, pass `projection_bias=False` (d = 0 below). We take a scalar score per frame. The default allows an extra learned projection bias. For two-stage training, pretrain the encoder with `encoder.fit(x)`, freeze it with `encoder.requires_grad_(False)` and optimize the classifier. The example above instead trains jointly. No paper-specific training schedule or dataset is supplied.

$$
\begin{aligned}
H &= \operatorname{encoder}(x), & e_t &= v^\top\tanh(A H_t + d), \\
\alpha &= \operatorname{softmax}_t(e), & \ell &= L\left(\sum_t\alpha_t H_t\right)+b.
\end{aligned}
$$

Supply an `nn.Module` returning `[B,T,H]` posterior means. The encoder is a
registered submodule, not a detached feature cache. `loss(x, y)` takes `[B]`
targets and averages cross-entropy over sequences. Gradients reach the encoder
and attention head. `attention_weights(x)` returns `[B,T]`, normalized over
the **entire** sequence; this head is not causal. It reruns the encoder, so
use a deterministic encoder in evaluation mode when comparing separate calls.

## Sources

[10] https://pubmed.ncbi.nlm.nih.gov/29772725 — Zhang et al. (2018). Attention-Based Recurrent Temporal Restricted Boltzmann Machine for Radar High Resolution Range Profile Sequence Recognition. Sensors.
[11] https://arxiv.org/pdf/1710.02245v2 — Tran et al. (2017). The Recurrent Temporal Discriminative Restricted Boltzmann Machines. arXiv:1710.02245v2.
[22] https://doi.org/10.1109/tnnls.2019.2958103 — Tran et al. (2020). Sequence Classification Restricted Boltzmann Machines With Gated Units. IEEE TNNLS.

## Melody prediction

For [Cherla et al.](https://doi.org/10.1109/IJCNN.2015.7280691), the autoregressive application of RTDRBM is described in more detail in the [author’s thesis, Fig. 5.4 and §5.3](https://openaccess.city.ac.uk/id/eprint/17444/1/Cherla%2C%20Srikranth.pdf). Shift the one-hot pitch inputs by **one note** relative to the label. This is the same local hidden-to-class architecture, not a new unrelated network. The visible bias for the already observed input cancels from the class softmax.

```python
import torch
from temporal_boltzmann import RTDRBM
notes = torch.randint(12, (8, 7))
x = torch.nn.functional.one_hot(notes[:, :-1], 12).float()
y = notes[:, 1:]
m = RTDRBM(12, 8, 12)
m.loss(x, y).backward()
p_next = m(x, labels=y).softmax(-1)  # y[:, t] does not enter score t
```

This is teacher-forced next-note scoring, not generation of a whole unobserved suffix. Supply only actually available history when forecasting.

## Semantic label refinement

`RTDFHead(patch_ids, n_classes, n_hidden, iterations=3)` implements the alternating updates in [Lei & Todorovic, Eqs. 9–10](https://web.engr.oregonstate.edu/~sinisa/research/publications/eccv16_videoseg.pdf) over externally supplied unary logits `[B,T,P,C]`. Assign every pixel to one integer patch starting at zero. The head averages the current class probabilities per patch, flattens them and computes `h = sigmoid(B + W pooled)`. Each iteration adds the patch field `a + Wᵀh` back to the unary logits of every member pixel. Optionally add `(affinity @ q) @ pairwise.T` for class probabilities q and dense `[B,T,P,P]` edge strengths with diagonal excluded. Recompute q and h; pass the final h to the next frame.

This implements the temporal field **head**, not a video segmentation system. Differences from the publication include externally supplied logits/affinities, shared class compatibility, a fixed number of updates, a soft recurrent state from the first frame, and end-to-end label cross-entropy rather than the paper’s full backbone, warm-up, minimum-energy selection and joint training scheme. See [the numerical example](../tests/test_field.py).
