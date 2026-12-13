"""Deterministic filtering, conditional normalization and sequence learning."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .memory import Memory
from .units import Categorical, make_units


def positive(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"{name} must be a positive integer")
    return x


class Trace(NamedTuple):
    frames: Tensor
    means: Tensor
    hidden_bias: Tensor
    visible_bias: Tensor
    weights: Tensor


class RTRBM(nn.Module):
    """Tied recurrent temporal RBM. Data layout: (batch, time, visible)."""

    def __init__(
        self,
        n_visible: int,
        n_hidden: int,
        *,
        visible="bernoulli",
        hidden="bernoulli",
        learn_variance=False,
        recurrence="linear",
        temporal_lags=(1,),
        visible_groups=None,
        hidden_groups=None,
        graph=None,
        memory_size=None,
        visible_feedback=False,
        sparsity=None,
        device=None,
    ):
        super().__init__()
        v = self.n_visible = positive(n_visible, "n_visible")
        h = self.n_hidden = positive(n_hidden, "n_hidden")
        self.W = nn.Parameter(torch.randn(h, v, device=device) * (0.2 / v**0.5))
        self.memory = Memory(
            v, h, recurrence, temporal_lags, visible_groups, hidden_groups, graph, memory_size
        ).to(device)
        if sparsity not in (None, "l1", "group_lasso", "squared_l1"):
            raise ValueError("unknown sparsity")
        self.sparsity = sparsity
        self.recurrence = recurrence
        lags = len(self.memory.lags)
        shape = (lags, h, h) if lags > 1 else (h, h)
        if recurrence in ("none", "rnn", "observed"):
            self.register_parameter("U", None)
        else:
            self.U = nn.Parameter(torch.randn(*shape, device=device) * (0.2 / (h * lags) ** 0.5))
        if visible_feedback and (recurrence != "linear" or self.memory.lags != (1,)):
            raise ValueError("visible_feedback requires a single lag-1 linear recurrence")
        self.A = (
            nn.Parameter(torch.randn(v, h, device=device) * (0.2 / h**0.5))
            if visible_feedback
            else None
        )
        self.a = nn.Parameter(torch.zeros(v, device=device))
        self.b = nn.Parameter(torch.zeros(h, device=device))
        self.b_init = (
            None
            if recurrence in ("none", "observed")
            else nn.Parameter(torch.zeros(h, device=device))
        )
        self.visible = visible
        self.hidden = hidden
        self.units = make_units(v, h, visible, hidden, learn_variance).to(device)

    def _check(self, x):
        if x.ndim != 3 or not x.numel() or x.shape[-1] != self.n_visible:
            raise ValueError("expected nonempty (batch, time, n_visible)")
        if x.dtype != self.W.dtype or x.device != self.W.device or not torch.isfinite(x).all():
            raise ValueError("inputs must be finite and match model dtype and device")
        self.units.check(x)

    def _weights(self):
        return self.memory.weights(self.W, self.U)

    def penalty(self):
        w, _ = self._weights()
        if self.sparsity == "l1":
            return w.abs().sum()
        if self.sparsity == "group_lasso":
            return w.norm(dim=1).sum()
        if self.sparsity == "squared_l1":
            return w.abs().sum(1).square().sum()
        return w.new_zeros(())

    def _initial_bias(self):
        return self.b if self.b_init is None else self.b_init

    def _project_parameters(self):
        """Optional constraint projection after optimizer steps."""

    def _covariate_effect(self, x, covariates):
        if covariates is not None:
            raise ValueError("covariates require HDRBM")

    def _run(self, x, extra=0, k=1, covariates=None):
        if x.size(1) or not extra:
            self._check(x)
        effects = self._covariate_effect(x, covariates)
        w, u = self._weights()
        means = []
        hb = []
        vb = []
        frames = []
        state = None
        for t in range(x.size(1) + extra):
            a = self.a.expand(len(x), -1)
            b = (self.b if t else self._initial_bias()).expand(len(x), -1)
            if t:
                a, b = self.memory.biases(means, state, u, a, b)
            if t and self.A is not None:
                a = a + means[-1] @ self.A.T
            if t and effects is not None:
                b = b + torch.bmm(effects, means[-1].unsqueeze(-1)).squeeze(-1)
            if t < x.size(1):
                frame = x[:, t]
            else:
                frame = self.units.chain(torch.zeros_like(a), w, b, a, k)
                frames.append(frame)
            means.append(self.units.mean(frame, w, b))
            hb.append(b)
            vb.append(a)
            state = self.memory.advance(frame, state)
        if frames:
            x = torch.cat((x, torch.stack(frames, 1)), 1)
        return Trace(x, torch.stack(means, 1), torch.stack(hb, 1), torch.stack(vb, 1), w)

    def forward(self, x, covariates=None):
        """Filter observed frames. The output is not a forecast."""
        return self._run(x, covariates=covariates).means

    def log_prob(self, x, covariates=None):
        """Exact sequence log probabilities; bounded small systems only."""
        self.units.check_support(x)
        v, _, b, a, w = self._run(x, covariates=covariates)
        return (self.units.score(v, w, b, a) - self.units.normalizer(w, b, a)).sum(1)

    def reconstruct(self, x, covariates=None):
        """Mean-field reconstruction, conditional on the observed frame."""
        tr = self._run(x, covariates=covariates)
        return self.units.visible_mean(tr.means, tr.weights, tr.visible_bias)

    @torch.no_grad()
    def sample(self, batch_size, steps, *, k=10, covariates=None):
        """Free-running block Gibbs sampling, restarting the chain at each frame."""
        x = self.W.new_empty(positive(batch_size, "batch_size"), 0, self.n_visible)
        return self._run(x, positive(steps, "steps"), positive(k, "k"), covariates).frames

    @torch.no_grad()
    def forecast(self, x, steps, *, k=10, covariates=None):
        """Condition on a prefix; return newly generated frames only."""
        self._check(x)
        return self._run(x, positive(steps, "steps"), positive(k, "k"), covariates).frames[
            :, x.size(1) :
        ]

    def _negative(self, start, w, b, a, k):
        return self.units.chain(start, w, b, a, k)

    def _contrast(self, x, k, start, covariates=None):
        v, _, b, a, w = self._run(x, covariates=covariates)
        negative = self._negative(start, w, b, a, k)
        # BPTT through the observed prefix in BOTH terms, never Gibbs samples.
        loss = (self.units.score(negative, w, b, a) - self.units.score(v, w, b, a)).mean()
        return loss, negative

    def loss(self, x, *, k=1, method="cd", covariates=None):
        """Per-frame NLL (exact) or CD-k surrogate, not a likelihood estimate."""
        if method == "exact":
            return -self.log_prob(x, covariates).mean() / x.size(1)
        if method != "cd":
            raise ValueError("loss supports cd or exact; for persistent CD use fit")
        return self._contrast(x, positive(k, "k"), x, covariates)[0]

    def fit(
        self,
        x,
        *,
        epochs=1,
        batch_size=32,
        lr=1e-3,
        k=1,
        method="cd",
        shuffle=True,
        clip=5.0,
        w_lr_scale=1.0,
        penalty_weight=0.0,
        graph_penalty=0.0,
        covariates=None,
    ):
        """Adam with full-sequence BPTT. Returns epoch means of the chosen objective."""
        self._check(x)
        if method == "exact":
            self.units.check_support(x)
        self._covariate_effect(x, covariates)
        positive(epochs, "epochs")
        positive(batch_size, "batch_size")
        positive(k, "k")
        if not all(
            math.isfinite(v)
            for v in (lr, clip, lr * w_lr_scale, w_lr_scale, graph_penalty, penalty_weight)
        ):
            raise ValueError("learning rates, clipping and penalties must be finite")
        if not lr > 0 or not clip > 0:
            raise ValueError("lr and clip must be positive")
        if min(w_lr_scale, penalty_weight, graph_penalty) < 0:
            raise ValueError("negative rate scale or penalty")
        if graph_penalty and self.recurrence != "structured":
            raise ValueError("need structured graph")
        self.train()
        opt = torch.optim.Adam(
            [
                {"params": [self.W], "lr": lr * w_lr_scale},
                {"params": [p for p in self.parameters() if p is not self.W]},
            ],
            lr=lr,
        )
        # Persistent particles are indexed by (sequence,time) even when shuffled.
        particles = x.detach().clone() if method == "pcd" else None
        history = []
        for _ in range(epochs):
            order = (torch.randperm if shuffle else torch.arange)(len(x), device=x.device)
            total = x.new_zeros(())
            for i in order.split(batch_size):
                opt.zero_grad(set_to_none=True)
                batch = x[i].detach()
                c = None if covariates is None else covariates[i].detach()
                if particles is None:
                    obj = self.loss(batch, k=k, method=method, covariates=c)
                else:
                    obj, particles[i] = self._contrast(batch, k, particles[i], c)
                if penalty_weight:
                    obj = obj + penalty_weight * self.penalty()
                if graph_penalty:
                    obj = obj + graph_penalty * self.memory.graph.penalty()
                if not torch.isfinite(obj):
                    raise FloatingPointError("non-finite objective")
                obj.backward()
                nn.utils.clip_grad_norm_(self.parameters(), clip, error_if_nonfinite=True)
                opt.step()
                self._project_parameters()
                total += len(i) * obj.detach()
            history.append((total / len(x)).item())
        return history


class HDRBM(RTRBM):
    """Subject covariates change the transition U, not the measurement model."""

    def __init__(self, n_visible, n_hidden, n_covariates, *, categories=None, device=None):
        super().__init__(n_visible, n_hidden, device=device)
        self.interaction = nn.Parameter(
            torch.zeros(positive(n_covariates, "n_covariates"), n_hidden, n_hidden, device=device)
        )
        if categories is not None:
            self.units = Categorical(n_visible, categories)
            self.visible = "categorical"

    def _covariate_effect(self, x, covariates):
        if (
            covariates is None
            or covariates.shape != (len(x), len(self.interaction))
            or covariates.device != x.device
            or covariates.dtype != x.dtype
            or not torch.isfinite(covariates).all()
        ):
            raise ValueError("expected finite (batch,n_covariates) on input device and dtype")
        return torch.einsum("bc,cij->bij", covariates, self.interaction)
