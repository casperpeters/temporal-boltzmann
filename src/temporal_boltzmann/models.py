"""Named family constructors plus application-specific operations."""

import torch

from .core import RTRBM, positive
from .units import DirectGaussian


class RBM(RTRBM):
    """Independent frames, with one shared hidden bias including at time zero."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="none", **kwargs)


class SRTRBM(RTRBM):
    """Known or learned block structure on both spatial and recurrent edges."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="structured", **kwargs)


class SSRTRBM(RTRBM):
    """Spike-and-slab RTRBM with continuous observations."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, hidden="spike_slab", visible="gaussian", **kwargs)


class SSSRTRBM(SSRTRBM):
    """Structured spike-and-slab RTRBM (ss-SRTRBM)."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="structured", **kwargs)


class GaussianRTRBM(RTRBM):
    """Fixed unit conditional variance unless learn_variance is enabled."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, visible="gaussian", **kwargs)


class VarianceGaussianRTRBM(GaussianRTRBM):
    """Train one log standard deviation per channel."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, learn_variance=True, **kwargs)


class RNNRBM(RTRBM):
    """Untied tanh memory generates both biases from past observations."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="rnn", **kwargs)


class LSTMRTRBM(RTRBM):
    """Direct posterior-mean path plus a separate LSTM bypass."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="lstm", **kwargs)


class TransferRTRBM(RTRBM):
    """Transfer a static assembly matrix [hidden,visible], not the hidden law."""

    def __init__(self, weights, *, device=None):
        if (
            weights.ndim != 2
            or not weights.is_floating_point()
            or not torch.isfinite(weights).all()
        ):
            raise ValueError("expected finite floating [hidden,visible] weights")
        super().__init__(weights.size(1), weights.size(0), device=device or weights.device)
        self.to(dtype=weights.dtype)
        with torch.no_grad():
            self.W.copy_(weights)

    def fit(self, x, *, w_lr_scale=0.01, **kwargs):
        """Default spatial learning rate is one hundredth of the temporal rate."""
        return super().fit(x, w_lr_scale=w_lr_scale, **kwargs)


class RTMRBM(RTRBM):
    """Multimodal binary RTRBM: each stream uses a column block of W."""

    def __init__(self, modalities, n_hidden, *, device=None):
        sizes = tuple(positive(n, "modality width") for n in modalities)
        if len(sizes) < 2:
            raise ValueError("need at least two streams")
        super().__init__(sum(sizes), n_hidden, device=device)
        self.modalities = sizes

    def pack(self, *streams):
        if len(streams) != len(self.modalities) or any(
            x.ndim != 3 or x.size(-1) != n or x.shape[:2] != streams[0].shape[:2]
            for x, n in zip(streams, self.modalities)
        ):
            raise ValueError("expected synchronized streams with configured widths")
        x = torch.cat(streams, -1)
        self._check(x)
        return x

    @torch.no_grad()
    def complete(self, *streams, k=10):
        """Causal clamped Gibbs imputation. Pass None for each missing stream."""
        observed = next((x for x in streams if x is not None), None)
        if observed is None or observed.ndim != 3 or len(streams) != len(self.modalities):
            raise ValueError("at least one observed stream required")
        v = self.pack(
            *(
                x if x is not None else observed.new_zeros(*observed.shape[:2], n)
                for x, n in zip(streams, self.modalities)
            )
        )
        mask = torch.tensor(
            [x is not None for x, n in zip(streams, self.modalities) for _ in range(n)],
            device=v.device,
        )
        generated = []
        b = self.b_init
        for frame in v.unbind(1):
            state = frame
            for _ in range(positive(k, "k")):
                state = torch.where(mask, frame, self.units.chain(state, self.W, b, self.a, 1))
            generated.append(state)
            b = self.b + self.units.mean(state, self.W, b) @ self.U.T
        return torch.stack(generated, 1).split(self.modalities, -1)


class RTGBRBM(VarianceGaussianRTRBM):
    """Gaussian-Bernoulli RT model with Watanabe & Inoue-style Boolean readout."""

    def __init__(self, n_visible, n_hidden, *, device=None):
        super().__init__(n_visible, n_hidden, device=device)

    def rules(self):
        """Return antecedent polarities [target,source] and Eq. 13 probabilities."""
        return self.U >= 0, self.U.sum(-1).sigmoid()

    @torch.no_grad()
    def rule_forecast(self, x, steps):
        """Threshold the last posterior, then fire matching conjunctive rules."""
        h = self(x)[:, -1] >= 0.5
        signs, p = self.rules()
        result = []
        for _ in range(positive(steps, "steps")):
            match = (h[:, None, :] == signs).all(-1)
            h = match & (torch.rand_like(match, dtype=p.dtype) < p)
            result.append(self.units.visible_mean(h.to(self.W), self.W, self.a))
        return torch.stack(result, 1)

    @torch.no_grad()
    def pruned(self, keep):
        """Return a new reduced model keeping the highest-probability rule heads."""
        if positive(keep, "keep") > self.n_hidden:
            raise ValueError("too many units")
        ids = self.rules()[1].topk(keep).indices.sort().values
        sub = RTGBRBM(self.n_visible, keep).to(self.W)
        sub.W.copy_(self.W[ids])
        sub.a.copy_(self.a)
        sub.b.copy_(self.b[ids])
        sub.b_init.copy_(self.b_init[ids])
        sub.U.copy_(self.U[ids][:, ids])
        sub.units.load_state_dict(self.units.state_dict())
        return sub


class CRBM(RTRBM):
    """Conditional RBM with visible and hidden bias inputs from past frames."""

    def __init__(self, n_visible, n_hidden, **kwargs):
        super().__init__(n_visible, n_hidden, recurrence="observed", **kwargs)


class EchoStateCRBM(RNNRBM):
    """Fixed contractive tanh reservoir with learned RBM readouts."""

    def __init__(self, n_visible, n_hidden, *, radius=0.95, **kwargs):
        if not 0 < radius < 1:
            raise ValueError("radius must be in (0,1)")
        super().__init__(n_visible, n_hidden, **kwargs)
        cell = self.memory.cell.requires_grad_(False)
        torch.nn.init.orthogonal_(cell.weight_hh, gain=radius)


class RTVarianceGaussianRBM(GaussianRTRBM):
    """Sharif & LaHaye (2026) Eqs. 2, 5–6; W acts directly on conditional means."""

    def __init__(self, n_visible, n_hidden, *, device=None):
        super().__init__(n_visible, n_hidden, device=device)
        self.units = DirectGaussian(n_visible).to(self.W)
        self.b_init = None
        self.h0 = torch.nn.Parameter(torch.zeros_like(self.b))
        torch.nn.init.normal_(self.W, std=0.01)
        torch.nn.init.normal_(self.U, std=0.01)

    def _initial_bias(self):
        return self.b + self.U @ self.h0

    def _weights(self):
        return self.W / self.units.sigma, self.U

    @torch.no_grad()
    def _project_parameters(self):
        self.units.sigma.clamp_(0.1, 10.0)

    def fit_staged(self, x, *, warmup=15, tune=15, lr=1.0, temporal_scale=0.01, batch_size=32):
        """Two phases of CD-1 SGD, summing over time, averaging over examples.

        Warmup holds the current scales fixed (one on fresh instances). Tune
        updates them directly. Returns per-frame surrogate means for reporting.
        """
        self._check(x)
        positive(batch_size, "batch_size")
        if any(type(n) is not int or n < 0 for n in (warmup, tune)) or warmup + tune == 0:
            raise ValueError("use nonnegative phase lengths and at least one epoch")
        if not (0 < lr < float("inf") and 0 <= lr * temporal_scale < float("inf")):
            raise ValueError("invalid learning rates")
        self.train()
        opt = torch.optim.SGD(
            [
                {"params": [self.U, self.h0], "lr": lr * temporal_scale},
                {"params": [self.W, self.a, self.b, self.units.sigma]},
            ],
            lr=lr,
        )
        history = []
        for epoch in range(warmup + tune):
            total = x.new_zeros(())
            for i in torch.randperm(len(x), device=x.device).split(batch_size):
                opt.zero_grad(set_to_none=True)
                objective = self.loss(x[i].detach())
                if not torch.isfinite(objective):
                    raise FloatingPointError("non-finite objective")
                (x.size(1) * objective).backward()
                if epoch < warmup:
                    self.units.sigma.grad = None
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                self._project_parameters()
                total += len(i) * objective.detach()
            history.append((total / len(x)).item())
        return history
