"""One-lag stochastic temporal RBM (Sutskever et al., 2008, §3, Eqs. 4–5)."""

from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_MAX_HIDDEN = 10
_MAX_ELEMENTS = 1 << 24


def _require_size(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class TRBM(nn.Module):
    """Exact binary TRBM for small systems (at most ten hidden units).

    The previous *binary state*, not a recurrent mean, sets the hidden bias.
    Filtering tracks all 2**n_hidden states and costs O(4**n_hidden) per
    transition per sequence. See docs/trbm.md for the workspace limits.
    """

    def __init__(self, n_visible: int, n_hidden: int, *, device=None) -> None:
        super().__init__()
        _require_size("n_visible", n_visible)
        _require_size("n_hidden", n_hidden)
        if n_hidden > _MAX_HIDDEN:
            raise ValueError(f"exact TRBM requires n_hidden <= {_MAX_HIDDEN}")
        if n_visible * (1 << n_hidden) > _MAX_ELEMENTS:
            raise ValueError(f"emission table exceeds {_MAX_ELEMENTS} entries; reduce model size")
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.W = nn.Parameter(0.1 * torch.randn(n_hidden, n_visible, device=device))
        self.U = nn.Parameter(0.1 * torch.randn(n_hidden, n_hidden, device=device))
        self.a = nn.Parameter(torch.zeros(n_visible, device=device))
        self.b = nn.Parameter(torch.zeros(n_hidden, device=device))
        self.b_init = nn.Parameter(torch.zeros(n_hidden, device=device))

        numbers = torch.arange(1 << n_hidden, device=device)[:, None]
        bits = numbers >> torch.arange(n_hidden, device=device)
        self.register_buffer("_states", (bits & 1).to(self.W.dtype), persistent=False)

    def _tables(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Exact HMM log probabilities: initial, transition, emission of zero and one."""
        h = self._states
        logits = h @ self.W + self.a
        log_zero = F.logsigmoid(-logits)
        # Center the log visible sum at h=0 before summing over features. A large
        # bias shared by all states must not erase the hidden log odds.
        log_mass = (log_zero[0] - log_zero).sum(-1)
        log_initial = (h @ self.b_init + log_mass).log_softmax(-1)
        # Rows index previous states. Each row has its own RBM partition function.
        log_transition = ((h @ self.U.T + self.b) @ h.T + log_mass).log_softmax(-1)
        return log_initial, log_transition, log_zero, F.logsigmoid(logits)

    def _filter(self, x: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield the log posterior over whole hidden states and each log evidence increment."""
        if x.ndim != 3 or x.shape[-1] != self.n_visible or x.numel() == 0:
            raise ValueError(f"expected nonempty input of shape (batch, time, {self.n_visible})")
        if x.dtype != self.W.dtype:
            raise TypeError(f"expected observations with model dtype {self.W.dtype}")
        batch, steps, _ = x.shape
        k = len(self._states)
        # Autograd can retain a full batch of state pairs for every transition.
        if max(batch * steps * k, batch * (steps - 1) * k**2) > _MAX_ELEMENTS:
            raise ValueError(f"exact filter exceeds {_MAX_ELEMENTS} entries; reduce batch or time")
        if not ((x == 0) | (x == 1)).all():
            raise ValueError("expected binary observations (zero or one)")
        log_initial, log_transition, log_zero, log_one = self._tables()
        # Use log emission ratios to the same reference state in the posterior.
        # Its absolute contribution belongs only in the log evidence.
        zeros = 1 - x
        baseline = x @ log_one[0] + zeros @ log_zero[0]
        log_ratios = x @ (log_one - log_one[0]).T + zeros @ (log_zero - log_zero[0]).T

        prediction = log_initial
        for t, log_ratio in enumerate(log_ratios.unbind(1)):
            joint = prediction + log_ratio
            evidence = joint.logsumexp(-1, keepdim=True)
            posterior = joint - evidence
            yield posterior, evidence.squeeze(-1) + baseline[:, t]
            if t + 1 < steps:
                prediction = (posterior.unsqueeze(-1) + log_transition).logsumexp(1)

    def forward(self, x: Tensor) -> Tensor:
        """Return filtered means E[h_t | x_1, ..., x_t], shape (batch, time, hidden)."""
        means = [posterior.exp() @ self._states for posterior, _ in self._filter(x)]
        return torch.stack(means, dim=1)

    def log_prob(self, x: Tensor) -> Tensor:
        """Return one exact log probability per sequence (natural logarithm)."""
        return torch.stack([evidence for _, evidence in self._filter(x)], dim=1).sum(1)

    def loss(self, x: Tensor) -> Tensor:
        """Mean negative log likelihood over the batch, summed over time."""
        return -self.log_prob(x).mean()

    @torch.no_grad()
    def sample(self, batch_size: int, steps: int) -> Tensor:
        """Draw independent sequences of shape (batch_size, steps, n_visible)."""
        _require_size("batch_size", batch_size)
        _require_size("steps", steps)
        if batch_size * len(self._states) > _MAX_ELEMENTS:
            raise ValueError(f"sampling exceeds {_MAX_ELEMENTS} state weights; reduce batch size")
        log_initial, log_transition, _, log_one = self._tables()
        transition = log_transition.exp()
        emission = log_one.exp()
        state = torch.multinomial(log_initial.exp(), batch_size, replacement=True)
        frames = []
        for t in range(steps):
            if t:
                state = torch.multinomial(transition[state], 1).squeeze(-1)
            frames.append(torch.bernoulli(emission[state]))
        return torch.stack(frames, dim=1)
