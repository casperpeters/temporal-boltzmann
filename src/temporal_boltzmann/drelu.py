"""Independent continuous dReLU hidden units for a restricted Boltzmann machine."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Halves(NamedTuple):
    log_mass: Tensor  # relative to the common log offset
    log_offset: Tensor
    magnitude: Tensor
    sigma: Tensor
    z: Tensor


def _precision(raw: Tensor) -> Tensor:
    # Smooth positive floor, normalized so zero initializes to unit precision.
    raw = raw.to(torch.promote_types(raw.dtype, torch.float32))
    return (F.softplus(raw) + 1e-6) / (math.log(2) + 1e-6)


def _positive_normal(z: Tensor) -> Tensor:
    """Independent N(z, 1) draws conditioned to be positive, without CDF inversion."""
    loc = z.flatten()
    out = torch.empty_like(loc)
    pending = torch.arange(loc.numel(), device=z.device)
    while pending.numel():
        u = loc[pending]
        # Ordinary rejection accepts at least half the proposals when u >= 0.
        normal = u + torch.randn_like(u)

        # When u < 0, use Robert's exponential envelope, rate a solving
        # a - 1/a = -u. Draw the excess directly, avoiding a large subtraction.
        x = (-0.5 * u).clamp_min(0)
        scale = (x + torch.hypot(x, torch.ones_like(x))).reciprocal()
        excess = torch.empty_like(u).exponential_() * scale
        # Acceptance probability exp(-(excess - 1/a)**2 / 2).
        reject_tail = torch.empty_like(u).exponential_() < 0.5 * (excess - scale).square()
        out[pending] = torch.where(u >= 0, normal, excess)
        pending = pending[torch.where(u >= 0, normal <= 0, reject_tail)]
    return out.view_as(z)


class DReLU(nn.Module):
    """Hidden density proportional to ``exp(field * h - V(h))``.

    Use the signed convention of van der Plas, Tubiana et al. (2023),
    eLife 11:e83139, Eq. 13, https://doi.org/10.7554/eLife.83139.
    On each half-line s = plus (h >= 0) or minus (h < 0),
    ``V(h) = gamma_s * h**2 / 2 + theta_s * h``. In particular,
    ``theta_minus`` multiplies h, **not** its absolute value.

    Args:
        n_hidden: Number of independent units on the last axis.
        device: Initial device for the parameters (PyTorch default if None).

    Each of ``theta_plus``, ``theta_minus`` (unrestricted slopes),
    ``raw_gamma_plus`` and ``raw_gamma_minus`` is a trainable vector of
    length ``n_hidden``. The corresponding positive precisions are
    ``gamma_s = (softplus(raw_gamma_s) + 1e-6) / (log(2) + 1e-6)``.
    All four vectors start at zero, giving a Gaussian with mean ``field``
    and unit variance. Each method takes a floating ``field`` of shape
    ``[..., n_hidden]`` on the module's device and preserves its shape and
    dtype. The log partition includes the Gaussian normalization constant.
    Use a wider dtype if the log integral itself exceeds the dtype's range.
    """

    def __init__(self, n_hidden: int, device: torch.device | str | None = None):
        super().__init__()
        if n_hidden < 1:
            raise ValueError("n_hidden must be positive")
        self.n_hidden = n_hidden
        self.theta_plus = nn.Parameter(torch.zeros(n_hidden, device=device))
        self.theta_minus = nn.Parameter(torch.zeros(n_hidden, device=device))
        self.raw_gamma_plus = nn.Parameter(torch.zeros(n_hidden, device=device))
        self.raw_gamma_minus = nn.Parameter(torch.zeros(n_hidden, device=device))

    @property
    def gamma_plus(self) -> Tensor:
        """Precision on h >= 0."""
        return _precision(self.raw_gamma_plus)

    @property
    def gamma_minus(self) -> Tensor:
        """Precision on h < 0."""
        return _precision(self.raw_gamma_minus)

    def _halves(self, field: Tensor) -> _Halves:
        if field.ndim == 0 or field.size(-1) != self.n_hidden:
            raise ValueError(f"field must have shape [..., n_hidden={self.n_hidden}]")
        if not field.is_floating_point():
            raise TypeError("field must be a floating point tensor")

        # y = |h| / sigma has density proportional to exp(z*y - y**2/2), y >= 0.
        gamma = torch.stack((self.gamma_plus, self.gamma_minus), dim=-1)
        # Special functions and tail arithmetic need at least float32.
        dtype = torch.promote_types(gamma.dtype, field.dtype)
        field, gamma = field.to(dtype), gamma.to(dtype)
        sigma = gamma.rsqrt()
        drive = torch.stack((field - self.theta_plus, self.theta_minus - field), dim=-1)
        z = drive * sigma
        cutoff, depth = (6, 20) if z.dtype == torch.float64 else (4, 12)
        tail = z <= -cutoff

        # Complete the square. Keep the inactive branch finite for autograd.
        t = z.clamp_min(-cutoff)
        # erfcx removes the quadratic term analytically on the negative side.
        scaled = torch.special.erfcx(-t.clamp_max(0) / math.sqrt(2))
        log_base = torch.where(
            t <= 0,
            (math.sqrt(math.pi / 2) * scaled).log(),
            0.5 * math.log(2 * math.pi) + torch.special.log_ndtr(t),
        )
        peak = t.relu()
        log_mass = sigma.log() + log_base
        magnitude = sigma * (t + (-log_base - (0.5 * peak) * peak).exp())

        # Far into a tail the magnitude and the derivative of erfcx both
        # involve subtraction of nearly equal quantities.
        # Laplace's continued fraction for the Gaussian Mills ratio, in h units,
        # gives E|h| = 1/(d + 2*gamma/(d + 3*gamma/(d + ...))) and
        # Z = 1/(d + gamma*E|h|). Avoids cancellation even in gamma gradients.
        d = torch.where(tail, -drive, 1.0)
        m = d.reciprocal()
        for k in range(depth, 1, -1):
            m = (d + k * gamma * m).reciprocal()
        log_tail = -(d + gamma * m).log()

        # Keep the large quadratic factor separate: adding it to log(sigma)
        # first would erase the relative widths of two deep wells. Subtract
        # the same constant from both log masses via a difference of squares.
        center = peak.detach().amax(dim=-1, keepdim=True)
        relative = (peak - center) * (0.5 * peak + 0.5 * center)
        offset = ((0.5 * center) * center).squeeze(-1)
        return _Halves(
            torch.where(tail, log_tail, log_mass) + relative,
            offset,
            torch.where(tail, m, magnitude),
            sigma,
            z,
        )

    def log_partition(self, field: Tensor) -> Tensor:
        """Log integral over h for each entry of the floating field [..., n_hidden]."""
        halves = self._halves(field)
        total = halves.log_offset + torch.logsumexp(halves.log_mass, dim=-1)
        return total.to(field.dtype)

    def mean(self, field: Tensor) -> Tensor:
        """Conditional expectation of h for each floating field entry [..., n_hidden]."""
        halves = self._halves(field)
        weights = torch.softmax(halves.log_mass, dim=-1)
        plus, minus = (weights * halves.magnitude).unbind(dim=-1)
        return (plus - minus).to(field.dtype)

    @torch.no_grad()
    def sample(self, field: Tensor) -> Tensor:
        """Draw one h per floating field entry [..., n_hidden] using the PyTorch RNG.

        Choose the half-line by its integrated mass, then sample the truncated
        Gaussian by rejection. There is no clipping or iteration limit.
        """
        halves = self._halves(field)
        # An exponential race in log space avoids rounding a probability to one.
        lp, lm = halves.log_mass.unbind(dim=-1)
        ep, em = torch.empty_like(halves.log_mass).exponential_().log().unbind(dim=-1)
        positive = lp - lm > ep - em
        loc = torch.where(positive, halves.z[..., 0], halves.z[..., 1])
        signed_scale = torch.where(positive, halves.sigma[..., 0], -halves.sigma[..., 1])
        return (signed_scale * _positive_normal(loc)).to(field.dtype)
