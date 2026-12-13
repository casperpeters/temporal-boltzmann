"""One-slice exponential families. Scores are negative free energies."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def states(n, w, b, *, visible_workspace=0):
    if n > 16 or (1 << n) * (b.numel() + w.numel() + visible_workspace) > 16_000_000:
        raise ValueError("exact state space too large; use contrastive divergence")
    indices = torch.arange(1 << n, device=w.device)
    return ((indices[:, None] >> torch.arange(n, device=w.device)) & 1).to(w)


class Units(nn.Module):
    def check(self, v):
        if ((v < 0) | (v > 1)).any():
            raise ValueError("Bernoulli data must be in [0,1]")

    def check_support(self, v):
        if (v != v.round()).any():
            raise ValueError("exact likelihood requires binary observations")

    def mean(self, v, w, b):
        return (v @ w.T + b).sigmoid()

    def score(self, v, w, b, a):
        return (a * v).sum(-1) + F.softplus(v @ w.T + b).sum(-1)

    def normalizer(self, w, b, a):
        v = states(w.size(1), w, b, visible_workspace=a.numel())
        return self.score(v, w, b.unsqueeze(-2), a.unsqueeze(-2)).logsumexp(-1)

    def visible_mean(self, r, w, a):
        return (a + r @ w).sigmoid()

    @torch.no_grad()
    def chain(self, v, w, b, a, k):
        for _ in range(k):
            h = torch.bernoulli(self.mean(v, w, b))
            v = torch.bernoulli(self.visible_mean(h, w, a))
        return v


class Continuous(Units):
    def check(self, v):
        # Finite real tensors are already checked at the model boundary.
        if not v.is_floating_point():
            raise ValueError("expected real observations")

    check_support = check


class Gaussian(Continuous):
    """Standardized visible interactions; conditional mean a + sigma * W.T h."""

    def __init__(self, v, learn):
        super().__init__()
        if learn:
            self.log_scale = nn.Parameter(torch.zeros(v))
        else:
            self.register_buffer("log_scale", torch.zeros(v))

    @property
    def sigma(self):
        return self.log_scale.clamp(-6, 6).exp()

    def mean(self, v, w, b):
        return ((v / self.sigma) @ w.T + b).sigmoid()

    def score(self, v, w, b, a):
        return F.softplus((v / self.sigma) @ w.T + b).sum(-1) - 0.5 * (
            (v - a) / self.sigma
        ).square().sum(-1)

    def normalizer(self, w, b, a):
        h = states(w.size(0), w, b)
        shift = h @ w
        logits = b @ h.T + (a / self.sigma) @ shift.T + 0.5 * shift.square().sum(-1)
        return (
            logits.logsumexp(-1) + self.sigma.log().sum() + 0.5 * w.size(1) * math.log(2 * math.pi)
        )

    def visible_mean(self, r, w, a):
        return a + self.sigma * (r @ w)

    @torch.no_grad()
    def chain(self, v, w, b, a, k):
        for _ in range(k):
            h = torch.bernoulli(self.mean(v, w, b))
            v = self.visible_mean(h, w, a) + self.sigma * torch.randn_like(v)
        return v


class DirectGaussian(Gaussian):
    """Directly learned sigma. The model supplies W/sigma as the interaction."""

    def __init__(self, v):
        nn.Module.__init__(self)
        self.scale = nn.Parameter(torch.ones(v))

    @property
    def sigma(self):
        return self.scale


class SpikeSlab(Continuous):
    """Mittelman et al. (28), with a sufficient precision bound and linear visible field."""

    def __init__(self, v, h):
        super().__init__()
        self.mu = nn.Parameter(torch.ones(h))
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.log_precision = nn.Parameter(torch.zeros(()))
        self.raw_phi = nn.Parameter(torch.full((h, v), -5.0))

    @property
    def precision(self):
        return self.log_precision.clamp(-6, 6).exp()

    @property
    def alpha(self):
        return self.log_alpha.clamp(-6, 6).exp()

    def phi(self, w):
        # (w_i v)^2 <= V * sum_j w_ij^2 v_j^2. Keeps every collapsed
        # precision positive definite without a spectral decomposition.
        # Tie the slack to W as well: absent edges cannot convey information via variance.
        return w.square() * (F.softplus(self.raw_phi) + w.size(1) / self.alpha)

    def logits(self, v, w, b):
        f = v @ w.T
        return b + self.mu * f + 0.5 * (f.square() / self.alpha - v.square() @ self.phi(w).T)

    def mean(self, v, w, b):
        return self.logits(v, w, b).sigmoid()

    def score(self, v, w, b, a):
        return (a * v - 0.5 * self.precision * v.square()).sum(-1) + F.softplus(
            self.logits(v, w, b)
        ).sum(-1)

    def normalizer(self, w, b, a):
        n = w.size(1)
        if n > 64 or w.size(0) > 12 or 2 ** w.size(0) * (a.numel() + n * n) > 2_000_000:
            raise ValueError("exact spike-slab state space too large")
        h = states(w.size(0), w, b)
        prec = (
            torch.diag_embed(self.precision + h @ self.phi(w))
            - (w.T @ (h[:, :, None] * w)) / self.alpha
        )
        chol = torch.linalg.cholesky(prec)
        field = a.unsqueeze(-2) + (h * self.mu) @ w
        z = torch.linalg.solve_triangular(chol, field.unsqueeze(-1), upper=False)
        logits = (
            b @ h.T + 0.5 * z.square().sum((-1, -2)) - chol.diagonal(dim1=-1, dim2=-2).log().sum(-1)
        )
        return logits.logsumexp(-1) + 0.5 * n * math.log(2 * math.pi)

    def visible_mean(self, r, w, a):
        # Plug-in reconstruction using the active slab prior mean.
        return (a + (r * self.mu) @ w) / (self.precision + r @ self.phi(w))

    @torch.no_grad()
    def chain(self, v, w, b, a, k):
        for _ in range(k):
            h = torch.bernoulli(self.mean(v, w, b))
            active = h * (self.mu + v @ w.T / self.alpha + torch.randn_like(h) / self.alpha.sqrt())
            prec = self.precision + h @ self.phi(w)
            v = (a + active @ w) / prec + torch.randn_like(v) / prec.sqrt()
        return v


class DoubleRectified(Units):
    """Binary visibles, continuous hidden states; history uses their analytic means."""

    def __init__(self, h):
        super().__init__()
        from .drelu import DReLU

        self.law = DReLU(h)

    def mean(self, v, w, b):
        return self.law.mean(v @ w.T + b)

    def score(self, v, w, b, a):
        return (a * v).sum(-1) + self.law.log_partition(v @ w.T + b).sum(-1)

    @torch.no_grad()
    def chain(self, v, w, b, a, k):
        for _ in range(k):
            h = self.law.sample(v @ w.T + b)
            v = torch.bernoulli(self.visible_mean(h, w, a))
        return v


def make_units(v, h, visible, hidden, learn):
    if visible == "gaussian" and hidden == "bernoulli":
        return Gaussian(v, learn)
    if learn:
        raise ValueError("learn_variance requires Gaussian visibles and binary hiddens")
    if visible == "gaussian" and hidden == "spike_slab":
        return SpikeSlab(v, h)
    if visible == "bernoulli" and hidden == "drelu":
        return DoubleRectified(h)
    if visible == "bernoulli" and hidden == "bernoulli":
        return Units()
    raise ValueError(f"unsupported family {visible}/{hidden}")


class Categorical(Units):
    """Independent softmax blocks conditional on h; inputs are concatenated one-hot blocks."""

    def __init__(self, v, categories):
        super().__init__()
        self.groups = tuple(categories)
        if any(type(n) is not int or n < 2 for n in self.groups) or sum(self.groups) != v:
            raise ValueError("category counts must each be >=2 and sum to n_visible")

    def check(self, v):
        super().check(v)
        self.check_support(v)
        if any((g.sum(-1) != 1).any() for g in v.split(self.groups, -1)):
            raise ValueError("one active level required per item")

    def normalizer(self, w, b, a):
        h = states(w.size(0), w, b, visible_workspace=a.numel())
        logits = h @ w + a.unsqueeze(-2)
        return (b @ h.T + sum(z.logsumexp(-1) for z in logits.split(self.groups, -1))).logsumexp(-1)

    def visible_mean(self, r, w, a):
        return torch.cat([z.softmax(-1) for z in (a + r @ w).split(self.groups, -1)], -1)

    @torch.no_grad()
    def chain(self, v, w, b, a, k):
        for _ in range(k):
            h = torch.bernoulli(self.mean(v, w, b))
            probs = self.visible_mean(h, w, a)
            v = torch.cat(
                [
                    torch.distributions.OneHotCategorical(probs=g).sample()
                    for g in probs.split(self.groups, -1)
                ],
                -1,
            )
        return v
