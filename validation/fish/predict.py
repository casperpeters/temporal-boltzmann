"""Exact prefix predictions on small binary panels (not Gibbs reconstructions)."""

import torch
from torch.nn.functional import one_hot

from temporal_boltzmann import TRBM


def states(x):
    n = x.shape[-1]
    if n > 10:
        raise ValueError("only small panels")
    return ((torch.arange(2**n)[:, None] >> torch.arange(n)) & 1).to(x)


def encode(m, x):
    if getattr(m, "visible", None) == "categorical":
        return one_hot(x.long(), 2).flatten(-2).to(x)
    return x


@torch.no_grad()
def predict(m, x, cond):
    s = states(x)
    if isinstance(m, TRBM):
        first, trans, z, o = m._tables()
        emission = s @ o.T + (1 - s) @ z.T
        prior = first.expand(len(x), -1)
        rows = []
        for post, _ in m._filter(x):
            rows.append((prior[:, None, :] + emission).logsumexp(-1))
            prior = (post.unsqueeze(-1) + trans).logsumexp(1)
        return s, torch.stack(rows, 1)
    tr = m._run(encode(m, x), **cond)
    # The current observation enters means, NOT current biases. Enumerate
    # every candidate using those history-only fields; normalize each slice.
    scores = m.units.score(
        encode(m, s), tr.weights, tr.hidden_bias.unsqueeze(2), tr.visible_bias.unsqueeze(2)
    )
    return s, scores.log_softmax(-1)


def evaluate(s, logp, x):
    if not torch.isfinite(logp).all():
        raise FloatingPointError("invalid predictions")
    weights = 2 ** torch.arange(x.size(-1))
    obs = logp.gather(2, (x.long() @ weights).unsqueeze(-1)).squeeze(-1)
    brier = ((logp.exp() @ s - x) ** 2).mean(-1)
    return {
        "nll": -obs.mean().item(),
        "brier": brier[:, 1:].mean().item(),
        "predictive_nll": -obs[:, 1:].mean().item(),
    }


def bases(train, test):
    s = states(train)
    mu = (train.sum((0, 1)) + 0.5) / (train.shape[0] * train.shape[1] + 1)

    def independent(p):
        return p.log() @ s.T + (-p).log1p() @ (1 - s).T

    iid = independent(mu).expand(len(test), test.size(1), -1)
    yield "iid", (s, iid)
    prev, now = train[:, :-1], train[:, 1:]

    def freq(mask):
        return ((mask * now).sum((0, 1)) + 0.5) / (mask.sum((0, 1)) + 1)

    p = torch.where(test[:, :-1].bool(), freq(prev), freq(1 - prev))
    yield "markov", (s, torch.cat([iid[:, :1], independent(p)], 1))
