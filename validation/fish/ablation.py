"""Post hoc ablation of half-potentials and multi-step marginal forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import temporal_boltzmann as tb

from .panel import SEEDS, fit
from .predict import evaluate, predict, states


def build(x, seed, kind, learn, epochs=30):
    torch.manual_seed(seed)
    m = tb.RTRBM(6, 4, hidden="drelu", recurrence=kind)
    m.units.law.requires_grad_(learn)
    torch.manual_seed(seed + 1000)
    m.fit(x, method="exact", epochs=epochs, batch_size=64, lr=0.02)
    return m.eval()


@torch.no_grad()
def horizon(m, prefix, steps, draws=32):
    # Only for a single hidden-bias pathway. Integrate the current frame,
    # sample trajectories from that normalized distribution to advance time.
    if m.recurrence not in ("linear", "diagonal") or m.A is not None:
        raise ValueError("one hidden pathway required")
    w, u = m._weights()
    r = m(prefix)[:, -1]
    s = states(prefix)
    out = []
    for t in range(steps):
        b = m.b + r @ u.T
        p = m.units.score(s, w, b[:, None, :], m.a).softmax(-1)
        out.append((p @ s).reshape(-1, len(prefix), s.shape[-1]).mean(0))
        if t == steps - 1:
            break
        if not t:
            p = p.repeat(draws, 1)
            b = b.repeat(draws, 1)
        sample = s[torch.multinomial(p, 1).squeeze(-1)]
        r = m.units.mean(sample, w, b)
    return torch.stack(out, 1)


def markov(train, prefix):
    xp = train[:, :-1]

    def trans(z):
        return ((z * train[:, 1:]).sum((0, 1)) + 0.5) / (z.sum((0, 1)) + 1)

    a, b = trans(1 - xp), trans(xp)
    seq = [prefix[:, -1]]
    for _ in range(4):
        seq.append(a + (b - a) * seq[-1])
    return torch.stack(seq[1:], 1)


def run(root, out):
    rows = []
    for i in [4, 7]:
        with np.load(root / f"fish{i}.npz", allow_pickle=False) as data:
            train, test = [torch.tensor(data[k], dtype=torch.float32) for k in ("train", "test")]
        prefix = test[:, :6]

        def brier(p, test=test):
            if not torch.isfinite(p).all():
                raise FloatingPointError("invalid forecasts")
            return (p - test[:, 6:]).square().mean((0, 2)).tolist()

        rows.append(
            {"fish": i, "model": "markov", "seed": None, "horizons": brier(markov(train, prefix))}
        )
        for seed in SEEDS:
            for kind in ("diagonal", "linear"):
                for law in ("bernoulli", "gaussian", "drelu"):
                    if law == "bernoulli":
                        m = fit("binary" if kind == "linear" else "diagonal", train, seed)
                    else:
                        m = build(train, seed, kind, law == "drelu")
                    torch.manual_seed(5000 + seed)
                    score = evaluate(*predict(m, test, {}), test)
                    forecasts = torch.cat([horizon(m, x, 4) for x in prefix.split(32)])
                    rows.append(
                        {
                            "fish": i,
                            "model": kind + "_" + law,
                            "seed": seed,
                            "horizons": brier(forecasts),
                            **score,
                        }
                    )
                    print(i, seed, kind, law, score["predictive_nll"], flush=True)
    out.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.prepared, args.out)
