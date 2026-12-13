"""Differential checks against the unmodified eLife implementation, not a new trainer."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import temporal_boltzmann as tb

PIN = "de1dec66151af5440d79141fb9d122367ed1a3bd"
NAMES = ("W", "U", "b", "a", "b_init")


SOURCE_DIGESTS = {
    "models/RTRBM.py": "ca0f01a4fbfbab7911ce5ef775c1f67e66f3ead671c415309d18519fa2f221c0",
    "utils/lr_scheduler.py": "317829828a3cf92b440f7ce4db05cded535b3d9ec403a994a51b452071060997",
}


def load_reference(root):
    # Supply a fresh trusted `git archive` of the pinned commit, not a working tree.
    package = root.resolve() / "zebrafish_rtrbm"
    sources = {}
    for key, digest in SOURCE_DIGESTS.items():
        sources[key] = (package / key).read_bytes()
        if hashlib.sha256(sources[key]).hexdigest() != digest:
            raise ValueError(f"not the historical source: {key}")
    for d in ("", "models", "utils"):
        if (package / d / "__init__.py").read_bytes() or (package / d / "__pycache__").exists():
            raise ValueError("use a fresh git archive and python -B")
    if any(name.split(".")[0] == "zebrafish_rtrbm" for name in sys.modules):
        raise ValueError("start a new Python process")
    # Never add the user-supplied tree to sys.path. A sibling package or
    # extension can shadow even a correctly hashed .py file.
    with tempfile.TemporaryDirectory() as isolated:
        clean = Path(isolated) / "zebrafish_rtrbm"
        for d in ("", "models", "utils"):
            (clean / d).mkdir()
            (clean / d / "__init__.py").touch()
        for key, source in sources.items():
            (clean / key).write_bytes(source)
        sys.path.insert(0, isolated)
        try:
            from zebrafish_rtrbm.models.RTRBM import RTRBM

            return RTRBM
        finally:
            sys.path.pop(0)


def params(m):
    return [getattr(m, k) for k in NAMES]


def matched_gradient(m, x, v, h):
    """Differentiate log-score contrast, reproducing the archive's CD statistic.

    State axis is third. In the negative phase, retain derivative through b_t
    (including its dependence on W) but replace only the direct W derivative
    with each *paired* sampled product. Inputs are fixed historical draws.
    """
    tr = m._run(x)
    pos = m.units.score(x, m.W, tr.hidden_bias, tr.visible_bias)
    neg = m.units.score(v, m.W.detach(), tr.hidden_bias.unsqueeze(2), tr.visible_bias.unsqueeze(2))
    # Accumulate one contraction per state; a single large fp32 GEMM sums
    # many identical fractional contributions and loses precision here.
    product = torch.stack(
        [(hs * (vs @ m.W.T)).sum(-1) for hs, vs in zip(h.unbind(2), v.unbind(2), strict=True)], 2
    )
    surrogate = (pos - (neg + product).mean(2)).sum(1).mean()
    return torch.autograd.grad(surrogate, params(m))


def maxima(p, q):
    return {
        k: float((a.detach() - b.detach()).abs().max()) for k, a, b in zip(NAMES, p, q, strict=True)
    }


def same_weights(x, h, reference, weights=None):
    old = reference(x.permute(2, 1, 0).contiguous().clone(), h, device="cpu")
    m = tb.RTRBM(x.size(-1), h)
    with torch.no_grad():
        for k, a, b in zip(("W", "U", "b_h", "b_v", "b_init"), old.params, params(m), strict=True):
            if weights is None:
                a.normal_(0, 0.28)
            else:
                a.copy_(torch.from_numpy(weights[k]))
            b.copy_(a)
    return old, m


def check_cd(x, h, reference, seed, k):
    torch.manual_seed(seed)
    old, m = same_weights(x, h, reference)
    r = old._parallel_recurrent_sample_r_given_v(old.V)
    err = float((r.permute(2, 1, 0) - m(x).detach()).abs().max())
    fn = torch.bernoulli
    draws = []

    def log_draw(p):
        sampled = fn(p)
        draws.append((p.permute(2, 1, 0), sampled.permute(2, 1, 0)))
        return sampled

    with patch.object(torch, "bernoulli", log_draw):
        bh, bv, hk, vk = old.CD(old.V, r, CDk=k + 1)
    old.dparams = old.grad(old.V, r, hk, vk, bv, bh)
    g = matched_gradient(m, x, vk.permute(2, 1, 3, 0), hk.permute(2, 1, 3, 0))
    errors = []

    def replay(p):
        p_old, s = draws.pop(0)
        errors.append(float((p_old - p).abs().max()))
        return s

    with patch.object(torch, "bernoulli", replay):
        obj, last = m._contrast(x, k, x)
    if len(draws) != 1 or not torch.equal(last, vk[..., -1].permute(2, 1, 0)):
        raise AssertionError("Gibbs states not aligned")
    native = torch.autograd.grad(-x.size(1) * obj, params(m))
    gradient = maxima(g, old.dparams)
    contrast = maxima(native, old.dparams)
    old.update_grad(lr=0.01)
    updated = [p.detach() + 0.01 * grad for p, grad in zip(params(m), g, strict=True)]
    update = maxima(updated, old.params)
    if not (
        err < 1e-6
        and max(errors) < 1e-6
        and max(gradient.values()) < 2e-5
        and max(update.values()) < 1e-6
    ):
        raise AssertionError((err, max(errors), gradient, update))
    return {
        "seed": seed,
        "transitions": k,
        "filter": err,
        "conditional": max(errors),
        "matched_gradient": gradient,
        "matched_sgd": update,
        "unmodified_final_state_gradient": contrast,
    }


@torch.no_grad()
def checkpoint(root, i, reference):
    with np.load(root / f"fish{i}.npz", allow_pickle=False) as store:
        # Restore sequential context across all adjacent windows within each segment.
        full = store["full"]
        x = torch.tensor(full.reshape(3, -1, full.shape[-1]), dtype=torch.float32)
        old, m = same_weights(x, len(store["b_h"]), reference, store)
    r = old._parallel_recurrent_sample_r_given_v(old.V).permute(2, 1, 0)
    delta = (r - m(x)).abs()
    if not torch.isfinite(delta).all():
        raise FloatingPointError("nonfinite filter")
    return {
        "fish": i,
        "shape": list(x.shape),
        "hidden": m.n_hidden,
        "mean_abs": delta.mean().item(),
        "max_abs": delta.max().item(),
        "over_1e_4": int((delta > 1e-4).sum()),
        "entries": delta.numel(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pinned", type=Path)
    ap.add_argument("prepared", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    reference = load_reference(args.pinned)
    results = {"reference": PIN, "torch": torch.__version__, "cd": [], "checkpoints": []}
    for seed in range(5):
        x = tb.synthetic_chain(7, 12, 9, seed=seed + 60)
        for k in (1, 14):
            results["cd"].append(check_cd(x, 5, reference, seed, k))
    for i in [4, 7]:
        results["checkpoints"].append(checkpoint(args.prepared, i, reference))
    print(results["checkpoints"])
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
