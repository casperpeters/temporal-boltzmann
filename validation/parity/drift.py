"""Local error versus compounded filtering error on fixed real checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .historical import load_reference, same_weights


@torch.no_grad()
def forced(m, x, reference, *, regroup=False):
    out = [(x[:, 0] @ m.W.T + m.b_init).sigmoid()]
    for t in range(1, x.shape[1]):
        w = x[:, t] @ m.W.T
        u = reference[:, t - 1] @ m.U.T
        out.append(((w + u + m.b) if regroup else w + (u + m.b)).sigmoid())
    return torch.stack(out, 1)


def reset_filter(apply, x, length):
    """Keep the batch and all observations, resetting only at block starts."""
    return torch.cat([apply(block) for block in x.split(length, dim=1)], dim=1)


def stats(x, y):
    diff = (x - y).abs()
    if not torch.isfinite(diff).all():
        raise FloatingPointError("invalid comparison")
    idx = (diff.amax((0, 2)) > 0.01).nonzero().flatten()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "over_01": int((diff > 0.01).sum()),
        "first_step_over_01": int(idx[0]) + 1 if len(idx) else None,
    }


@torch.no_grad()
def analyze(root, i, reference, cuda):
    with np.load(root / f"fish{i}.npz", allow_pickle=False) as z:
        full = z["full"]
        x = torch.tensor(full.reshape(3, -1, full.shape[-1]), dtype=torch.float32)
        old, m = same_weights(x, len(z["b_h"]), reference, z)
    ref = old._parallel_recurrent_sample_r_given_v(old.V).permute(2, 1, 0)
    new = m(x)
    out = {
        "fish": i,
        "free_history": stats(ref, new),
        "same_history": stats(ref, forced(m, x, ref)),
        "same_history_regrouped": stats(ref, forced(m, x, ref, regroup=True)),
    }
    # Post hoc: use each checkpoint's training sequence length, plus two longer
    # reset intervals. Reuse the same input tensors, strides and batch size.
    out["resets"] = {}
    for length in ({4: 35, 7: 15}[i], 100, 250):
        segmented = reset_filter(old._parallel_recurrent_sample_r_given_v, old.V, length)
        out["resets"][str(length)] = stats(segmented.permute(2, 1, 0), reset_filter(m, x, length))
    # Reorder additions only; use the alpha matmuls/layout for both products.
    grouped = [new[:, 0]]
    for t in range(1, x.size(1)):
        grouped.append((x[:, t] @ m.W.T + grouped[-1] @ m.U.T + m.b).sigmoid())
    grouped = torch.stack(grouped, 1)
    out["grouping_vs_archive"] = stats(ref, grouped)
    out["grouping_vs_alpha"] = stats(new, grouped)
    if cuda:
        out["cuda32_vs_cpu32"] = stats(new, m.cuda()(x.cuda()).cpu())
        m.cpu()
    default = torch.get_default_dtype()
    try:
        # The archive creates the recurrent buffer using the default dtype.
        torch.set_default_dtype(torch.float64)
        old.W, old.U, old.b_h, old.b_v, old.b_init = [p.double() for p in old.params]
        ref64 = old._parallel_recurrent_sample_r_given_v(old.V.double()).permute(2, 1, 0)
        new64 = m.double()(x.double())
        out["double"] = stats(ref64, new64)
        out["archive32_vs_64"] = stats(ref, ref64)
        out["alpha32_vs_64"] = stats(new, new64)
        if cuda:
            out["cuda64_vs_cpu64"] = stats(
                new64, m.cuda()(x.to(device="cuda", dtype=torch.double)).cpu()
            )
    finally:
        torch.set_default_dtype(default)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pinned", type=Path)
    ap.add_argument("prepared", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ref = load_reference(args.pinned)
    rows = [analyze(args.prepared, i, ref, args.cuda) for i in [4, 7]]
    print(rows)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
