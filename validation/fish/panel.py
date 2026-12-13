"""Frozen training protocol for the reduced zebrafish panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import temporal_boltzmann as tb

from .predict import bases, encode, evaluate, predict

SEEDS = (11, 29, 47)
MODELS = (
    "static",
    "static_drelu",
    "diagonal",
    "binary",
    "diagonal_drelu",
    "recurrent_drelu",
    "transfer_frozen",
    "transfer_slow",
    "joint_pretrained",
    "multilag",
    "causal_attention",
    "learned_graph",
    "fixed_graph",
    "observed",
    "reservoir",
    "multimodal",
    "TRBM",
)
SUBJECTS = ("subject_binary", "subject_categorical")


def fit(name, x, seed, epochs=30, cond=None):
    torch.manual_seed(seed)
    opts = {}
    if name in ("transfer_frozen", "transfer_slow", "joint_pretrained"):
        src = fit("static_drelu", x, seed, epochs)
        torch.manual_seed(seed)
        if name == "joint_pretrained":
            m = tb.RTRBM(6, 4, hidden="drelu")
            with torch.no_grad():
                m.W.copy_(src.W)
            m.units.law.load_state_dict(src.units.law.state_dict())
        else:
            m = tb.TransferRTRBM(src.W.detach())
            opts["w_lr_scale"] = 0.0 if name == "transfer_frozen" else 0.01
    elif name in SUBJECTS:
        cat = name == "subject_categorical"
        m = tb.HDRBM(12 if cat else 6, 4, 1, categories=[2] * 6 if cat else None)
    elif name == "TRBM":
        m = tb.TRBM(6, 4)
    elif name == "multimodal":
        m = tb.RTMRBM((3, 3), 4)
    elif name in ("learned_graph", "fixed_graph"):
        m = tb.SRTRBM(
            6,
            4,
            visible_groups=[0, 0, 0, 1, 1, 1],
            hidden_groups=[0, 0, 1, 1],
            graph=[[1, 0], [1, 1]] if name == "fixed_graph" else None,
        )
    elif name in ("observed", "reservoir"):
        m = (tb.CRBM if name == "observed" else tb.EchoStateCRBM)(6, 4)
    else:
        recurrence = {
            "binary": "linear",
            "static": "none",
            "static_drelu": "none",
            "diagonal": "diagonal",
            "diagonal_drelu": "diagonal",
            "recurrent_drelu": "linear",
            "causal_attention": "attention",
            "multilag": "multilag",
        }[name]
        m = tb.RTRBM(
            6,
            4,
            hidden="drelu" if name.endswith("_drelu") else "bernoulli",
            recurrence=recurrence,
            temporal_lags=(1, 2) if name == "multilag" else (1,),
        )
    torch.manual_seed(1000 + seed)
    if name == "TRBM":
        optimizer = torch.optim.Adam(m.parameters(), lr=0.02)
        for _ in range(epochs):
            for b in torch.randperm(len(x)).split(64):
                optimizer.zero_grad()
                (m.loss(x[b]) / x.size(1)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
    else:
        m.fit(
            encode(m, x),
            epochs=epochs,
            batch_size=64,
            lr=0.02,
            method="exact",
            **opts,
            **(cond or {}),
        )
    return m.eval()


def complete(m, observed, seed):
    torch.manual_seed(seed + 5000)
    a, b = m.complete(observed.repeat(32, 1, 1), None, k=10)
    torch.testing.assert_close(a, observed.repeat(32, 1, 1))
    return b.reshape(32, *observed.shape).mean(0)


def run(data, out):
    rows = []
    fish = {}
    for i in [4, 7]:
        with np.load(data / f"fish{i}.npz", allow_pickle=False) as f:
            train, val, test = [
                torch.tensor(f[k], dtype=torch.float32) for k in ("train", "valid", "test")
            ]
            fish[i] = (train, val, test)
            print(i, train.shape, val.shape, test.shape, flush=True)
        for split, block in [("valid", val), ("test", test)]:
            for key, (s, l) in bases(train, block):
                rows.append(
                    dict(fish=i, model=key, seed=None, split=split, **evaluate(s, l, block))
                )
    for i in [4, 7, "pooled"]:
        pooled = i == "pooled"
        if pooled:
            batches = list(zip(*fish.values(), strict=True))
            train, val, test = [torch.cat(pair) for pair in batches]
            factors = [
                {"covariates": torch.cat([-torch.ones(len(a), 1), torch.ones(len(b), 1)])}
                for a, b in batches
            ]
        else:
            train, val, test = fish[i]
        for seed in SEEDS:
            for key in ("binary",) + SUBJECTS if pooled else MODELS:
                cond = factors if key in SUBJECTS else [{}, {}, {}]
                m = fit(key, train, seed, cond=cond[0])
                for j, (split, block) in enumerate([("valid", val), ("test", test)], 1):
                    s, l = predict(m, block, cond[j])
                    metrics = evaluate(s, l, block)
                    with torch.no_grad():
                        nll = -m.log_prob(encode(m, block), **cond[j]).mean() / block.size(1)
                    torch.testing.assert_close(
                        nll, torch.tensor(metrics["nll"]), atol=2e-5, rtol=1e-5
                    )
                    row = dict(fish=i, model=key, seed=seed, split=split, **metrics)
                    if not pooled and split == "test":
                        row["segment_nll"] = [
                            evaluate(s, q, b)["predictive_nll"]
                            for q, b in zip(l.chunk(3), block.chunk(3), strict=True)
                        ]
                    if key == "multimodal":
                        y = block[:, :, 3:]
                        row["completion_brier"] = float(
                            (complete(m, block[:, :, :3], seed) - y).square().mean()
                        )
                        row["mean_brier"] = float(
                            (train[:, :, 3:].mean((0, 1)) - y).square().mean()
                        )
                    if key.endswith("drelu") or key == "joint_pretrained":
                        with torch.no_grad():
                            h = m(block)
                            row.update(
                                min_mean=h.min().item(),
                                max_mean=h.max().item(),
                                outside_unit_interval=((h < 0) | (h > 1)).float().mean().item(),
                            )
                    rows.append(row)
                print(i, seed, key, round(metrics["predictive_nll"], 5), flush=True)
            tmp = out.with_suffix(".partial")
            tmp.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prepared", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.prepared, args.out)
