"""Writer-independent trajectories and spatial component validation."""

import argparse
import hashlib
import json
import math
import statistics
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from torch import nn
from torch.nn import functional as F

import temporal_boltzmann as tb

SEEDS = (17, 29, 43)
ALPHA = "0.1.0a0"
ARCHIVES = {
    "pendigits": (
        "81/pen+based+recognition+of+handwritten+digits.zip",
        "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64",
        (7494, 3498),
        16,
        100,
    ),
    "optdigits": (
        "80/optical+recognition+of+handwritten+digits.zip",
        "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
        (3823, 1797),
        64,
        16,
    ),
}


def parse(data, n, width, maximum):
    table = torch.tensor([list(map(int, row.split(b","))) for row in data.splitlines()])
    if table.shape != (n, width + 1):
        raise ValueError("unexpected table shape")
    x, y = table[:, :-1], table[:, -1]
    if x.min() < 0 or x.max() > maximum or y.min() < 0 or y.max() > 9:
        raise ValueError("invalid digit data")
    return x.float() / maximum, y.contiguous()


def trajectory(coords):
    xy = coords.reshape(-1, 8, 2)
    delta = xy.diff(dim=1, prepend=xy[:, :1])
    return torch.cat((xy, (delta + 1) / 2), dim=-1)


def check_disjoint(train, test):
    # The published partitions certify writer separation. Check exact feature
    # duplicates independently of labels (processed files have no writer IDs).
    rows = {tuple(row) for row in train.tolist()}
    if any(tuple(row) in rows for row in test.tolist()):
        raise ValueError("exact input overlap across partitions")


def load(cache, name, pilot):
    suffix, digest, counts, width, maximum = ARCHIVES[name]
    cache.mkdir(parents=True, exist_ok=True)
    source = cache / f"{name}.zip"
    if source.exists():
        data = source.read_bytes()
    else:
        with urlopen("https://archive.ics.uci.edu/static/public/" + suffix, timeout=60) as response:
            data = response.read(4_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} SHA-256 mismatch")
    if not source.exists():
        source.write_bytes(data)
    with ZipFile(BytesIO(data)) as archive:
        train = parse(archive.read(name + ".tra"), counts[0], width, maximum)
        if pilot:
            return train, (train[0][:256], None)  # exercise inference without scoring
        test = parse(archive.read(name + ".tes"), counts[1], width, maximum)
    check_disjoint(train[0], test[0])
    return train, test


def checked(x, shape):
    if x.shape != shape or not torch.isfinite(x).all():
        raise ValueError(f"expected finite tensor of shape {shape}")
    return x


def ridge(train, y, test):
    a, b = train.flatten(1).double(), test.flatten(1).double()
    mu = a.mean(0)
    scale = a.std(0, correction=0).clamp_min(1e-6) * math.sqrt(a.size(1))
    a, b = (a - mu) / scale, (b - mu) / scale
    onehot = F.one_hot(y, 10).double()
    intercept = onehot.mean(0)
    gram = a.T @ a
    gram.diagonal().add_(0.001 * len(a))
    w = torch.linalg.solve(gram, a.T @ (onehot - intercept))
    return checked(b @ w + intercept, (len(test), 10))


def nearest(train, y, test):
    ref = train.flatten(1).double()
    ids = [torch.cdist(batch, ref).argmin(1) for batch in test.flatten(1).double().split(256)]
    return y[torch.cat(ids)]


def digit_metrics(pred, truth):
    if truth is None:
        return {}
    checked(pred, truth.shape)
    counts = torch.bincount(truth, minlength=10)
    if counts.min() == 0:
        raise ValueError("macro recall needs all ten classes")
    correct = torch.bincount(truth[pred == truth], minlength=10)
    return {
        "accuracy": correct.sum().item() / len(pred),
        "macro_recall": (correct.double() / counts).mean().item(),
    }


CLASSIFIERS = ("RTDRBM", "SCRBM", "GatedSCRBM-input", "GatedSCRBM-output", "ARTRBM")


def classifier(name):
    if name == "ARTRBM":
        return tb.ARTRBM(tb.RTRBM(4, 48, visible="gaussian"), 48, 10, projection_bias=False)
    if name.startswith("GatedSCRBM-"):
        return tb.GatedSCRBM(4, 48, 10, gate=name.split("-")[1])
    return {"SCRBM": tb.SCRBM, "RTDRBM": tb.RTDRBM}[name](4, 48, 10)


def sequence_scores(model, x):
    # No class information in the recurrent path, even during training.
    logits = model(x)
    if isinstance(model, tb.ARTRBM):
        return checked(logits, (len(x), 10))
    return checked(logits, (*x.shape[:2], 10))[:, -1]


def check_model(model):
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("non-finite parameters")


def fit_supervised(model, scores, x, y, seed, epochs, lr):
    shuffle = torch.Generator().manual_seed(seed + 100)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=shuffle).split(128):
            opt.zero_grad(set_to_none=True)
            logits = scores(model, x[idx])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[idx].reshape(-1))
            checked(loss, ()).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
    check_model(model)
    model.eval()


STACKS = {
    "random-RTDBN": tb.RTDBN,
    "RTDBN": tb.RTDBN,
    "random-AdaptiveRTDBN": tb.AdaptiveRTDBN,
    "pre-adapt-AdaptiveRTDBN": tb.AdaptiveRTDBN,
    "AdaptiveRTDBN": tb.AdaptiveRTDBN,
    "DenoisingRTDBN": tb.DenoisingRTDBN,
}


def encoder(name, x, seed, pilot):
    torch.manual_seed(seed)
    model = STACKS[name](4, [32, 16])
    torch.manual_seed(seed + 200)
    details = {}
    if not name.startswith("random-"):
        history = model.fit(x, epochs=1 if pilot else 6, batch_size=128, lr=0.003, method="cd", k=1)
        details["last_cd_objective"] = [layer[-1] for layer in history]
    if name == "AdaptiveRTDBN":
        details["adapt"] = model.adapt(
            x, epochs=1, lr=0.001, prune_threshold=0.1, split_threshold=0.0, max_layers=2
        )
    if name == "DenoisingRTDBN":
        losses = model.denoise_fit(x, epochs=1 if pilot else 12, lr=0.003, corruption=0.2)
        details["denoise_mse"] = losses[-1]
    check_model(model)
    details["widths"] = [layer.n_hidden for layer in model.layers]
    model.zero_grad(set_to_none=True)
    return model.eval().requires_grad_(False), details


def views(intensities, noise_seed):
    g = torch.Generator().manual_seed(noise_seed)
    clean = intensities[:, None, :].expand(-1, 3, 64)
    noisy = clean + 0.30 * torch.randn(clean.shape, generator=g)
    scores = torch.stack((torch.zeros_like(noisy), 4.0 * (noisy - 0.5)), dim=-1)
    return scores, (clean >= 0.5).long()


REFINERS = ("raw", "running-mean", "patch-bias", "RTDFHead")
PATCHES = torch.arange(16).reshape(4, 4).repeat_interleave(2, 0).repeat_interleave(2, 1).flatten()


class PatchBias(nn.Module):
    """Position-only control: same patches, no learned interactions or memory."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(16, 2))

    def forward(self, logits):
        return logits + self.bias[PATCHES]


def pixel_scores(model, unary):
    return checked(model(unary), (len(unary), 3, 64, 2))


def refine(name, train, masks, test, seed, pilot):
    if name == "raw":
        return checked(test, (len(test), 3, 64, 2))
    if name == "running-mean":
        return checked(
            test.cumsum(1) / torch.arange(1, 4)[None, :, None, None], (len(test), 3, 64, 2)
        )
    torch.manual_seed(seed)
    model = tb.RTDFHead(PATCHES, 2, 32, iterations=3) if name == "RTDFHead" else PatchBias()
    fit_supervised(model, pixel_scores, train, masks, seed, 1 if pilot else 12, 0.01)
    with torch.no_grad():
        return torch.cat([pixel_scores(model, x) for x in test.split(128)])


def pixel_metrics(scores, truth):
    checked(scores, (*truth.shape, 2))
    pred = scores.argmax(-1)
    return {
        "iou": (pred & truth).sum().item() / (pred | truth).sum().item(),
        "pixel_accuracy": (pred == truth).sum().item() / truth.numel(),
        "ce_nats": F.cross_entropy(scores.flatten(0, 1), truth.flatten()).item(),
    }


def benchmark(pen, optical, seed, pilot):
    rows = []

    def record(task, name, start, metrics, details=None):
        seconds = perf_counter() - start
        rows.append(
            {
                "task": task,
                "seed": seed,
                "model": name,
                "seconds": seconds,
                "metrics": metrics,
                "details": details or {},
            }
        )
        print(f"{seed} {name:24s} {seconds:7.3f}s {metrics}", flush=True)

    (train, y), (test, truth) = pen
    x, query = trajectory(train), trajectory(test)
    for name in ("1-NN", "input-ridge", *CLASSIFIERS, *STACKS):
        start = perf_counter()
        details = {}
        if name == "1-NN":
            pred = nearest(train, y, test)
        elif name == "input-ridge":
            pred = ridge(x, y, query).argmax(-1)
        elif name in CLASSIFIERS:
            torch.manual_seed(seed)
            model = classifier(name)
            fit_supervised(
                model, sequence_scores, 4 * (x - 0.5), y, seed, 1 if pilot else 24, 0.006
            )
            with torch.no_grad():
                scores = torch.cat(
                    [sequence_scores(model, batch) for batch in (4 * (query - 0.5)).split(256)]
                )
                pred = scores.argmax(-1)
        else:
            model, details = encoder(name, x, seed, pilot)
            width = details["widths"][-1]
            with torch.no_grad():
                a = checked(model(x), (len(x), 8, width))
                b = checked(model(query), (len(query), 8, width))
                pred = ridge(a, y, b).argmax(-1)
        checked(pred, (len(test),))
        metrics = {} if pilot else digit_metrics(pred, truth)
        record("pendigits", name, start, metrics, details)

    # The digit identity in the last column of OptDigits is never an input or a target.
    (images, _), (unseen, _) = optical
    unary, masks = views(images, seed + 300)
    inputs, target = views(unseen, seed + 400)
    for name in REFINERS:
        start = perf_counter()
        scores = refine(name, unary, masks, inputs, seed, pilot)
        metrics = {}
        if not pilot:
            for i in (0, 2):
                for key, value in pixel_metrics(scores[:, i], target[:, i]).items():
                    metrics[f"view{i + 1}_{key}"] = value
        record("optdigits", name, start, metrics)
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["model"], {})
        for key, score in row["metrics"].items():
            group.setdefault(key, []).append(score)
    return {
        name: {
            metric: {"mean": statistics.mean(xs), "sd": statistics.stdev(xs)}
            for metric, xs in group.items()
        }
        for name, group in groups.items()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="outside the checkout")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="train only; no scores or files")
    mode.add_argument("--output", type=Path, help="new JSON result file")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("choose a new output file")
    if version("temporal-boltzmann") != ALPHA:
        parser.error(f"expected temporal-boltzmann=={ALPHA}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    pen = load(args.cache, "pendigits", args.pilot)
    optical = load(args.cache, "optdigits", args.pilot)
    wall, cpu = perf_counter(), process_time()
    rows = []
    for seed in SEEDS[:1] if args.pilot else SEEDS:
        rows.extend(benchmark(pen, optical, seed, args.pilot))
    timing = {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}
    print(timing, flush=True)
    if args.output:
        result = {
            "temporal_boltzmann": ALPHA,
            "torch": str(torch.__version__),
            "threads": torch.get_num_threads(),
            **timing,
            "data": {
                name: {"sha256": digest, "train_test_counts": counts}
                for name, (_, digest, counts, _, _) in ARCHIVES.items()
            },
            "rows": rows,
            "summary": summarize(rows),
        }
        content = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as f:
            f.write(content)


if __name__ == "__main__":
    main()
