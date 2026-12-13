"""CPU experiment on CMU motion capture subject 35."""

import argparse
import hashlib
import json
import platform
import ssl
import time
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

import temporal_boltzmann as tb

HERE = Path(__file__).resolve().parent
URL = "https://mocap.cs.cmu.edu/subjects/35/"
DIGESTS = {
    name: sha
    for sha, name in (line.split() for line in (HERE / "SHA256SUMS").read_text().splitlines())
}
TRAIN = (*range(1, 26), *range(28, 34))
TEST = {"walk": 34, "run": 26}
SCHEMA = {
    "root": 6,
    "lowerback": 3,
    "upperback": 3,
    "thorax": 3,
    "lowerneck": 3,
    "upperneck": 3,
    "head": 3,
    "rclavicle": 2,
    "rhumerus": 3,
    "rradius": 1,
    "rwrist": 1,
    "rhand": 2,
    "rfingers": 1,
    "rthumb": 2,
    "lclavicle": 2,
    "lhumerus": 3,
    "lradius": 1,
    "lwrist": 1,
    "lhand": 2,
    "lfingers": 1,
    "lthumb": 2,
    "rfemur": 3,
    "rtibia": 1,
    "rfoot": 2,
    "rtoes": 1,
    "lfemur": 3,
    "ltibia": 1,
    "lfoot": 2,
    "ltoes": 1,
}
ALL = [joint for joint, n in SCHEMA.items() for _ in range(n)]
KEEP = torch.tensor([not j.endswith("clavicle") for j in ALL])
LABELS = [j for j, k in zip(ALL, KEEP) if k]
PARTS = list(dict.fromkeys(LABELS))
GROUPS = [PARTS.index(j) for j in LABELS]
CAPTURED = torch.tensor([not j.endswith(("fingers", "thumb")) for j in LABELS])


def parse(text):
    rows = [line.split() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    stride = 1 + len(SCHEMA)
    frames = rows[2:]
    if rows[:2] != [[":FULLY-SPECIFIED"], [":DEGREES"]] or not frames or len(frames) % stride:
        raise ValueError("bad AMC header or incomplete frame")
    data = []
    for i in range(0, len(frames), stride):
        if frames[i] != [str(i // stride + 1)]:
            raise ValueError("out of order AMC frame")
        values = []
        for (joint, width), row in zip(SCHEMA.items(), frames[i + 1 : i + stride]):
            if row[0] != joint or len(row) != width + 1:
                raise ValueError("invalid joint order or channel count")
            values.extend(map(float, row[1:]))
        data.append(values)
    x = torch.tensor(data, dtype=torch.float64)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite AMC data")
    return x


def read_trial(folder, i):
    name = f"35_{i:02}.amc"
    expected = DIGESTS[name]
    path = folder / name
    if path.exists():
        data = path.read_bytes()
    else:
        try:
            with urlopen(URL + name, timeout=30) as f:
                data = f.read(1_000_000)
        except URLError as exc:
            # CMU can omit intermediates. Never trust unpinned bytes over HTTP.
            if not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            with urlopen(URL.replace("https:", "http:") + name, timeout=30) as f:
                data = f.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {name}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return parse(data.decode("ascii"))


def scaler(train):
    joined = torch.cat([v[::4, KEEP] for v in train])
    sd, mu = torch.std_mean(joined, dim=0, correction=0)
    sd[sd == 0] = 1

    def transform(raw):
        x = ((raw[::4, KEEP] - mu) / sd).float()
        if len(x) < 2 or x.size(1) != 58 or not torch.isfinite(x).all():
            raise ValueError("bad standardized sequence")
        return x

    return transform


ARMS = (
    "GaussianRTRBM",
    "SSRTRBM",
    "SSSRTRBM_single",
    "SSSRTRBM",
    "SRTRBM",
    "VarianceGaussianRTRBM",
    "RTVarianceGaussianRBM",
    "RTGBRBM",
    "RNN",
)
SEEDS = (11, 22, 33)
DRAWS = 200
BETA = {"SRTRBM": 0.01, "SSSRTRBM": 0.01, "SSSRTRBM_single": 0.005}


class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.RNN(58, 580, batch_first=True)
        self.output = nn.Linear(580, 58)

    def forward(self, x):
        return self.output(self.cell(x)[0])


def make(arm, seed):
    torch.manual_seed(seed)
    if arm == "RNN":
        return RNN()
    options = {}
    if arm in BETA:
        vg = torch.arange(58) if arm.endswith("single") else torch.tensor(GROUPS)
        options.update(visible_groups=vg, hidden_groups=vg.repeat_interleave(10))
    if arm == "SRTRBM":
        options["visible"] = "gaussian"
    model = getattr(tb, arm.removesuffix("_single"))(58, 580, **options)
    if isinstance(model, tb.SSRTRBM):
        model.units.log_alpha.requires_grad_(False)
        model.a.requires_grad_(False)
    return model


def batch_loss(model, seqs, k, beta):
    """Alpha's CD surrogate restricted to observed rows of right-padded trials."""
    x = pad_sequence(seqs, batch_first=True)
    valid = torch.arange(x.size(1)) < torch.tensor([len(s) for s in seqs])[:, None]
    if isinstance(model, RNN):
        return (model(x[:, :-1]) - x[:, 1:])[valid[:, 1:]].square().mean()
    tr = model._run(x)
    v, w = x[valid], tr.weights
    b, a = tr.hidden_bias[valid], tr.visible_bias[valid]
    neg = model.units.chain(v, w, b, a, k)
    loss = (model.units.score(neg, w, b, a) - model.units.score(v, w, b, a)).mean()
    if beta:
        loss = loss + beta * model.memory.graph.penalty()
    return loss


def fit(arm, train, seed, epochs):
    model = make(arm, seed)
    k = 1 if isinstance(model, tb.SSRTRBM) else 10
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    order_rng = torch.Generator().manual_seed(seed + 1000)
    torch.manual_seed(seed + 2000)
    for _ in range(epochs):
        for indices in torch.randperm(len(train), generator=order_rng).split(4):
            optimizer.zero_grad(set_to_none=True)
            batch = [train[i] for i in indices.tolist()]
            loss = batch_loss(model, batch, k, BETA.get(arm, 0))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss in {arm}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            if isinstance(model, tb.RTVarianceGaussianRBM):
                model._project_parameters()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"nonfinite parameters in {arm}")
    return model.eval()


EPOCHS = 30


@torch.no_grad()
def next_bias(model, obs):
    # r[t] depends on observed frames 0..t, never on t+1. All models here
    # have a single lag, no visible feedback, and no dynamic covariates.
    _, u = model._weights()
    return model.b + model(obs[None])[0] @ u.T


@torch.no_grad()
def predict(model, obs, draws, warm):
    w, _ = model._weights()
    b = next_bias(model, obs)
    start = obs if warm else torch.zeros_like(obs)
    return model.units.chain(start.expand(draws, -1, -1), w, b, model.a, 1)


@torch.no_grad()
def rule_predictions(model, obs, draws):
    signs, _ = model.rules()
    h = model(obs[None])[0] >= 0.5
    hits = 0
    out = []
    for t, bits in enumerate(h):
        n = int((bits == signs).all(-1).sum())
        hits += n
        # When no head matches, the forecast is deterministic: one call
        # suffices. Otherwise draw all rule samples for this prefix.
        prefix = obs[: t + 1].expand(draws if n else 1, -1, -1)
        out.append(model.rule_forecast(prefix, 1)[:, 0].expand(draws, -1))
    return torch.stack(out, dim=1), hits


def ridge(train):
    x = torch.cat([s[:-1] for s in train]).double()
    y = torch.cat([s[1:] for s in train]).double()
    return torch.linalg.solve(x.T @ x + torch.eye(x.size(1), dtype=x.dtype), x.T @ y).float()


def controls(obs, weights):
    return {
        "no_motion": obs,
        "velocity": torch.cat((obs[:1], 2 * obs[1:] - obs[:-1])),
        "train_mean": torch.zeros_like(obs),
        "ridge": obs @ weights,
    }


def score(pred, target):
    if (
        pred.ndim != 3
        or pred.shape[1:] != target.shape
        or target.size(-1) != 58
        or not pred.numel()
        or not torch.isfinite(pred).all()
        or not torch.isfinite(target).all()
    ):
        raise ValueError("bad prediction shape or nonfinite observations")
    err = pred.double() - target.double()
    sse = err.square().sum(-1)
    return {
        "sse": float(sse.mean()),
        "mean_sse": float(err.mean(0).square().sum(-1).mean()),
        "l2": float(sse.sqrt().mean()),
        "sse52": float(err[..., CAPTURED].square().sum(-1).mean()),
    }


@torch.no_grad()
def assess(model, arm, x, seed, row):
    obs, target = x[:-1], x[1:]
    scores = row["scores"]
    if isinstance(model, RNN):
        scores[arm] = score(model(obs[None]), target)
        return
    for warm in [True, False]:
        torch.manual_seed(seed + 3000 + row["trial"])
        samples = predict(model, obs, DRAWS, warm)
        scores[arm if warm else arm + "_zero"] = score(samples, target)
    if isinstance(model, tb.RTGBRBM):
        torch.manual_seed(seed + 4000 + row["trial"])
        preds, row["rule_hits"] = rule_predictions(model, obs, DRAWS)
        scores[arm + "_rules"] = score(preds, target)


def experiment(folder, seed, pilot):
    raw = [read_trial(folder, i) for i in TRAIN]
    transform = scaler(raw)
    train = list(map(transform, raw))
    heldout = {}
    test = {}
    if not pilot:
        w = ridge(train)
        for key, i in TEST.items():
            x = test[key] = transform(read_trial(folder, i))
            heldout[key] = {
                "trial": i,
                "frames": len(x),
                "targets": len(x) - 1,
                "scores": {
                    name: score(pred[None], x[1:]) for name, pred in controls(x[:-1], w).items()
                },
            }
    for arm in ARMS:
        start = time.perf_counter()
        model = fit(arm, train, seed, 1 if pilot else EPOCHS)
        for key, x in test.items():
            assess(model, arm, x, seed, heldout[key])
        print(f"{seed} {arm} {time.perf_counter() - start:.3f}s", flush=True)
    if pilot:
        return None
    return {
        "seed": seed,
        "epochs": EPOCHS,
        "draws": DRAWS,
        "train_trials": TRAIN,
        "train_frames": sum(map(len, train)),
        "heldout": heldout,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "temporal-boltzmann": version("temporal-boltzmann"),
        },
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((HERE / "SHA256SUMS").read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="AMC download/cache directory")
    parser.add_argument("--output", type=Path, help="write one JSON file per seed here")
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="run one paired seed instead of all"
    )
    parser.add_argument("--pilot", action="store_true", help="one epoch on train only, no JSON")
    args = parser.parse_args()
    if not args.pilot and not args.output:
        parser.error("--output is required for scoring")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = [args.seed] if args.seed else SEEDS[:1] if args.pilot else SEEDS
    for seed in seeds:
        t, c = time.perf_counter(), time.process_time()
        results = experiment(args.data, seed, args.pilot)
        if results is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / f"seed_{seed}.json"
            path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(
            f"{seed}: {time.perf_counter() - t:.3f}s wall, {time.process_time() - c:.3f}s CPU",
            flush=True,
        )


if __name__ == "__main__":
    main()
