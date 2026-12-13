"""CPU benchmark: full JSB Chorales, frozen protocol. See README.md."""

import argparse
import hashlib
import json
import pickletools
import platform
import statistics
import time
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from temporal_boltzmann import LSTMRTRBM, RBM, RNNRBM, RTRBM

DATA_SHA = "2db9329f1881a1d3f49703ec556bf1d6f84b4f6c1d702c156536e93cf31e1c91"
MIRROR_SHA = "69dc4c3e52800959ac0ab3b82aa3e5f55285ce64f1705acb3e3a8ef77a5c051c"
SPLITS = {"train": (229, 13807), "valid": (76, 4602), "test": (77, 4725)}


def verify_mirror(raw, data):
    """Optional passive comparison only. No unpickler, stack machine or object lookup.

    In this particular pinned stream each note is an 8-byte little-endian
    integer literal. TUPLE2 right after that literal belongs to its wrapper,
    not to the frame. Ignore all non-data tokens (including GLOBAL/REDUCE).
    """
    if hashlib.sha256(raw).hexdigest() != MIRROR_SHA:
        raise ValueError("Pyro SHA256 mismatch")
    mirror = {}
    previous = None
    notes = []
    arity = {"EMPTY_TUPLE": 0, "TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3, "TUPLE": 4}
    for op, arg, _ in pickletools.genops(raw):
        name = op.name
        if name == "SHORT_BINSTRING" and arg in SPLITS:
            pieces = mirror[arg] = []
            at_split = True
        elif name == "EMPTY_LIST":
            if not at_split:
                frames = []
                pieces.append(frames)
            at_split = False
        elif name == "SHORT_BINSTRING" and len(arg) == 8:
            notes.append(int.from_bytes(arg.encode("latin1"), "little", signed=True))
        elif (
            name in arity
            and not (name == "TUPLE2" and previous == "SHORT_BINSTRING")
            and (notes or not arity[name])
        ):  # Skip dtype tuples before the first note.
            if arity[name] != len(notes):
                raise ValueError("unexpected Pyro tuple")
            frames.append(notes)
            notes = []
        previous = name
    if notes or mirror != data:
        raise ValueError("Pyro differs from JSON")


def roll(piece):
    if not isinstance(piece, list) or not piece:
        raise ValueError("empty or invalid piece")
    x = torch.zeros(len(piece), 88, dtype=torch.float32)
    t, pitch = [], []
    for i, notes in enumerate(piece):
        if (
            not isinstance(notes, list)
            or len(notes) > 4
            or any(type(n) is not int or not 21 <= n <= 108 for n in notes)
            or len(notes) != len(set(notes))
        ):
            raise ValueError("invalid piano frame")
        for note in notes:
            t.append(i)
            pitch.append(note - 21)
    if not t:
        raise ValueError("silent piece")
    x[t, pitch] = 1
    return x


def disjoint(data):
    # Fingerprint active coordinates after removing a global pitch offset.
    seen = set()
    for songs in data.values():
        for song in songs:
            time, note = song.nonzero(as_tuple=True)
            key = len(song), tuple(time.tolist()), tuple((note - note.min()).tolist())
            if key in seen:
                raise ValueError("duplicate or transposition overlap")
            seen.add(key)


def load(path, mirror=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("JSB JSON SHA256 mismatch")
    data = json.loads(raw)
    if mirror is not None:
        verify_mirror(mirror.read_bytes(), data)
    if {k: (len(s), sum(map(len, s))) for k, s in data.items()} != SPLITS:
        raise ValueError("unexpected JSB split")
    rolls = {k: [roll(p) for p in s] for k, s in data.items()}
    disjoint(rolls)
    return rolls


def batch(songs):
    x = pad_sequence(songs, batch_first=True)
    mask = torch.arange(x.shape[1])[None, :] < torch.tensor(list(map(len, songs)))[:, None]
    return x, mask


@torch.no_grad()
def predict(model, songs, draws=0):
    """Hidden-state enumeration; the trace biases condition on strictly earlier frames."""
    x, mask = batch(songs)
    x = x.to(model.W)
    model.units.check_support(x)
    tr = model._run(x)
    v, b, a = (y[mask].double() for y in (x, tr.hidden_bias, tr.visible_bias))
    w = tr.weights.double()
    h = ((torch.arange(1 << len(w))[:, None] >> torch.arange(len(w))) & 1).double()
    shift = h @ w
    same_a = torch.equal(a, a[:1].expand_as(a))
    if same_a:
        field = a[:1] + shift
        summed = F.softplus(field, threshold=40).sum(-1)
        conditional = field.sigmoid()
    counts = []
    gen = torch.Generator().manual_seed(41023)
    logp = []
    marginals = []
    for i in range(0, len(v), 32):
        sl = slice(i, i + 32)
        if not same_a:
            field = a[sl, None, :] + shift
            summed = F.softplus(field, threshold=40).sum(-1)
            conditional = field.sigmoid()
        logits = b[sl] @ h.T + summed
        score = (v[sl] * a[sl]).sum(-1) + F.softplus(v[sl] @ w.T + b[sl], threshold=40).sum(-1)
        logp.append(score - logits.logsumexp(-1))
        weights = logits.softmax(-1)
        marginals.append(
            weights @ conditional if same_a else torch.bmm(weights[:, None, :], conditional)[:, 0]
        )
        if draws:
            index = torch.multinomial(weights, draws, replacement=True, generator=gen)
            probs = (
                conditional[index]
                if same_a
                else conditional[torch.arange(len(index))[:, None], index]
            )
            counts.append(draw_counts(v[sl], probs, gen))
    ll, prob = torch.cat(logp), torch.cat(marginals)
    if (
        ll.shape != (len(v),)
        or prob.shape != v.shape
        or not torch.isfinite(ll).all()
        or (ll > 1e-8).any()
        or not ((prob >= 0) & (prob <= 1 + 1e-12)).all()
    ):
        raise FloatingPointError("invalid conditional scores")
    if counts:
        tp, union = zip(*counts)
        return ll, prob, torch.cat(tp), torch.cat(union)
    return ll, prob, None, None


DRAWS = 128


def draw_counts(y, probs, gen):
    pred = torch.bernoulli(probs, generator=gen)
    tp = (y[:, None, :] * pred).sum(-1)
    return tp, y.sum(-1, keepdim=True) + pred.sum(-1) - tp


def metrics(songs, ll, prob, tp=None, union=None):
    """Macro average of per-piece rates, with pooled and sample-based sensitivities."""
    lengths = list(map(len, songs))
    v = torch.cat(songs).double()

    def sums(x):
        return torch.stack([p.sum(0) for p in x.double().split(lengths)])

    hit = sums((prob * v).sum(-1))
    size = sums((v + (1 - v) * prob).sum(-1))
    out = {
        "ll": None,
        "ll_pooled": None,
        "acc_pct": 100 * (hit / size).mean().item(),
        "acc_pooled_pct": 100 * (hit.sum() / size.sum()).item(),
    }
    if ll is not None:
        out.update(
            ll=(sums(ll) / torch.tensor(lengths)).mean().item(), ll_pooled=ll.double().mean().item()
        )
    if tp is not None:
        mc = 100 * (sums(tp) / sums(union)).mean(0)
        out.update(
            mc_song_pct=mc.mean().item(),
            mc_se_pp=mc.std().item() / len(mc) ** 0.5,
            mc_frame_pct=100 * (tp / union.clamp_min(1)).mean().item(),
        )
    return out


def frequencies(x):
    return (x.double().sum(0) + 0.5) / (len(x) + 1)


def controls(train, songs):
    # No transitions across song boundaries, including for the baseline models.
    v = torch.cat(songs).double()
    prev = torch.cat([torch.cat([torch.zeros_like(x[:1]), x[:-1]]) for x in songs]).double()
    result = {"previous": metrics(songs, None, prev)}
    prior = frequencies(torch.cat(train))
    first = frequencies(torch.stack([x[0] for x in train]))
    last = torch.cat([x[:-1] for x in train]).double()
    now = torch.cat([x[1:] for x in train]).double()

    def rate(ind):
        return ((ind * now).sum(0) + 0.5) / (ind.sum(0) + 1)

    markov = torch.where(prev.bool(), rate(last), rate(1 - last))
    starts = torch.tensor([0] + list(map(len, songs[:-1]))).cumsum(0)
    markov[starts] = first
    for name, p in [("unigram", prior.expand_as(v)), ("note_markov", markov)]:
        ll = torch.where(v.bool(), p.log(), (-p).log1p()).sum(-1)
        gen = torch.Generator().manual_seed(41023)
        blocks = [
            draw_counts(y, q[:, None, :].expand(-1, DRAWS, -1), gen)
            for y, q in zip(v.split(32), p.split(32))
        ]
        tp, union = zip(*blocks)
        result[name] = metrics(songs, ll, p, torch.cat(tp), torch.cat(union))
    return result


def temporal_loss(model, songs, k=5, pretrain=False):
    """The alpha CD-k loss restricted to real frames, or Eq. 12 for RNN pretraining."""
    x, mask = batch(songs)
    tr = model._run(x)
    v, b, a = (y[mask] for y in (x, tr.hidden_bias, tr.visible_bias))
    if pretrain:
        return F.binary_cross_entropy_with_logits(a, v, reduction="sum") / len(v)
    w = tr.weights
    negative = model.units.chain(v, w, b, a, k)
    return (model.units.score(negative, w, b, a) - model.units.score(v, w, b, a)).mean()


HIDDEN = 10
MEMORY = 64
SEEDS = (11, 23, 37)
ARMS = ("RTRBM_one", "RTRBM_two", "RNNRBM", "LSTMRTRBM")
STATIC_EPOCHS = 60
WARMUP = 12
CHECKS = (15, 30, 45)


def evaluate(model, songs, draws=0):
    frozen = deepcopy(model).double().eval()
    return metrics(songs, *predict(frozen, songs, draws))


def pretrain_static(train, seed, epochs=STATIC_EPOCHS):
    frames = torch.cat(train)
    torch.manual_seed(seed)
    base = RBM(frames.size(-1), HIDDEN)
    with torch.no_grad():
        base.a.copy_(frequencies(frames).logit())
    torch.manual_seed(seed + 100)
    base.fit(frames[:, None, :], epochs=epochs, batch_size=192, lr=0.02, k=5)
    return base


@torch.no_grad()
def initialize(name, base, seed):
    torch.manual_seed(seed)
    dims = base.n_visible, base.n_hidden
    if name in ("RTRBM_one", "RTRBM_two"):
        m = RTRBM(*dims, visible_feedback=(name == "RTRBM_two"))
    elif name == "RNNRBM":
        m = RNNRBM(*dims, memory_size=MEMORY)
    elif name == "LSTMRTRBM":
        m = LSTMRTRBM(*dims, memory_size=MEMORY)
    else:
        raise ValueError(name)
    m.W.copy_(base.W)
    m.a.copy_(base.a)
    m.b.copy_(base.b)
    m.b_init.copy_(base.b)
    return m


def train_epoch(m, train, optimizer, pretrain=False):
    for indices in torch.randperm(len(train)).split(16):
        optimizer.zero_grad(set_to_none=True)
        loss = temporal_loss(m, [train[i] for i in indices.tolist()], pretrain=pretrain)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()


def fit_temporal(name, base, train, valid, seed, checks=CHECKS, warmup=WARMUP):
    m = initialize(name, base, seed)
    if name == "RNNRBM":
        # Learn the Eq. 12 visible-bias predictor relative to train log odds.
        prior = frequencies(torch.cat(train)).logit().to(m.a)
        with torch.no_grad():
            m.a.copy_(prior)
        torch.manual_seed(seed + 200)
        opt = torch.optim.Adam(m.parameters(), lr=0.005)
        for _ in range(warmup):
            train_epoch(m, train, opt, pretrain=True)
        with torch.no_grad():
            m.a.add_(base.a - prior)
    opt = torch.optim.Adam(
        [
            {"params": [m.W, m.a, m.b, m.b_init], "lr": 0.004},
            {
                "params": [
                    p for n, p in m.named_parameters() if n not in ("W", "a", "b", "b_init")
                ],
                "lr": 0.008,
            },
        ]
    )
    torch.manual_seed(seed + 300)
    validation_ll = {}
    best = None
    for epoch in range(1, max(checks) + 1):
        train_epoch(m, train, opt)
        if epoch in checks:
            ll = evaluate(m, valid)["ll"]
            if not validation_ll or ll > max(validation_ll.values()):
                best = deepcopy(m)
            validation_ll[epoch] = ll
    return best, {
        "validation_ll": validation_ll,
        "epoch": max(validation_ll, key=validation_ll.get),
    }


def summarize(runs):
    pairs = [(name, None) for name in ("RBM", *ARMS)]
    pairs += [(name, "RBM") for name in ARMS]
    pairs += [("RTRBM_two", "RTRBM_one"), ("RNNRBM", "RTRBM_two"), ("LSTMRTRBM", "RTRBM_one")]
    stats = {}
    for name, other in pairs:
        key = f"{name} - {other}" if other else name
        stats[key] = {}
        for measure in [
            "ll",
            "acc_pct",
            "ll_pooled",
            "acc_pooled_pct",
            "mc_song_pct",
            "mc_frame_pct",
        ]:
            vals = []
            for run in runs:
                models = run["models"]
                x = models[name]["score"][measure]
                vals.append(x - models[other]["score"][measure] if other else x)
            stats[key][measure] = {
                "mean": statistics.mean(vals),
                "sd": statistics.stdev(vals) if len(vals) > 1 else None,
            }
    return stats


def experiment(data, pilot=False, seeds=SEEDS):
    train = data["train"]
    if pilot:
        valid = test = train[:20]
        seeds = (0,)
        checks, warmup, epochs = (1,), 1, 2
    else:
        valid, test = data["valid"], data["test"]
        checks, warmup, epochs = CHECKS, WARMUP, STATIC_EPOCHS
    runs = []
    for seed in seeds:
        models = {}
        for name in ("RBM", *ARMS):
            start = time.perf_counter()
            if name == "RBM":
                base = pretrain_static(train, seed, epochs)
                model = base
                history = {"validation_ll": {epochs: evaluate(model, valid)["ll"]}, "epoch": epochs}
            else:
                model, history = fit_temporal(name, base, train, valid, seed, checks, warmup)
            scores = evaluate(model, test, draws=DRAWS)
            models[name] = {
                **history,
                "score": scores,
                "parameters": sum(p.numel() for p in model.parameters()),
                "wall_s": round(time.perf_counter() - start, 3),
            }
            print(
                seed,
                name,
                history["epoch"],
                scores["ll"],
                scores["acc_pct"],
                models[name]["wall_s"],
                flush=True,
            )
        runs.append({"seed": seed, "models": models})
    return {
        "mode": "pilot_train_only" if pilot else "test",
        "config": {
            "hidden": HIDDEN,
            "memory": MEMORY,
            "warmup": warmup,
            "static_epochs": epochs,
            "validation_checks": checks,
            "draws": DRAWS,
            "seeds": seeds,
        },
        "score_pieces": len(test),
        "score_frames": sum(map(len, test)),
        "runs": runs,
        "summary": summarize(runs),
        "controls": controls(train, test),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_data", type=Path)
    parser.add_argument("--mirror", type=Path, help="optional pinned Pyro cross-check")
    parser.add_argument(
        "--output", type=Path, required=True, help="new JSON output, refuses overwrite"
    )
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--seed", type=int, choices=SEEDS, help="re-run one paired seed")
    choice.add_argument("--pilot", action="store_true", help="short train-only timing run")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    wall, cpu = time.perf_counter(), time.process_time()
    data = load(args.json_data, args.mirror)
    out = experiment(data, args.pilot, (args.seed,) if args.seed is not None else SEEDS)
    out.update(
        splits={
            k: {"pieces": len(s), "frames": sum(map(len, s)), "notes": int(torch.cat(s).sum())}
            for k, s in data.items()
        },
        data_sha256=DATA_SHA,
        mirror_checked_sha256=MIRROR_SHA if args.mirror else None,
        versions={
            "python": platform.python_version(),
            "torch": torch.__version__,
            "temporal-boltzmann": version("temporal-boltzmann"),
        },
        device="cpu",
        threads=torch.get_num_threads(),
        wall_s=round(time.perf_counter() - wall, 3),
        cpu_s=round(time.process_time() - cpu, 3),
    )
    encoded = json.dumps(out, indent=2, allow_nan=False)
    with args.output.open("x") as f:
        f.write(encoded + "\n")
    print(
        out["mode"],
        out["score_pieces"],
        "pieces;",
        out["score_frames"],
        "frames;",
        out["wall_s"],
        "wall seconds;",
        out["cpu_s"],
        "CPU seconds",
    )


if __name__ == "__main__":
    main()
