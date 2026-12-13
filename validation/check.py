"""Audit the complete local parity and fish evidence grid without original data."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .fish.panel import MODELS, SEEDS, SUBJECTS
from .parity.devices import cases
from .parity.historical import NAMES, PIN


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_grid(rows, keys, expected):
    lookup = {tuple(r[k] for k in keys): r for r in rows}
    require(
        len(lookup) == len(rows) and set(lookup) == expected,
        "incomplete, duplicated or unexpected runs",
    )
    return lookup


def check_metrics(row):
    for key in ("nll", "predictive_nll", "brier"):
        value = row.get(key)
        require(type(value) in (int, float) and 0 <= value < math.inf, f"invalid {key}")
    require(row["brier"] <= 1, "invalid brier")


def summarize(panel):
    groups = {(i, k): SEEDS for i in [4, 7] for k in MODELS}
    groups.update({(i, k): (None,) for i in [4, 7] for k in ("iid", "markov")})
    groups.update({("pooled", k): SEEDS for k in ("binary",) + SUBJECTS})
    expected = {
        (i, k, s, t) for (i, k), seeds in groups.items() for s in seeds for t in ("test", "valid")
    }
    index = verify_grid(panel, ("fish", "model", "seed", "split"), expected)
    for r in panel:
        check_metrics(r)
        if r["model"] == "multimodal":
            require(
                all(0 <= r[k] <= 1 for k in ("completion_brier", "mean_brier")), "bad completion"
            )
        if r["fish"] != "pooled" and r["split"] == "test" and r["seed"] is not None:
            require(
                len(r["segment_nll"]) == 3
                and abs(mean(r["segment_nll"]) - r["predictive_nll"]) < 2e-5,
                "segment scores",
            )
    summaries = []
    for (i, k), seeds in groups.items():
        selected = [index[(i, k, s, "test")] for s in seeds]
        scores = [r["predictive_nll"] for r in selected]
        summaries.append(
            {
                "fish": i,
                "model": k,
                "mean": mean(scores),
                "sd": stdev(scores) if len(scores) > 1 else None,
                "brier": mean(r["brier"] for r in selected),
            }
        )
    return summaries


def check(root):
    def read(name):
        obj = json.loads((root / (name + ".json")).read_text())
        json.dumps(obj, allow_nan=False)
        return obj

    dev = read("devices")["cases"]
    verify_grid(
        dev,
        ("name", "dtype"),
        {(k, t) for k in cases() for t in ("torch.float32", "torch.float64")},
    )
    for r in dev:
        require(
            r["pass"] is True
            and r["gradients"] > 0
            and all(r[k] >= 0 for k in ("forward", "loss", "gradient", "update")),
            "failed device comparisons",
        )
    results = read("historical")
    require(results["reference"] == PIN, "wrong source revision")
    verify_grid(results["cd"], ("seed", "transitions"), {(s, k) for s in range(5) for k in (1, 14)})
    for r in results["cd"]:
        for k in ("matched_sgd", "matched_gradient", "unmodified_final_state_gradient"):
            require(set(r[k]) == set(NAMES) and min(r[k].values()) >= 0, "bad historical grid")
        require(
            max(r["filter"], r["conditional"], max(r["matched_sgd"].values())) < 1e-6
            and max(r["matched_gradient"].values()) < 2e-5,
            "historical tolerance",
        )
    drift = verify_grid(read("drift"), ("fish",), {(4,), (7,)})
    verify_grid(results["checkpoints"], ("fish",), {(4,), (7,)})
    for r in results["checkpoints"]:
        d = drift[(r["fish"],)]
        length = {4: "35", 7: "15"}[r["fish"]]
        require(set(d["resets"]) == {length, "100", "250"}, "bad reset intervals")
        for k in (
            "free_history",
            "same_history",
            "same_history_regrouped",
            "grouping_vs_archive",
            "grouping_vs_alpha",
            "double",
            "archive32_vs_64",
            "alpha32_vs_64",
            "cuda32_vs_cpu32",
            "cuda64_vs_cpu64",
        ):
            require(0 <= d[k]["mean_abs"] <= d[k]["max_abs"] <= 1, "invalid hidden error")
        for block in d["resets"].values():
            require(0 <= block["mean_abs"] <= block["max_abs"] <= 1, "invalid reset error")
        require(abs(r["max_abs"] - d["free_history"]["max_abs"]) < 1e-6, "inconsistent checkpoint")
        require(
            max(d[k]["max_abs"] for k in ("double", "cuda64_vs_cpu64")) < 1e-6,
            "long FP64 discrepancy",
        )
    panel = read("panel")
    summary = summarize(panel)
    index = {(r["fish"], r["model"], r["seed"]): r for r in panel if r["split"] == "test"}
    arms = {
        "linear_bernoulli": "binary",
        "diagonal_bernoulli": "diagonal",
        "linear_drelu": "recurrent_drelu",
        "diagonal_drelu": "diagonal_drelu",
    }
    expected = {
        (i, k, s)
        for i in (4, 7)
        for k in (*arms, "linear_gaussian", "diagonal_gaussian")
        for s in SEEDS
    }
    expected.update({(i, "markov", None) for i in (4, 7)})
    followup = verify_grid(read("ablation"), ("fish", "model", "seed"), expected)
    for (i, k, s), r in followup.items():
        require(
            len(r["horizons"]) == 4 and all(0 <= v <= 1 for v in r["horizons"]),
            "invalid Brier score",
        )
        if k != "markov":
            check_metrics(r)
        if k in arms:
            base = index[i, arms[k], s]
            require(
                all(abs(base[t] - r[t]) < 2e-5 for t in ("brier", "predictive_nll", "nll")),
                "rerun mismatch",
            )
    print(
        len(dev),
        "device cases;",
        len(results["cd"]),
        "paired updates;",
        len(panel),
        "panel scores;",
        len(followup),
        "horizon rows",
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path, nargs="?", default=Path(__file__).parent / "results")
    args = ap.parse_args()
    for r in check(args.results):
        print(r["fish"], r["model"], round(r["mean"], 5), round(r["brier"], 5))
