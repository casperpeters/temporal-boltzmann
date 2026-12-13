"""Validate complete paired results and print the Table 2 comparison."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
PAPER = {
    "RNN": (21.67, 19.05),
    "GaussianRTRBM": (14.41, 10.91),
    "SSRTRBM": (8.45, 6.22),
    "SSSRTRBM_single": (8.32, 5.84),
    "SSSRTRBM": (8.13, 5.88),
}
RBMS = [
    "GaussianRTRBM",
    "SSRTRBM",
    "SSSRTRBM_single",
    "SSSRTRBM",
    "SRTRBM",
    "VarianceGaussianRTRBM",
    "RTVarianceGaussianRBM",
    "RTGBRBM",
]
ARMS = ["no_motion", "velocity", "ridge", "train_mean", "RNN", *RBMS, "RTGBRBM_rules"]


def load(folder):
    runs = []
    for seed in (11, 22, 33):
        run = json.loads((folder / f"seed_{seed}.json").read_text())
        if (
            run["seed"] != seed
            or run["train_frames"] != 2674
            or run["epochs"] != 30
            or run["draws"] != 200
        ):
            raise ValueError("unexpected run configuration")
        for field, path in [("source_sha256", "run.py"), ("manifest_sha256", "SHA256SUMS")]:
            if run[field] != hashlib.sha256((HERE / path).read_bytes()).hexdigest():
                raise ValueError(f"bad {field}")
        for gait, trial, frames in [("walk", 34, 104), ("run", 26, 35)]:
            row = run["heldout"][gait]
            if (row["trial"], row["frames"], row["targets"]) != (trial, frames, frames - 1):
                raise ValueError("unexpected test split or coverage")
            hits = row.get("rule_hits")
            if type(hits) is not int or hits < 0:
                raise ValueError(f"invalid rule_hits for {gait}")
            scores = row["scores"]
            if set(scores) != set(ARMS) | {arm + "_zero" for arm in RBMS}:
                raise ValueError("incomplete score collection")
            for point in scores.values():
                if set(point) != {"sse", "sse52", "l2", "mean_sse"} or not all(
                    math.isfinite(x) and x >= 0 for x in point.values()
                ):
                    raise ValueError("invalid score")
            for suffix in ("", "_zero"):
                if scores["RTGBRBM" + suffix] != scores["VarianceGaussianRTRBM" + suffix]:
                    raise ValueError("equivalent probabilistic models are not paired")
        runs.append(run)
    return runs


def stats(runs, gait, arm, metric):
    values = [r["heldout"][gait]["scores"][arm][metric] for r in runs]
    return mean(values), stdev(values)


def table(runs):
    lines = [
        "| Method | Walk SSE | Run SSE | Walk / run point SSE | Table 2 | Gap vs Table 2 |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for arm in ARMS:
        draws = []
        points = []
        gaps = []
        for i, gait in enumerate(("walk", "run")):
            avg, sd = stats(runs, gait, arm, "sse")
            draws.append(f"{avg:.2f} ± {sd:.2f}" if sd else f"{avg:.2f}")
            points.append(f"{stats(runs, gait, arm, 'mean_sse')[0]:.2f}")
            if arm in PAPER:
                gaps.append(f"{avg - PAPER[arm][i]:+.2f}")
        reference = " / ".join(f"{v:.2f}" for v in PAPER.get(arm, ())) or "—"
        delta = " / ".join(gaps) or "—"
        lines.append(
            f"| `{arm}` | {draws[0]} | {draws[1]} | {' / '.join(points)} | {reference} | {delta} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "results")
    print(table(load(parser.parse_args().folder)))
