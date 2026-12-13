"""Check real-data result grids, not scores on newly downloaded inputs."""

import json
from math import isclose
from pathlib import Path

from .check import require, summarize, verify_grid
from .motion import report as motion
from .motion.run import TRAIN
from .music import run as jsb
from .parity.devices import cases
from .recognition import run as digits


def recognition(result):
    groups = {
        "pendigits": ("1-NN", "input-ridge", *digits.CLASSIFIERS, *digits.STACKS),
        "optdigits": digits.REFINERS,
    }
    for key, (_, digest, counts, _, _) in digits.ARCHIVES.items():
        data = result["data"][key]
        require(
            data["sha256"] == digest and tuple(data["train_test_counts"]) == counts,
            "recognition input",
        )
    rows = result["rows"]
    verify_grid(
        rows,
        ("task", "seed", "model"),
        {
            (task, seed, m)
            for task, models in groups.items()
            for seed in digits.SEEDS
            for m in models
        },
    )
    for r in rows:
        fields = (
            {"accuracy", "macro_recall"}
            if r["task"] == "pendigits"
            else {f"view{t}_{s}" for t in (1, 3) for s in ("iou", "pixel_accuracy", "ce_nats")}
        )
        require(set(r["metrics"]) == fields, "recognition metrics")
        for k, v in r["metrics"].items():
            require(v >= 0 and (k.endswith("_ce_nats") or v <= 1), "recognition range")
    actual = digits.summarize(rows)
    require(set(actual) == set(result["summary"]), "recognition summary")
    for name, metrics in actual.items():
        for k, stats in metrics.items():
            require(
                all(
                    isclose(v, result["summary"][name][k][key], rel_tol=0, abs_tol=1e-12)
                    for key, v in stats.items()
                ),
                "recognition summary",
            )
    return set(actual)


def verify(root):
    def read(rel):
        obj = json.loads((root / rel).read_text())
        json.dumps(obj, allow_nan=False)
        return obj

    fish = summarize(read("results/panel.json"))
    music = read("music/results.json")
    require(
        music["mode"] == "test" and [r["seed"] for r in music["runs"]] == list(jsb.SEEDS),
        "music seeds",
    )
    runs = motion.load(root / "motion/results")
    require(all(r["train_trials"] == list(TRAIN) for r in runs), "motion split")
    observed = {
        "fish": {r["model"] for r in fish},
        "motion": set.intersection(
            *(set(g["scores"]) for r in runs for g in r["heldout"].values())
        ),
        "music": set.intersection(*(set(r["models"]) for r in music["runs"])),
        "recognition": recognition(read("recognition/results.json")),
    }
    # Tags from test_public_api.py plus the second gate and the two components.
    # Map a tag to a measured use, not a claim of independent implementations.
    by_task = {
        "fish": {
            **{
                k: k
                for k in (
                    "static",
                    "static_drelu",
                    "binary",
                    "recurrent_drelu",
                    "diagonal",
                    "multilag",
                    "causal_attention",
                    "learned_graph",
                    "fixed_graph",
                    "observed",
                    "reservoir",
                    "multimodal",
                    "subject_binary",
                    "subject_categorical",
                    "TRBM",
                )
            },
            "transfer": "transfer_slow",
            "DReLU": "recurrent_drelu",
        },
        "music": {"two_bias": "RTRBM_two", "rnn": "RNNRBM", "lstm": "LSTMRTRBM"},
        "motion": {
            "fixed_gaussian": "GaussianRTRBM",
            "structured_gaussian": "SRTRBM",
            "learned_log_scale": "VarianceGaussianRTRBM",
            "direct_scale": "RTVarianceGaussianRBM",
            "rules": "RTGBRBM_rules",
            "spike_slab": "SSRTRBM",
            "structured_spike_slab": "SSSRTRBM",
        },
        "recognition": {
            **{
                k: k
                for k in (
                    "RTDBN",
                    "AdaptiveRTDBN",
                    "DenoisingRTDBN",
                    "RTDRBM",
                    "SCRBM",
                    "ARTRBM",
                    "RTDFHead",
                )
            },
            "GatedSCRBM": "GatedSCRBM-output",
            "GatedSCRBM.input": "GatedSCRBM-input",
        },
    }
    out = {tag: (task, arm) for task, items in by_task.items() for tag, arm in items.items()}
    require(
        set(out) == set(cases()) and len(out) == sum(map(len, by_task.values())),
        "unmapped model configuration",
    )
    for task, arm in out.values():
        require(arm in observed[task], f"missing measurement: {task}/{arm}")
    return out


if __name__ == "__main__":
    for tag, (task, arm) in sorted(verify(Path(__file__).parent).items()):
        print(f"{tag:24} {task:12} {arm}")
