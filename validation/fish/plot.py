"""Regenerate the fish panel figure from the recorded results."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from ..check import check


def draw(root, dest):
    check(root)
    abl = json.loads((root / "ablation.json").read_text())
    panel = json.loads((root / "panel.json").read_text())
    ink = "#172e42"
    muted = "#486071"
    data = [
        ("linear_bernoulli", "Full · binary", "#b16831"),
        ("diagonal_bernoulli", "Diagonal · binary", "#c68e4c"),
        ("markov", "Per-neuron Markov", "#74899b"),
        ("linear_drelu", "Full · dReLU", "#3967a2"),
        ("diagonal_drelu", "Diagonal · dReLU", "#007863"),
        ("diagonal_gaussian", "Diagonal · Gaussian*", "#835da2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.85), gridspec_kw={"height_ratios": [1.1, 1.0]})
    fig.subplots_adjust(left=0.195, bottom=0.158, top=0.785, right=0.965, wspace=0.27, hspace=0.61)
    fig.text(
        0.028,
        0.944,
        "ZEBRAFISH    /    HELD-OUT PREDICTION",
        color="#007863",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.028,
        0.883,
        "Diagonal recurrence outperformed full recurrence on both panels",
        fontsize=19,
        color=ink,
        fontweight="bold",
    )
    fig.text(
        0.028,
        0.84,
        "Six training-selected neurons per fish  •  three optimization seeds  •  lower is better for both scores",
        color=muted,
        fontsize=11,
    )
    for col, i in enumerate((4, 7)):
        a, b = axes[:, col]
        for ax in (a, b):
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#c6d3db")
            ax.tick_params(length=0, pad=7, labelcolor=ink, labelsize=10)
            ax.set_axisbelow(True)
        a.set_title(
            f"Fish {i}     /     One-step NLL",
            fontsize=12,
            weight="bold",
            loc="left",
            color=ink,
            pad=11,
        )
        a.set_xlim(2.1, 3.55)
        a.set_ylim(5.55, -0.55)
        a.set_xticks(np.arange(2.2, 3.5, 0.2))
        a.set_yticks(range(len(data)), [k[1] for k in data] if not col else [""] * len(data))
        a.grid(axis="x", color="#e5edf0")
        a.set_xlabel("Nats per six-bit frame", color=muted, labelpad=8)
        b.set_title(
            "Forecast Brier score from a six-frame prefix",
            loc="left",
            fontsize=11,
            weight="bold",
            color=ink,
            pad=10,
        )
        b.set(ylim=(0.12, 0.215), xticks=[1, 2, 3, 4], yticks=[0.12, 0.14, 0.16, 0.18, 0.20])
        b.grid(axis="y", color="#e5edf0")
        b.set_xlabel("Frames ahead", color=muted, labelpad=8)
        if not col:
            b.set_ylabel("Brier score per neuron", color=muted, labelpad=10)
        for j, (key, label, color) in enumerate(data):
            sel = [r for r in abl if r["fish"] == i and r["model"] == key]
            vals = (
                [r["predictive_nll"] for r in sel]
                if key != "markov"
                else [
                    r["predictive_nll"]
                    for r in panel
                    if r["model"] == key and r["fish"] == i and r["split"] == "test"
                ]
            )
            mu = mean(vals)
            sd = stdev(vals) if len(vals) > 1 else 0
            a.errorbar(mu, j, xerr=sd, marker="o", ms=7, capsize=3, color=color, linewidth=2)
            a.text(mu + sd + 0.045, j, f"{mu:.3f}", va="center", color=ink, fontsize=10)
            b.plot(
                [1, 2, 3, 4],
                np.mean([r["horizons"] for r in sel], axis=0),
                marker="o" if j != 5 else "s",
                ms=4,
                color=color,
                ls="--" if j in (2, 5) else "-",
                lw=1.8,
                label=label,
            )
    axes[1, 0].legend(
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.96, -0.31),
        frameon=False,
        labelcolor=ink,
        fontsize=9.6,
    )
    fig.text(
        0.028,
        0.014,
        "Bars: ±1 seed SD, not uncertainty over fish.  * Gaussian hidden law fixed at initialization, tested post hoc.  No whole-brain inference.",
        color=muted,
        fontsize=9.2,
    )
    fig.savefig(dest, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    draw(args.results, args.output)
