import json
from pathlib import Path

import pytest

from .check import check, summarize

ROOT = Path(__file__).parent / "results"


def test_score_matrix_rejects_missing_or_duplicated_seed():
    panel = json.loads((ROOT / "panel.json").read_text())
    assert len(summarize(panel)) == 41
    for invalid in [panel[:-1], panel + [panel[-1]], panel[:-1] + [panel[-2]]]:
        with pytest.raises(ValueError):
            summarize(invalid)


def test_complete_evidence():
    check(ROOT)


@pytest.mark.parametrize(
    "model,metric,value",
    [
        ("linear_gaussian", "predictive_nll", None),
        ("diagonal_gaussian", "nll", None),
        ("linear_bernoulli", "brier", None),
        ("diagonal_gaussian", "predictive_nll", -1),
        ("linear_gaussian", "nll", -1),
        ("diagonal_gaussian", "brier", 1.01),
        ("linear_gaussian", "brier", -0.01),
        ("linear_gaussian", "predictive_nll", float("inf")),
        ("diagonal_gaussian", "nll", float("nan")),
        ("linear_gaussian", "brier", False),
    ],
)
def test_refuse_missing_or_invalid_ablation_metrics(tmp_path, model, metric, value):
    for p in ROOT.glob("*.json"):
        data = json.loads(p.read_text())
        if p.name == "ablation.json":
            row = next(r for r in data if r["model"] == model)
            if value is None:
                del row[metric]
            else:
                row[metric] = value
        (tmp_path / p.name).write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check(tmp_path)


def test_refuse_missing_historical_checkpoint(tmp_path):
    for p in ROOT.glob("*.json"):
        obj = json.loads(p.read_text())
        if p.name == "historical.json":
            obj["checkpoints"].pop()
        (tmp_path / p.name).write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="incomplete"):
        check(tmp_path)


@pytest.mark.parametrize(
    "which", ["resets", "double", "gradient", "grad_param", "device", "impute"]
)
def test_refuse_incomplete_comparisons(tmp_path, which):
    obj = {p.stem: json.loads(p.read_text()) for p in ROOT.glob("*.json")}
    if which == "resets":
        obj["drift"][1]["resets"].pop("15")
    if which == "double":
        obj["drift"][0]["double"]["max_abs"] = -1
    if which == "gradient":
        obj["historical"]["cd"][0]["matched_gradient"]["a"] = -1
    if which == "grad_param":
        obj["historical"]["cd"][0]["unmodified_final_state_gradient"].pop("U")
    if which == "device":
        obj["devices"]["cases"][0]["loss"] = -1
    if which == "impute":
        next(r for r in obj["panel"] if r["model"] == "multimodal")["completion_brier"] = 2
    for k, data in obj.items():
        (tmp_path / (k + ".json")).write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check(tmp_path)
