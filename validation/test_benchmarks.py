"""Match every device configuration to a measured real-data arm."""

import json
from pathlib import Path

import pytest

from . import benchmarks as b

ROOT = Path(__file__).parent


def test_real_data_coverage_is_complete():
    covered = b.verify(ROOT)
    assert len(covered) == 36
    assert covered["DReLU"] == ("fish", "recurrent_drelu")
    assert covered["RTDFHead"] == ("recognition", "RTDFHead")


def test_missing_or_duplicate_recognition_run_fails():
    result = json.loads((ROOT / "recognition/results.json").read_text())
    rows = result["rows"]
    for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[-2]]):
        with pytest.raises(ValueError):
            b.recognition({**result, "rows": bad})
    rows[-1]["metrics"]["view1_iou"] = 0.0
    with pytest.raises(ValueError):
        b.recognition(result)
