import pytest
import torch

from .devices import cases, compare


def test_catalogue_and_both_precisions():
    names = set(cases())
    assert len(names) == 36
    assert {
        "subject_categorical",
        "TRBM",
        "RTDFHead",
        "DReLU",
        "GatedSCRBM.input",
        "transfer",
    } <= names
    for name in sorted(names):
        for dtype in (torch.float32, torch.float64):
            row = compare(name, dtype, "cpu")
            assert row["pass"] and row["gradients"] > 0 and row["forward"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_real_device():
    assert all(compare(name, torch.float64, "cuda")["pass"] for name in cases())
