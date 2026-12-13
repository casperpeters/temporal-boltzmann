"""Execution policy for binary spatial transfer. No mandatory Triton dependency."""

import torch


def resolve(w, precision, backend):
    if backend == "torch":
        return "torch"
    if (
        w.is_cuda
        and torch.version.cuda is not None
        and w.dtype == torch.float32
        and not torch.is_autocast_enabled()
        and torch.cuda.get_device_capability(w.device)[0] >= 8
    ):
        try:
            from . import _transfer_cuda  # noqa: F401 — optional kernel import probe
        except (ImportError, OSError):
            pass
        else:
            if precision == "fast" and tuple(map(int, torch.__version__.split(".")[:2])) < (2, 11):
                raise RuntimeError("fast CD requires PyTorch >=2.11 for FP32 mm output")
            return "triton"
    if backend == "triton" or precision == "fast":
        raise RuntimeError(
            "This CD mode requires NVIDIA CUDA SM80+, float32, Triton and no autocast"
        )
    return "torch"
