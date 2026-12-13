# Changelog

## v0.2.0-alpha · 2026-12-13

Python package version `0.2.0a0`. The default remains usable on CPU. Fast CD/PCD requires PyTorch 2.11+, compatible Triton and NVIDIA CUDA SM80+ with float32 model weights and autocast disabled. Confirm exploratory findings in strict mode.

- Add `precision="strict"` (default), `"balanced"` and `"fast"` to binary `TransferRTRBM`, with lazy optional Triton acceleration and an explicit PyTorch reference path. `sparsity` can now be chosen at construction; a positive `penalty_weight` with no penalty selected raises instead of silently doing nothing.

- Include [scientific validation](validation/README.md) for **v0.1.0-alpha**: matched historical estimates, FP32 history sensitivity, CPU/CUDA checks, and real-data benchmarks with per-seed results and offline integrity tests. The music and motion experiments did not reproduce published performance. No datasets or fitted weights are distributed.

## v0.1.0-alpha · 2026-12-13

First public research preview. The Python package version is `0.1.0a0`.

- Fit binary and Gaussian RTRBMs, inspect posterior means, sample sequences and forecast from a prefix.
- Compare static, diagonal and full recurrence. Check small likelihoods by enumeration, or use CD and persistent CD on larger inputs.
- Explore structured, spike-and-slab, multimodal, covariate and recurrent-memory variants, classifiers and deep encoders.
- Work through three CPU notebooks: forecasting, recurrence controls, and spatial weight transfer versus jointly trained continuous hidden units.

**Scope:** The [paper-to-code map](https://github.com/casperpeters/temporal-boltzmann/blob/v0.1.0-alpha/docs/coverage.md) distinguishes published mechanisms, adaptations, components and experimental designs. The tests use small synthetic systems. This release does not establish benchmark reproduction, performance on biological recordings or GPU compatibility. APIs and checkpoint formats may change.

**Install:** Download the wheel and `SHA256SUMS` from this release. In a fresh virtual environment with Python 3.10+ and your preferred [PyTorch](https://pytorch.org/get-started/locally/) build (2.4+), run:

```bash
python -m pip install ./temporal_boltzmann-0.1.0a0-py3-none-any.whl
```

The source distribution includes the notebooks, tests and documentation. No PyPI publication is required.
