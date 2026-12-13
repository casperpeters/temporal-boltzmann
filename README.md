# Temporal Boltzmann

[![CI](https://github.com/casperpeters/temporal-boltzmann/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/casperpeters/temporal-boltzmann/actions/workflows/ci.yml) · [v0.2.0-alpha](https://github.com/casperpeters/temporal-boltzmann/releases/tag/v0.2.0-alpha) · [MIT](LICENSE) · [Cite this software](CITATION.cff)

Train a **recurrent temporal restricted Boltzmann machine (RTRBM)** in PyTorch, forecast from a prefix and compare it with static and diagonal-recurrence controls. For small systems you can also compute exact likelihoods to check an implementation.

**Research alpha.** The [paper-to-code map](docs/coverage.md) covers 30 selected works, not 30 reproductions. The [scientific validation report](validation/README.md) evaluates **v0.1.0-alpha** on real data and compares it with the original zebrafish implementation. Those results do not validate the new execution modes. The source distribution includes the validation scripts and results; the wheel contains the library.

**Numerical caution:** all 72 short CPU/CUDA comparisons passed, but long FP32 filters on one real checkpoint diverged. Use [the FP64 checks](validation/parity/README.md) before relying on long trajectories. On two small [zebrafish panels](validation/fish/RESULTS.md), diagonal recurrence beat full recurrence, reversing the ordering in the synthetic example below.

![Binary RTRBM filtering: each observation updates a hidden mean through W, and the previous mean changes the next hidden bias through U.](docs/figures/filtering.svg)

## Install

Python 3.10+ and PyTorch 2.4+. PyTorch is the only direct runtime dependency. Start in a fresh virtual environment and install your preferred [PyTorch build](https://pytorch.org/get-started/locally/) first. To install the alpha directly from GitHub:

```bash
python -m pip install https://github.com/casperpeters/temporal-boltzmann/releases/download/v0.2.0-alpha/temporal_boltzmann-0.2.0a0-py3-none-any.whl
```

The GitHub tag `v0.2.0-alpha` corresponds to Python package version `0.2.0a0`. No PyPI release is needed.

## Tutorials

The notebooks include executed plots. Each runs independently on synthetic data.

1. [Forecast from a prefix](notebooks/01-forecasting.ipynb): fit a binary model, test for future leakage and score each horizon.
2. [Compare recurrence controls](notebooks/02-recurrence-controls.ipynb): retrain three models with paired initialization seeds on one split.
3. [Transfer or learn continuous hidden states](notebooks/03-continuous-hidden.ipynb): compare the binary transfer path with an experimental dReLU recurrence.

To run them locally, clone the release and install the optional dependencies:

```bash
git clone --branch v0.2.0-alpha https://github.com/casperpeters/temporal-boltzmann.git
cd temporal-boltzmann
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,notebooks]' jupyterlab
jupyter lab notebooks/
```

For a noninteractive run use `make notebooks`. On Windows, use `.venv\Scripts\Activate.ps1` in PowerShell instead of `source`.

## First experiment

```python
import torch
from temporal_boltzmann import RTRBM, synthetic_chain, score_forecast

torch.manual_seed(7)
train = synthetic_chain(64, 7, 3, seed=24)
test = synthetic_chain(48, 7, 3, seed=25)
model = RTRBM(n_visible=3, n_hidden=8)
model.fit(train, method="exact", epochs=20, lr=0.05)

with torch.no_grad():
    nll = model.loss(test, method="exact")             # nats per frame
    filtered = model(test)                             # [48, 7, 8]
    draws = model.forecast(test[:, :4], steps=3, k=20) # [48, 3, 3]
    mse = score_forecast(model, test, prefix=4, draws=16, k=20)
print(nll.item(), mse.tolist())
```

Data are floating tensors **[batch, time, visible]**, one complete sequence per batch item. The default observations are binary. Use equal-length sequences or windows: there is no padding mask. `model(x)` sees the current frame. Do not score it or `reconstruct(x)` as a forecast. A forecast only takes a prefix. To generate unconditionally, use `model.sample(batch_size=8, steps=20)`.

`method="exact"` enumerates discrete states and is restricted to small systems. For larger inputs use `model.fit(x, method="cd", k=5)` or persistent `method="pcd"`. CD objectives are **not likelihoods**. Forecasts are finite-chain Gibbs draws, even after exact training.

## Choose a model

### Transfer training modes (new in v0.2.0-alpha)

For new binary transfer research, start with `strict`. Use the same mode, backend and random seeds in both arms of a comparison. The following example accepts a spatial weight matrix `[hidden, visible]` and a floating `x` of shape `[batch, time, visible]` on the same device:

```python
from temporal_boltzmann import TransferRTRBM

model = TransferRTRBM(weights, precision="strict", backend="auto", sparsity="squared_l1")
print(model.cd_backend)  # device/dtype eligibility, not per-batch telemetry
history = model.fit(x, method="cd", k=14, penalty_weight=0.0)
```

| `precision` | Training behavior | Use |
|---|---|---|
| `strict` | Preserve frame-by-frame projection order and PyTorch draws. On supported GPUs, fuse bias and sigmoid. | Default. Use `backend="torch"` to disable Triton. Not a cross-platform bitwise guarantee. |
| `balanced` | Batch input projections across observed time and broadcast visible biases. Keep model dtype and PyTorch draws. | Routine development. Summation order can change long trajectories. |
| `fast` | As balanced; also use FP16 inputs and FP32 outputs for CD/PCD projection products plus a separate visible-sampling stream. | Exploratory sweeps. Changes draws and potentially later shuffles. Confirm findings in strict mode. |

`backend="auto"` selects Triton for eligible NVIDIA CUDA FP32 CD/PCD (SM80+, no autocast, compatible Triton installed); otherwise `strict` and `balanced` use PyTorch. Explicit `backend="triton"` and `fast` CD/PCD require a supported GPU; `fast` also requires PyTorch ≥2.11. Install the matching CUDA PyTorch build with its Triton dependency. CPU-only imports do not need Triton. Compilation errors are surfaced, not silently retried with another random stream. `precision` is an execution policy, not a dtype conversion or a global determinism setting. It does not change `sample` or `forecast` kernels. Exact likelihood does not use a Gibbs backend. Other model classes are unchanged.

In automatic mode, oversized batches beyond the Triton indexing limit fall back to PyTorch for `strict` and `balanced`. Reduce the batch size for `fast` or an explicit Triton backend.

Sparsity is off by default. Choose `sparsity="l1"`, `"group_lasso"` or `"squared_l1"` and supply a positive `penalty_weight` to enable it. Squared L1 sums squared row norms **without** a ½ factor. It enters the per-frame objective before clipping and Adam. Do not copy coefficients from an external velocity penalty. Save the constructor settings and `cd_backend` with your results: state dictionaries still contain only parameters and buffers. `fit()` creates a fresh optimizer per call.

### Model families

![History paths in a CRBM, stochastic TRBM, RTRBM and RNN-RBM: observed frames, sampled binary state, posterior mean and separate RNN state, respectively.](docs/figures/state-paths.svg)

| Implementation status | Examples | What it means |
|---|---|---|
| Published mechanism | `RTRBM`, `LSTMRTRBM`, `RTMRBM`, `RTVarianceGaussianRBM`, `GatedSCRBM` | Implements the specified equations, not the complete training protocol or reported results. |
| Adaptation or component | `SRTRBM`, `SSRTRBM`, `TransferRTRBM`, `HDRBM`, `AdaptiveRTDBN`, `ARTRBM`, `RTDFHead` | Changes a constraint or update, or provides part of a larger system. |
| Experimental | `RTRBM(4, 3, hidden="drelu")`, `recurrence="attention"`, `DenoisingRTDBN` | Research designs tested here, not attributed to the cited authors as verified recurrent implementations. |
| Controls and comparators | `RBM`, `recurrence="diagonal"`, `TRBM`, `CRBM`, `EchoStateCRBM` | Baselines and alternative state mechanisms, not all RTRBM variants. |

The [coverage map](docs/coverage.md) lists the source, differences and tests for each entry. In particular, transferring a static spatial matrix into a binary model is **not** the same as fitting recurrent dReLU units.

### By task

| Question | Entry point |
|---|---|
| Do interactions improve on individual persistence? | `RBM`, `RTRBM(..., recurrence="diagonal")`, `RTRBM` |
| How should history enter? | `visible_feedback=True`, `temporal_lags=(1, 3)`, `LSTMRTRBM`, `RNNRBM` |
| Known connectivity or learned blocks? | `SRTRBM`, with or without a fixed `graph` |
| Real-valued measurements? | `GaussianRTRBM`, `VarianceGaussianRTRBM`, `RTVarianceGaussianRBM`, `RTGBRBM` |
| Spike-and-slab features? | `SSRTRBM` (ss-RTRBM), `SSSRTRBM` (ss-SRTRBM) |
| Transfer spatial assemblies or learn continuous hidden states jointly? | `TransferRTRBM`, `RTRBM(..., hidden="drelu")` |
| Subject covariates or multiple synchronized streams? | `HDRBM`, `RTMRBM` |
| Greedy, adaptive or denoising encoders? | `RTDBN`, `AdaptiveRTDBN`, `DenoisingRTDBN` |
| Predict labels? | `RTDRBM`, `SCRBM`, `GatedSCRBM` with `gate="input"` or `"output"`, `ARTRBM`, `RTDFHead` |
| Compare against a different state mechanism? | `TRBM` (stochastic), `CRBM` (observed history), `EchoStateCRBM` (fixed reservoir) |

See the [generative equations and training notes](docs/generative.md), [classifier and field equations](docs/classifiers.md), [exact stochastic TRBM](docs/trbm.md) and [paper-by-paper scope](docs/coverage.md). All model entry points can be imported from `temporal_boltzmann`.

## Reproduce the checks

```bash
make check                  # Ruff + pytest, or run python -m pytest -q
python examples/persistence.py
```

The [public API matrix](tests/test_public_api.py) trains small instances, checks causal prefixes and restores `state_dict` checkpoints. Additional tests use explicit path enumeration, numerical quadrature, finite differences and sampled moments. [Field refinement](tests/test_field.py) and [continuous hidden distributions](tests/test_drelu.py) have separate contracts. Save model constructor arguments with a checkpoint; `state_dict` alone is not a full training resume.

A single seeded CPU run of the example (PyTorch 2.11.0, noisy rotating bits, 64 training and 48 independent test sequences) produced:

| Retrained model | Test NLL, nats/frame ↓ | Forecast MSE at 1 / 2 / 3 steps ↓ |
|---|---:|---:|
| Static | 2.1099 | 0.2560 / 0.2433 / 0.2536 |
| Diagonal recurrence | 2.0503 | 0.2472 / 0.2563 / 0.2552 |
| Full recurrence | 1.2680 | 0.1443 / 0.1788 / 0.1980 |

The data generator deliberately rotates information between channels. This is a sanity check, not evidence that a fitted edge is causal or that this ranking generalizes to a biological recording. No pretrained weights or real datasets are bundled.

## Citation and contributions

Please cite the [software version](CITATION.cff) and the original papers behind the models you use. For the original RTRBM see [Sutskever, Hinton & Taylor (2008)](https://proceedings.neurips.cc/paper/2008/file/9ad6aaed513b73148b7d49f70afcfb32-Paper.pdf). See [contribution guidelines](CONTRIBUTING.md) for testing and reporting conventions and the [changelog](CHANGELOG.md) for release notes.
