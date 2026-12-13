# Temporal Boltzmann

PyTorch implementations of the **recurrent temporal restricted Boltzmann machine (RTRBM)**, its extensions and selected comparison models. The same binary sequence can be used to check an exact likelihood, fit an approximate model, generate from a prefix and test whether full recurrence beats simple persistence.

This is research code, not a reproduction of published benchmarks. The [literature map](docs/coverage.md) distinguishes implemented equations, adaptations, proposed experiments and architectures that simply use an RTRBM. It covers the selected bibliography, not every model ever published.

## Install

Python 3.10+ and PyTorch 2.4+. PyTorch is the only direct runtime dependency. Install the desired [PyTorch build](https://pytorch.org/get-started/locally/) first if you need a specific CPU or CUDA environment. From an account with repository access:

```bash
gh repo clone casperpeters/temporal-boltzmann
cd temporal-boltzmann
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

For runtime only, use `python -m pip install .`. No PyPI release is required.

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
