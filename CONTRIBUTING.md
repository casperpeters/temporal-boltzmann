# Contributing to Temporal Boltzmann

Thanks for helping improve this research library. A small, reproducible counterexample is as useful as a new model.

## Run the checks

Use a new virtual environment with Python 3.10 or later. To use a particular CPU or GPU build, install [PyTorch](https://pytorch.org/get-started/locally/) in that environment first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,notebooks]'
make check
make benchmark
make notebooks
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell. Without Make, use `python -m ruff check src tests examples notebooks validation`, `python -m ruff format --check src tests examples notebooks validation`, `python -m pytest -q` and `python examples/persistence.py`. The notebook target runs Jupyter in fresh kernels and writes executed copies to `build/notebooks/`.

`make validation` runs the validation tests and summarizes stored fish and parity results. It does **not** download recordings or refit the benchmarks. See the [validation report](validation/README.md) for reproduction instructions. Write fresh results outside the repository. Keep the original runs, negative results, seeds, splits, metric definitions and source digests intact when adding a comparison.

## Reporting a bug

Include the package version or commit, operating system, Python and PyTorch versions, device, dtype, random seed and a minimal example with expected and observed behavior. Use small synthetic tensors instead of recordings or proprietary checkpoints. Never include credentials, participant identifiers or private data in an issue, a notebook output or a pull request.

## Changing a model

1. Start a branch from `main`. Add a test that fails for the behavior you want to change.
2. For a published mechanism, link the primary source and equation. State what crosses time, the observation support, the normalization and the training objective. Document departures from the source in the [coverage map](docs/coverage.md). Label new designs **experimental**. Do not equate synthetic correctness tests with a replication.
3. Keep the public tensor layout `[batch, time, features]` unless an API explicitly documents another shape. Check dtype, device and `state_dict` restoration. For causal models, alter a suffix and show that earlier outputs are unchanged.
4. Check a tiny system against an independent calculation where possible: enumerate states, integrate a density, compare to a finite difference or measure sampling moments. Show that training updates the intended parameters. Add public models to the [API matrix](tests/test_public_api.py) or a dedicated contract test.
5. Keep changes focused. Explain the scientific or numerical effect, show how you tested it and note what remains unverified. Run the checks above before opening a pull request. CI also builds a wheel from the source distribution and tests the installed package outside the checkout.

For notebook changes, restart the kernel and run all cells. Use only deterministic, shareable inputs. Inspect outputs and remove local paths, widget state and execution timestamps before committing. Do not commit generated distributions, large datasets or trained weights.

By contributing, you agree to provide your contribution under the project's [MIT license](LICENSE). Only submit work you have permission to share.
