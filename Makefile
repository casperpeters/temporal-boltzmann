PYTHON ?= python
export OMP_NUM_THREADS ?= 1
.PHONY: check test benchmark
check:
	$(PYTHON) -m ruff check src tests examples
	$(PYTHON) -m ruff format --check src tests examples
	$(MAKE) test

test:
	$(PYTHON) -m pytest -q

benchmark:
	$(PYTHON) examples/persistence.py
