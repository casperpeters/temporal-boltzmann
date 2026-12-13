PYTHON ?= python
KERNEL ?= python3
export OMP_NUM_THREADS ?= 1
.PHONY: check test benchmark notebooks validation
check:
	$(PYTHON) -m ruff check src tests examples notebooks validation
	$(PYTHON) -m ruff format --check src tests examples notebooks validation
	$(MAKE) test

test:
	$(PYTHON) -m pytest -q

benchmark:
	$(PYTHON) examples/persistence.py

validation:
	$(PYTHON) -m pytest -q -rs validation
	$(PYTHON) -m validation.check
	$(PYTHON) -m validation.benchmarks

notebooks:
	mkdir -p build/notebooks
	$(PYTHON) -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 \
		--ExecutePreprocessor.kernel_name=$(KERNEL) --output-dir=build/notebooks notebooks/*.ipynb
