.PHONY: help setup test lint type data train detector-eval calibrate sim experiments figures reproduce docs audit clean

ifeq ($(OS),Windows_NT)
PYTHON ?= venv/Scripts/python.exe
else
PYTHON ?= venv/bin/python
endif
RUFF = $(PYTHON) -m ruff
MYPY = $(PYTHON) -m mypy
PYTEST = $(PYTHON) -m pytest

help:
	@echo "Available commands:"
	@echo "  setup       - Install dependencies in virtual environment"
	@echo "  test        - Run CPU-only test suite (pytest)"
	@echo "  lint        - Run ruff check and format check"
	@echo "  type        - Run mypy type checking"
	@echo "  data        - Parse and prepare dataset splits"
	@echo "  train       - Prepare or execute explicit Hydra training settings (TRAIN_ARGS)"
	@echo "  detector-eval - Evaluate existing detector weights (not training)"
	@echo "  calibrate   - Run perception calibration"
	@echo "  sim         - Run simulation benchmark"
	@echo "  experiments - Run complete experiment matrix"
	@echo "  figures     - Generate publication-ready figures and tables"
	@echo "  reproduce   - Regenerate all results, figures and tables"
	@echo "  docs        - Check local Markdown links"
	@echo "  audit       - Check legacy hashes, likely secrets, and large workspace files"
	@echo "  clean       - Clean temporary build and cache artifacts"

setup:
	$(PYTHON) -m pip install -e ".[dev,serve]"

test:
	$(PYTEST) tests/ -m "not gpu and not slow"

lint:
	$(RUFF) check src/ tests/
	$(RUFF) format --check src/ tests/

type:
	$(MYPY) src/asg/

data-bundled:
	$(PYTHON) -m asg.data.splits

data:
	$(PYTHON) scripts/prepare_official_data.py --extract

train:
	$(PYTHON) -m asg.perception.training $(TRAIN_ARGS)

detector-eval:
	$(PYTHON) -m asg.perception.evaluation $(EVAL_ARGS)

calibrate:
	$(PYTHON) -m asg.perception.calibration

sim:
	$(PYTHON) -m asg.sim.env

experiments:
	$(PYTHON) -m asg.eval.run_experiments

figures:
	$(PYTHON) -m asg.eval.plots
	$(PYTHON) -m asg.eval.tables

reproduce: experiments figures

docs:
	$(PYTHON) scripts/check_docs.py

audit:
	$(PYTHON) scripts/audit_repo.py

clean:
	Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .pytest_cache, .mypy_cache, .ruff_cache, build, dist, *.egg-info
