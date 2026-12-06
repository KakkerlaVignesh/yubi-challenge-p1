PYTHON ?= python
PYTHONPATH := src

.PHONY: run test bench serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_bonds.batch

run: test
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m yubi_bonds.cli demo --out outputs

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn yubi_bonds.api:app --host 0.0.0.0 --port 8000
