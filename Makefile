IMAGE ?= shadowmark:1.0.0
PORT  ?= 8000
PY    ?= python3

.PHONY: run test bench scale local local-test docker-test clean

## One command: build the container, run the pipeline on sample data, serve the UI.
run:
	docker build -t $(IMAGE) .
	docker run --rm -it -p $(PORT):8000 $(IMAGE)

## Test suite inside the pinned container.
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q

## Benchmark report only (no server), written to ./reports/benchmark.json
bench:
	docker build -t $(IMAGE) .
	docker run --rm -v $(PWD)/reports:/app/reports $(IMAGE) python -m shadowmark run --out reports

## Fit-time scaling at 1x / 3x / 10x issuers
scale:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m shadowmark scale

## Without Docker (Python 3.11+): virtualenv with the same pins
local:
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt
	PYTHONPATH=src .venv/bin/python -m shadowmark serve --port $(PORT)

local-test:
	$(PY) -m venv .venv && .venv/bin/pip install -q -r requirements.txt
	PYTHONPATH=src .venv/bin/python -m pytest -q

clean:
	rm -rf .venv .pytest_cache .hypothesis **/__pycache__
