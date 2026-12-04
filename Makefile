IMAGE ?= yubi-illiquid-valuation
OUT   ?= $(CURDIR)/output

.PHONY: run build evaluate test test-thorough docker-test local clean

## One command: build the container and run end-to-end on sample data (< 3 min).
run: build
	docker run --rm -v "$(OUT):/app/output" $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Run the engine on your own data directory (bonds.csv, trades.csv, curve.csv).
## make evaluate DATA=/abs/path/to/data
evaluate: build
	docker run --rm -v "$(DATA):/app/data/input:ro" -v "$(OUT):/app/output" $(IMAGE) \
		run --data data/input --out output

test:
	uv run pytest -q

test-thorough:
	HYPOTHESIS_PROFILE=thorough uv run pytest -q

docker-test:
	docker build --build-arg INSTALL_DEV=1 -t $(IMAGE)-dev .
	docker run --rm --entrypoint pytest $(IMAGE)-dev -q

## Without Docker (needs uv)
local:
	uv run python -m illiquid_valuation all

clean:
	rm -rf output data/sample .pytest_cache
