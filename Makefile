IMAGE ?= yubi-illiquid-valuation
RUNC  := $(IMAGE)-run

.PHONY: run build evaluate test test-thorough docker-test local clean

# Results are copied out with `docker cp` instead of a bind mount: the
# container runs as non-root uid 10001, which cannot write into a host
# directory owned by another uid on Linux. `docker cp` works on every OS.

## One command: build the container and run end-to-end on sample data (< 3 min).
run: build
	-docker rm -f $(RUNC)
	docker run --name $(RUNC) $(IMAGE)
	docker cp $(RUNC):/app/output .
	docker rm $(RUNC)

build:
	docker build -t $(IMAGE) .

## Run the engine on your own data directory (bonds.csv, trades.csv, curve.csv).
## make evaluate DATA=/abs/path/to/data
evaluate: build
	-docker rm -f $(RUNC)
	docker create --name $(RUNC) $(IMAGE) run --data data/input --out output
	docker cp "$(DATA)/." $(RUNC):/app/data/input
	docker start -a $(RUNC)
	docker cp $(RUNC):/app/output .
	docker rm $(RUNC)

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
