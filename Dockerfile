# Reproducible build: base images pinned by digest, dependencies by uv.lock.
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
COPY --from=uv /uv /usr/local/bin/uv

# No UV_COMPILE_BYTECODE: precompiling all ~4.7k files cost 53 s of build time
# and ~25% image size; only ~20% of them are ever imported.
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/mpl \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
# INSTALL_DEV=1 adds pytest/hypothesis/QuantLib for `make docker-test`.
ARG INSTALL_DEV=0

# Dependency layer first (cached unless the lockfile changes).
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_DEV" = "1" ]; then uv sync --frozen --no-install-project; \
    else uv sync --frozen --no-install-project --no-dev; fi

COPY src ./src
COPY tests ./tests
RUN if [ "$INSTALL_DEV" = "1" ]; then uv sync --frozen; else uv sync --frozen --no-dev; fi

# Only the two writable dirs are chowned: `chown -R /app` would rewrite the
# whole venv into a duplicate layer (measured: +7 min build, +500 MB).
RUN useradd --create-home --uid 10001 app && mkdir -p /app/output /app/data \
    && chown app:app /app/output /app/data
USER app

# Generates the seeded sample market, runs the walk-forward valuation,
# scores it against hidden truth and writes output/{marks.csv,metrics.json,report.html}.
ENTRYPOINT ["python", "-m", "illiquid_valuation"]
CMD ["all", "--data", "data/sample", "--out", "output"]
