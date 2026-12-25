FROM python:3.12-slim AS builder

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --only-binary :all: "uv==0.14.0"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --link-mode=copy --no-build

FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 app \
    && useradd --system --uid 1001 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY --from=builder /app/.venv /app/.venv
COPY src /app/src
COPY run.sh /app/run.sh
COPY docker/docker-entrypoint.sh /app/docker-entrypoint.sh

# The server needs no privileges, so hand /app to the unprivileged user: it is
# the default GENIUSAI_DATA_DIR (and model cache) location, and the PID/OK files
# live there too.
RUN chmod +x /app/run.sh /app/docker-entrypoint.sh \
    && chown -R app:app /app

USER app

EXPOSE 19819

ENTRYPOINT ["/app/docker-entrypoint.sh"]
