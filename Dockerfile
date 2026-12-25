FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    make \
    python3 \
    python3-pytest \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN ./scripts/verify.sh

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 \
    python3 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system exactsmc \
    && useradd --system --gid exactsmc --no-create-home exactsmc

WORKDIR /app
COPY --from=builder /src/build/libexact_smc.so /app/build/libexact_smc.so
COPY --from=builder /src/build/exact-smc /app/build/exact-smc
COPY --from=builder /src/runtime/exact_smc /app/runtime/exact_smc
COPY --from=builder /src/pyproject.toml /app/pyproject.toml

ENV PYTHONPATH=/app/runtime \
    LD_LIBRARY_PATH=/app/build \
    PYTHONUNBUFFERED=1

USER exactsmc
EXPOSE 8080

CMD ["python3", "-m", "exact_smc.cli", "--serve", "--host", "0.0.0.0", "--port", "8080"]
