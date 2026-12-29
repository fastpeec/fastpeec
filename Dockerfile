# Multi-stage Dockerfile for Fast-PEEC v0.1
# Builds the Rust (PyO3 + rayon) wheel once and installs it into a slim Python 3.12 runtime
# with zero Rust toolchain required at runtime.
#
# Build:  docker build -t fastpeec:0.1.4 .
# Test:   docker run --rm fastpeec:0.1.4 python tests/test_stage0_analytical.py
# CLI:    docker run --rm -v "$PWD:/work" fastpeec:0.1.4 \
#           fastpeec eval --stackup sg13g2 --layout examples/example_layout.json --out /work/out.s4p

FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && \
    pip install --no-cache-dir "maturin>=1.7,<2.0"

WORKDIR /src
COPY Cargo.toml Cargo.lock pyproject.toml README.md LICENSE ./
COPY rust_src ./rust_src
COPY src ./src

RUN maturin build --release --out /wheels

FROM python:3.12-slim AS runtime

ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY --from=builder /wheels/*.whl /tmp/wheels/
RUN pip install --no-cache-dir /tmp/wheels/*.whl && rm -rf /tmp/wheels

COPY examples ./examples
COPY tests ./tests

CMD ["fastpeec", "--help"]
