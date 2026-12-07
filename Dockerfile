# Dockerfile for SLIM-SACCCA
# Multi-stage build for minimal image size

FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# Ensure scripts are in PATH
ENV PATH=/root/.local/bin:$PATH

# Copy source code
COPY core/ ./core/
COPY models/ ./models/
COPY utils/ ./utils/
COPY uav/ ./uav/
COPY wsn/ ./wsn/
COPY baselines/ ./baselines/
COPY experiments/ ./experiments/
COPY configs/ ./configs/
COPY examples/ ./examples/
COPY tests/ ./tests/
COPY main.py .
COPY README.md .
COPY LICENSE .
COPY pyproject.toml .

# Create non-root user
RUN useradd --create-home --shell /bin/bash slim && \
    chown -R slim:slim /app
USER slim

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "main.py"]
