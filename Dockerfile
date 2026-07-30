FROM python:3.10-slim-bullseye

## DO NOT EDIT these 3 lines.
RUN mkdir /challenge
COPY ./ /challenge
WORKDIR /challenge

## Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

## Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

## OOM hard cap. train_model parallelises feature extraction across workers;
## measured per-worker peak RSS is ~4.5 GB (bounded — no leak over 150 records).
## The adaptive cap (_safe_worker_count) falls back to the host CPU count when it
## cannot read the container memory limit, which on a many-core machine spawns far
## too many workers and OOMs (the observed training failure). This hard override
## is deterministic and detection-independent: 6 workers x ~4.5 GB = ~27 GB, safe
## under the 60 GiB budget, and 6,600 records at ~3.1 s/record / 6 ~= 1 h (well
## within the time budget). SLEEP_ML_MAX_WORKERS wins verbatim over detection.
ENV SLEEP_ML_MAX_WORKERS=6

## The Challenge system will run train_model.py and run_model.py directly.
## No ENTRYPOINT or CMD is required by the PhysioNet submission system,
## as it specifies the command at runtime.
