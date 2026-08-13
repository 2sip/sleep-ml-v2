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

## Worker cap. The CAISR-only entry opens only the tiny algorithmic-annotation
## EDFs (no raw physio), so per-worker RSS is a few hundred MB — 6 workers is
## comfortably safe. Retained from #47 (the raw-physio path OOM'd when the
## adaptive cap fell back to host CPU count); hard override, wins over detection.
ENV SLEEP_ML_MAX_WORKERS=6

## SUBMISSION CONFIG: this is the LEAN CAISR-ONLY entry.
## train_model/run_model use the 29-feature stage-transition + soft-prob core
## computed from the algorithmic-annotation EDFs ALONE — the raw physio EDF is
## never opened. Best cross-site config on LOSO (AC-AUROC 0.644, CI[0.615,0.672])
## and maximally grader-robust: no raw-signal processing (the OOM/timeout risk),
## no torch, tiny I/O. The toggle is read by train_model and baked into the model,
## so run_model needs no env var. Default (unset) is the baseline pipeline.
ENV SLEEP_ML_CAISR_ONLY=1

## The Challenge system will run train_model.py and run_model.py directly.
## No ENTRYPOINT or CMD is required by the PhysioNet submission system,
## as it specifies the command at runtime.
