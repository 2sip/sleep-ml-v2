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

## SUBMISSION CONFIG: enable transductive normalization for this entry.
## The toggle is read from the environment by train_model at (organizer) train
## time and baked into the model; run_model then normalizes each unseen site with
## a QuantileTransformer fit on that site's own feature distribution. Default (unset)
## is the baseline pipeline; this ENV is what makes this a transductive entry.
ENV SLEEP_ML_TRANSDUCTIVE=1

## The Challenge system will run train_model.py and run_model.py directly.
## No ENTRYPOINT or CMD is required by the PhysioNet submission system,
## as it specifies the command at runtime.
