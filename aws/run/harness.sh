#!/usr/bin/env bash
# MIT License. Copyright (c) 2026.
#
# PhysioNet 2026 AWS-run orchestration. Idempotent, spot-preemption-safe.
# Run as a systemd service with Restart=always: if the spot instance is preempted,
# a replacement instance re-runs this script, which resumes from the current phase.
#
#   Phase A  resumable feature extraction  -> s3://$RESULTS/features/*.json
#   Phase A' assemble                       -> s3://$RESULTS/features/all_features.csv
#   Phase C  evaluate_loso ablations+compare-> s3://$RESULTS/loso/*.npz, verdicts.txt
#
# There is deliberately no "train the shipped model" phase: the competition
# organizers run team_code.train_model in THEIR container, so we do not submit a
# pre-trained model. The AWS run's job is MEASUREMENT — extract features once,
# then run the LOSO ablations whose paired-bootstrap verdicts set the shipped
# knobs (SLEEP_ML_AUGMENT_FACTOR, whether to build production transductive). The
# full-data train + supplementary-record crash gate runs LOCALLY in Docker before
# submitting (see docs/AWS_RUN.md), not on this spot fleet. Replicating
# train_model's training half here would create a third mirror of the pipeline —
# the exact drift that caused the evaluate_loso #41 detour — so we don't.
#
# Each phase is skipped if its S3 output already exists, so restart is free.
# Configuration comes from the environment (set by the launch-template user-data):
#   RESULTS_BUCKET (required), DATA_BUCKET (default sleep-ml-data-large),
#   WORKERS, SCRATCH, REPO_DIR.
set -euo pipefail

: "${RESULTS_BUCKET:?RESULTS_BUCKET is required}"
DATA_BUCKET="${DATA_BUCKET:-sleep-ml-data-large}"
SCRATCH="${SCRATCH:-/mnt/scratch}"
REPO_DIR="${REPO_DIR:-/opt/sleep-ml-v2}"
WORKERS="${WORKERS:-$(( $(nproc) - 1 ))}"
mkdir -p "$SCRATCH"
cd "$REPO_DIR"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

s3_exists() { aws s3api head-object --bucket "$RESULTS_BUCKET" --key "$1" >/dev/null 2>&1; }

expected_records() {
  aws s3 cp "s3://$DATA_BUCKET/demographics.csv" "$SCRATCH/demographics.csv" --only-show-errors
  uv run python -c "from helper_code import find_patients; print(len(find_patients('$SCRATCH/demographics.csv')))"
}

extracted_count() {
  aws s3 ls "s3://$RESULTS_BUCKET/features/" --recursive 2>/dev/null | grep -c '\.json$' || true
}

# ---- Phase A: resumable feature extraction ----------------------------------
if s3_exists "features/all_features.csv"; then
  log "Phase A/A': all_features.csv present — skipping extraction+assemble."
else
  EXPECTED="$(expected_records)"
  log "Phase A: extraction. expected records=$EXPECTED, already done=$(extracted_count)"
  # Loop the extractor: a spot interruption makes it exit 0 mid-pass; the systemd
  # restart re-enters here. We also loop within a single instance until every
  # record (minus the all_features.csv sentinel) has a feature/error object.
  for attempt in $(seq 1 100); do
    uv run python aws/run/extract_features_resumable.py \
      --data-bucket "$DATA_BUCKET" --results-bucket "$RESULTS_BUCKET" \
      --workers "$WORKERS" --scratch "$SCRATCH"
    DONE="$(extracted_count)"
    log "Phase A: pass $attempt complete — $DONE/$EXPECTED records have an object."
    [ "$DONE" -ge "$EXPECTED" ] && break
    log "Phase A: incomplete (likely spot interruption) — retrying pass."
  done
  log "Phase A': assembling all_features.csv"
  uv run python aws/run/assemble_features.py \
    --data-bucket "$DATA_BUCKET" --results-bucket "$RESULTS_BUCKET" --scratch "$SCRATCH"
fi

FEAT_CSV="$SCRATCH/all_features.csv"
aws s3 cp "s3://$RESULTS_BUCKET/features/all_features.csv" "$FEAT_CSV" --only-show-errors
aws s3 cp "s3://$DATA_BUCKET/demographics.csv" "$SCRATCH/demographics.csv" --only-show-errors

# ---- Phase C: LOSO ablations + paired-bootstrap verdicts --------------------
if s3_exists "loso/verdicts.txt"; then
  log "Phase C: verdicts.txt present — LOSO ablations already done. Run complete."
  exit 0
fi
log "Phase C: LOSO ablations"
run_loso() {  # name, extra-flags...
  local name="$1"; shift
  uv run python evaluate_loso.py --feature_file "$FEAT_CSV" \
    --data_folder "$SCRATCH" --use_percentile_threshold \
    --dump_pooled "$SCRATCH/${name}.npz" "$@" | tee "$SCRATCH/${name}.log"
  aws s3 cp "$SCRATCH/${name}.npz" "s3://$RESULTS_BUCKET/loso/${name}.npz" --only-show-errors
  aws s3 cp "$SCRATCH/${name}.log" "s3://$RESULTS_BUCKET/loso/${name}.log" --only-show-errors
}
run_loso baseline
run_loso transductive --transductive
run_loso degraded_noaug --degrade-holdout
run_loso degraded_aug   --degrade-holdout --augment

log "Phase C: paired-bootstrap comparisons"
{
  echo "== transductive vs baseline =="
  uv run python evaluate_loso.py --compare "$SCRATCH/transductive.npz" "$SCRATCH/baseline.npz"
  echo "== degraded: augmented vs no-aug =="
  uv run python evaluate_loso.py --compare "$SCRATCH/degraded_aug.npz" "$SCRATCH/degraded_noaug.npz"
} | tee "$SCRATCH/verdicts.txt"
aws s3 cp "$SCRATCH/verdicts.txt" "s3://$RESULTS_BUCKET/loso/verdicts.txt" --only-show-errors
log "RUN COMPLETE. Results under s3://$RESULTS_BUCKET/ (features/, model/, loso/)."
