#!/usr/bin/env bash
# MIT License. Copyright (c) 2026.
#
# Local CONTAINER smoke test for the PhysioNet 2026 submission. Runs the exact
# organizer flow in Docker under a competition-like memory/CPU cap:
#   1. stage a small labelled train subset + the supplementary I0004/I0007 set
#   2. docker build the submission image
#   3. train_model.py -d train -m model            (train path + memory)
#   4. run_model.py  -d test  -m model -o out      (NO -f: a crash surfaces)
#
# The point: prove the pipeline (a) does NOT crash on the unseen-site,
# degraded-CAISR I0007 shapes that broke the old code, and (b) fits the memory
# budget (the OOM that got a prior entry disqualified). Failures print loudly.
#
# This validates SUBMISSION code (team_code.py / src / organizer wrappers). It is
# ops tooling, not part of the submission. Run from the repo root.
#
# Usage: aws/local/smoke.sh [WORKDIR] [MEM] [CPUS] [AUGMENT_FACTOR]
set -euo pipefail

# Default under $HOME: Docker Desktop (macOS) shares /Users by default but NOT
# /tmp (=/private/tmp), so a /tmp bind mount comes up empty in the container.
WORKDIR="${1:-$HOME/physionet-smoke}"
# The competition instance is ~16 GB / 4 vCPU = ~4 GB per worker, and measured
# per-worker peak is ~2.5 GB. Docker Desktop's VM is often smaller than 16 GB, so
# cap MEM to what the VM can honour and scale CPUS to preserve the ~4 GB/worker
# ratio (else 4 workers in a small VM OOM spuriously). Override via args.
_VM_GIB="$(docker info --format '{{.MemTotal}}' 2>/dev/null | awk '{printf "%d", $1/1024/1024/1024}')"
_DEF_MEM_GIB=16; [ -n "$_VM_GIB" ] && [ "$_VM_GIB" -lt 16 ] && _DEF_MEM_GIB=$((_VM_GIB - 1))
MEM="${2:-${_DEF_MEM_GIB}g}"
_MEM_GIB="${MEM%g}"
CPUS="${3:-$(( _MEM_GIB / 4 > 0 ? _MEM_GIB / 4 : 1 ))}"   # ~4 GB/worker, like the real instance
AUG="${4:-0}"                   # baseline submission = augmentation OFF
echo "config: MEM=$MEM CPUS=$CPUS (VM=${_VM_GIB:-?}GiB) AUG=$AUG  [~4GB/worker ratio]"
IMAGE=sleep-ml-smoke:local
PY_STAGE="${PY:-uv run python}"
mkdir -p "$WORKDIR"

echo "== 1. staging data (small train subset + supplementary I0004/I0007) =="
$PY_STAGE aws/local/stage_smoke_data.py --out "$WORKDIR"

echo "== 2. docker build =="
docker build -t "$IMAGE" .

run_capped() {  # phase-name, docker-args...
  local name="$1"; shift
  set +e
  docker run --rm --memory="$MEM" --memory-swap="$MEM" --cpus="$CPUS" \
    -e SLEEP_ML_AUGMENT_FACTOR="$AUG" \
    -v "$WORKDIR:/data" "$IMAGE" "$@"
  local rc=$?
  set -e
  if [ "$rc" -eq 137 ]; then
    echo "FAIL [$name]: exit 137 — OOM-killed at --memory=$MEM. This would be disqualified."
    exit 1
  elif [ "$rc" -ne 0 ]; then
    echo "FAIL [$name]: exit $rc — the pipeline CRASHED (run_model has no --allow_failures, as the organizers run it)."
    exit 1
  fi
  echo "OK [$name]"
}

echo "== 3. train_model (aug factor=$AUG, --memory=$MEM --cpus=$CPUS) =="
run_capped train python train_model.py -d /data/train -m /data/model -v

echo "== 4. run_model on supplementary I0004/I0007 (NO --allow_failures) =="
run_capped infer python run_model.py -d /data/test -m /data/model -o /data/out -v

echo "== 5. validate outputs =="
$PY_STAGE - "$WORKDIR" <<'PYEOF'
import sys, os, glob, pandas as pd, numpy as np
out = os.path.join(sys.argv[1], 'out')
# run_model writes an updated demographics table with predictions per record.
csvs = glob.glob(os.path.join(out, '**', '*.csv'), recursive=True)
assert csvs, f'no output CSVs under {out}'
n_ok = 0
for c in csvs:
    df = pd.read_csv(c)
    prob_cols = [x for x in df.columns if 'Probab' in x or 'probability' in x.lower()]
    for pc in prob_cols:
        v = pd.to_numeric(df[pc], errors='coerce').dropna()
        assert ((v >= 0) & (v <= 1)).all(), f'{pc} has out-of-range probabilities in {c}'
        n_ok += len(v)
print(f'OK validate: {len(csvs)} output file(s), {n_ok} probabilities all in [0,1]')
PYEOF

echo "== SMOKE PASSED: no crash on I0007 shapes, within ${MEM} memory, outputs valid. =="
echo "   (aug factor=$AUG — the baseline-submission config)"
