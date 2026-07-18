# AWS Run — CPU Spot Harness (PhysioNet 2026)

Resumable, spot-preemption-safe infrastructure to run the "AWS run" on **CPU spot
instances**: extract features from the 6,600-record training set (~1.36 TB in S3),
then run the LOSO ablations whose paired-bootstrap verdicts set the shipped knobs.

> **Deployed from the `infra/aws-spot-harness` branch, by hand. NOT from master and
> NOT by CI.** Master stays competition-ready. `terraform apply` is a spend decision.

## What the run produces (and what it does NOT)

The AWS run is **measurement only**. It does not train or submit a model — the
competition organizers run `team_code.train_model` in their own container. It
produces, in the results S3 bucket:

- `features/all_features.csv` — the labelled feature matrix (reused for all ablations).
- `loso/{baseline,transductive,degraded_noaug,degraded_aug}.{npz,log}` — per-ablation pooled predictions + logs.
- `loso/verdicts.txt` — the paired-bootstrap `--compare` results (the decisions).

The full-data train + the **supplementary-record crash gate run locally in Docker**
before submitting (see "Pre-submission gate" below), not on the spot fleet.

## Architecture

```
                 Auto Scaling Group (desired=1, 100% Spot, multi-family,
                 capacity-optimized, capacity_rebalance=ON)
                          │  launches / replaces
                          ▼
        ┌──────────────────────────────────────────────┐
        │ CPU spot instance (c6i/c6a/m6i/m6a .4xlarge)  │
        │  user-data: unpack repo bundle from S3,        │
        │             uv venv, systemd service           │
        │  harness.sh  (Restart=on-failure)              │
        │   Phase A : resumable feature extraction ──────┼─► s3://RESULTS/features/<site>/<rec>.json
        │   Phase A': assemble ──────────────────────────┼─► s3://RESULTS/features/all_features.csv
        │   Phase C : evaluate_loso ablations + compare ─┼─► s3://RESULTS/loso/*.npz, verdicts.txt
        │   on completion: scale ASG to 0 (self-teardown)│
        └───────────────────┬────────────────────────────┘
       reads (IAM role)      │ writes (IAM role)
   s3://sleep-ml-data-large  ▼  s3://RESULTS (versioned, lifecycle-expiry)
```

## Checkpoint & preemption design

- **Checkpoint unit = one record.** For each record the extractor streams its EDF +
  CAISR from S3 to local scratch, runs the existing pipeline (`preprocess_edf` +
  `read_caisr_annotations` + `get_all_features`), writes the feature row to
  `s3://RESULTS/features/<site>/<rec>.json`, then deletes the local files. A record
  whose object already exists is **skipped** — so restart is free.
- **Only a few EDFs are on disk at once** (workers × ~206 MB); we stream, never store
  the 1.36 TB. A 100 GB gp3 root volume is ample.
- **Spot interruption** (2-minute notice): the extractor traps SIGTERM and polls
  IMDSv2 (`/latest/meta-data/spot/instance-action`); it drains the in-flight pool
  and exits 0. Completed records are already durable in S3.
- **Preemption resilience is the ASG's job, not systemd's.** When an instance is
  reclaimed, the ASG (desired=1, capacity_rebalance) launches a replacement, which
  re-runs user-data → `harness.sh` → resumes via skip-if-exists. `Restart=on-failure`
  only recovers within-instance crashes; a clean completion does not restart.
- **Self-teardown:** on completion the harness scales its own ASG to 0, terminating
  the spot instance so there is no idle billing. Results persist in S3.
- **Phases are idempotent:** each skips if its S3 output exists, so a restart mid-run
  continues from the current phase.

## Why CPU spot (no GPU)

The pipeline is entirely CPU: `HistGradientBoostingClassifier`, and scipy/mne/edfio
feature extraction. There is no GPU code path. Feature extraction parallelizes across
vCPUs (~270 MB RAM/worker), so a 16 vCPU / 32–64 GB instance balances parallelism
against streaming I/O. Multiple instance families widen spot capacity and cut
interruption rate.

## Cost estimate

Dominated by instance-hours (intra-region S3→EC2 transfer is free; S3 storage of the
feature JSONs + CSV is a few hundred MB).

| Item | Estimate |
|------|----------|
| Feature extraction (6,600 records, ~14 workers) | ~4–7 h |
| LOSO ablations (4 configs over ~6,600 rows) | ~1–2 h |
| Spot price, 4xlarge, us-west-2 | ~$0.25–0.40 / h |
| **Total** | **~$2–6** (plus negligible S3) |

Spot preemptions add restart overhead but not much: only in-flight records are
redone. Widen `instance_types` if interruptions are frequent.

## Deploy → monitor → teardown

Prereqs: `terraform` ≥ 1.5, AWS creds with permission to create the bucket/IAM/ASG,
run from `infra/aws-spot-harness`.

```bash
# 0. From the repo root, on the infra branch:
git checkout infra/aws-spot-harness

# 1. Choose a globally-unique results bucket name.
RESULTS=sleep-ml-results-<you>-$(date +%Y%m%d)

# 2. Create the results bucket FIRST (terraform also manages it, but the code
#    bundle must exist before the instance boots). Easiest: let terraform create
#    everything, then upload the bundle, then let the ASG instance start — or
#    pre-create the bucket and upload, then apply. Simplest ordering:
cd terraform/aws
terraform init
terraform apply -var="results_bucket=$RESULTS"        # creates bucket + fleet

# 3. Upload the repo bundle the instance unpacks (auth-free code delivery):
cd ../..
git archive --format=tar.gz -o /tmp/repo.tar.gz HEAD
aws s3 cp /tmp/repo.tar.gz "s3://$RESULTS/code/repo.tar.gz"
#    If the instance already booted before the bundle existed, bounce it:
#    aws autoscaling start-instance-refresh --auto-scaling-group-name physionet-run

# 4. Monitor:
aws s3 ls "s3://$RESULTS/features/" --recursive | grep -c '\.json$'   # records done
aws s3 cp "s3://$RESULTS/loso/verdicts.txt" -                          # final verdicts (when done)
#    Instance logs: EC2 console → the physionet-run instance → `journalctl -u physionet-run`
#    (via SSM Session Manager if you add the SSM role) or the per-phase *.log in S3.

# 5. Teardown (the harness self-scales to 0 on completion; this removes everything):
cd terraform/aws
terraform destroy -var="results_bucket=$RESULTS"
```

> **Ordering note:** the instance needs the code bundle at boot. If `apply` launches
> the instance before step 3, the first boot fails to find the bundle and
> `Restart=on-failure` retries; do step 3 promptly (or run an instance refresh).
> A future refinement is to gate user-data on the bundle's presence.

## Reading the verdicts → shipped knobs

`loso/verdicts.txt` holds two paired-bootstrap `--compare` results (ship iff the CI
excludes 0):

- **transductive vs baseline** — if the delta CI is positive, build the production
  transductive inference in `team_code.py` (see `design/BACKLOG.md`); otherwise leave
  the global-QT fallback.
- **degraded: augmented vs no-aug** — if positive (or the augmented pooled AC-AUROC on
  degraded holdouts is clearly higher / prevents collapse), ship augmentation on
  (default `SLEEP_ML_AUGMENT_FACTOR=2`); if it hurts, ship `SLEEP_ML_AUGMENT_FACTOR=0`.

Honest caveat: the degradation pattern is inferred from **10** supplementary I0007
records — a proxy. Treat "helps" as "worth keeping on," and cross-check with the
supplementary gate below.

## Pre-submission gate (local, NOT on the spot fleet)

Before spending a scored submission:
1. Run the container end-to-end in local Docker within the time budget.
2. Run inference on all 20 supplementary records (`s3://sleep-ml-data-supplmentary`,
   sites I0004 + I0007) — must complete crash-free with in-range probabilities.

Only then submit from master. 8 scored entries remain; the first must be crash-free
known-good.
