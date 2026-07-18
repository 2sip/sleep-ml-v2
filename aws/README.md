# aws/ — PhysioNet 2026 AWS run

Resumable, spot-preemption-safe harness for the CPU spot "AWS run" (feature
extraction over 6,600 records + LOSO ablations). **Deployed from the
`infra/aws-spot-harness` branch, by hand — never from master or CI.**

- `run/extract_features_resumable.py` — per-record, S3-checkpointed feature
  extraction (skip-if-exists → free restart after spot preemption).
- `run/assemble_features.py` — concatenate per-record JSONs + join official labels
  into `all_features.csv`.
- `run/harness.sh` — idempotent phased orchestration (extract → assemble → LOSO
  ablations + paired-bootstrap verdicts); self-scales the ASG to 0 on completion.
- Terraform in `../terraform/aws/`.

Full runbook, architecture, checkpoint design, and cost estimate: **`../docs/AWS_RUN.md`**.
