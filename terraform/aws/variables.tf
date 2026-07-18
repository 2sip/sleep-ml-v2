# MIT License. Copyright (c) 2026.
# Variables for the PhysioNet 2026 AWS spot-run harness.

variable "region" {
  description = "AWS region. Must match the data buckets (measured: us-west-2)."
  type        = string
  default     = "us-west-2"
}

variable "run_name" {
  description = "Fixed name for the ASG/role/profile. Fixed (not prefixed) so the harness can scale its own ASG to 0 on completion without a circular dependency."
  type        = string
  default     = "physionet-run"
}

variable "results_bucket" {
  description = "Name of the S3 bucket to create for checkpoints + outputs (globally unique)."
  type        = string
}

variable "data_bucket" {
  description = "S3 bucket holding the 6,600-record training set."
  type        = string
  default     = "sleep-ml-data-large"
}

variable "read_buckets" {
  description = "All S3 buckets the run reads (data + supplementary for the gate)."
  type        = list(string)
  default     = ["sleep-ml-data-large", "sleep-ml-data", "sleep-ml-data-supplmentary"]
}

variable "code_bundle_key" {
  description = "S3 key (in results_bucket) of the repo tarball user-data unpacks. Auth-free code delivery for a private repo via the instance IAM role — no GitHub token on the box. Upload before apply (see docs/AWS_RUN.md)."
  type        = string
  default     = "code/repo.tar.gz"
}

variable "instance_types" {
  description = "CPU spot candidates (no GPU — the pipeline is CPU-bound). 16 vCPU / 32-64 GB balances feature-extraction parallelism (~270 MB/worker) against streaming I/O. Multiple families widen spot capacity."
  type        = list(string)
  default     = ["c6i.4xlarge", "c6a.4xlarge", "m6i.4xlarge", "m6a.4xlarge", "c5.4xlarge", "m5.4xlarge"]
}

variable "workers" {
  description = "Feature-extraction worker processes. Blank = nproc-1 on the instance."
  type        = string
  default     = ""
}

variable "scratch_gb" {
  description = "Root/scratch EBS size (GB). We STREAM EDFs (a few x 206 MB at a time) — not the 1.36 TB set — plus the feature CSV. 100 GB is ample headroom."
  type        = number
  default     = 100
}

variable "results_retention_days" {
  description = "Lifecycle expiry for run artifacts in the results bucket."
  type        = number
  default     = 30
}
