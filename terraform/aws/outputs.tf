# MIT License. Copyright (c) 2026.

output "results_bucket" {
  description = "S3 bucket for checkpoints + outputs (features/, loso/, code/)."
  value       = aws_s3_bucket.results.bucket
}

output "asg_name" {
  description = "Auto Scaling Group name. Scale to 0 to stop; back to 1 to resume."
  value       = aws_autoscaling_group.run.name
}

output "code_bundle_s3_uri" {
  description = "Upload the repo bundle here BEFORE apply (see docs/AWS_RUN.md)."
  value       = "s3://${var.results_bucket}/${var.code_bundle_key}"
}

output "monitor_hint" {
  description = "How to watch progress."
  value       = "aws s3 ls s3://${var.results_bucket}/features/ --recursive | wc -l  # records done; verdicts at s3://${var.results_bucket}/loso/verdicts.txt"
}
