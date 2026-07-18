# MIT License. Copyright (c) 2026.
#
# PhysioNet 2026 AWS spot-run harness — CPU spot fleet that self-heals on
# preemption and resumes the checkpointed run from S3.
#
# Design:
#  - Results S3 bucket holds per-record feature checkpoints + outputs. Because the
#    checkpoint unit is one record in S3, a preempted instance loses at most the
#    in-flight records; a replacement resumes via skip-if-exists.
#  - An Auto Scaling Group (desired=1) with a 100% Spot mixed-instances policy over
#    several CPU families, capacity-optimized allocation, and capacity_rebalance ON,
#    so AWS proactively replaces an instance about to be reclaimed.
#  - The launch template's user-data unpacks the repo bundle from S3 (auth-free for
#    a private repo via the instance role) and runs harness.sh as a systemd service
#    with Restart=always, so a replacement instance auto-resumes.
#
# NOT applied by CI and NOT deployed from master — this is run by hand from the
# infra branch. `terraform apply` is a spend decision.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

data "aws_caller_identity" "current" {}

# Latest Amazon Linux 2023 AMI via SSM public parameter.
data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# Default VPC/subnets keep the footprint minimal; the run only needs S3 egress.
data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

# ---------------------------------------------------------------------------
# Results bucket — checkpoints + outputs
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "results" {
  bucket = var.results_bucket
}

resource "aws_s3_bucket_versioning" "results" {
  bucket = aws_s3_bucket.results.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "results" {
  bucket = aws_s3_bucket.results.id
  rule {
    id     = "expire-run-artifacts"
    status = "Enabled"
    filter {}
    expiration {
      days = var.results_retention_days
    }
    noncurrent_version_expiration {
      noncurrent_days = 7
    }
  }
}

resource "aws_s3_bucket_public_access_block" "results" {
  bucket                  = aws_s3_bucket.results.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# ---------------------------------------------------------------------------
# IAM — least privilege: read data buckets, read+write results, CW Logs
# ---------------------------------------------------------------------------
data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "run" {
  name               = "physionet-run-role"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

data "aws_iam_policy_document" "run" {
  statement {
    sid     = "ReadDataBuckets"
    actions = ["s3:GetObject", "s3:ListBucket"]
    resources = concat(
      [for b in var.read_buckets : "arn:aws:s3:::${b}"],
      [for b in var.read_buckets : "arn:aws:s3:::${b}/*"],
    )
  }
  statement {
    sid       = "ReadWriteResults"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:DeleteObject"]
    resources = [aws_s3_bucket.results.arn, "${aws_s3_bucket.results.arn}/*"]
  }
  statement {
    sid       = "CloudWatchLogs"
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"]
    resources = ["arn:aws:logs:${var.region}:${data.aws_caller_identity.current.account_id}:log-group:/physionet-run*"]
  }
  statement {
    # Let the instance scale its own ASG to 0 on completion (self-teardown).
    sid       = "SelfScaleDown"
    actions   = ["autoscaling:UpdateAutoScalingGroup", "autoscaling:DescribeAutoScalingGroups"]
    resources = ["*"] # ASG UpdateAutoScalingGroup does not support resource-level scoping
  }
}

resource "aws_iam_role_policy" "run" {
  name   = "physionet-run-policy"
  role   = aws_iam_role.run.id
  policy = data.aws_iam_policy_document.run.json
}

resource "aws_iam_instance_profile" "run" {
  name = "physionet-run-profile"
  role = aws_iam_role.run.name
}

# ---------------------------------------------------------------------------
# Security group — egress only (S3, package repos, CloudWatch)
# ---------------------------------------------------------------------------
resource "aws_security_group" "run" {
  name_prefix = "physionet-run-"
  vpc_id      = data.aws_vpc.default.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  lifecycle {
    create_before_destroy = true
  }
}

# ---------------------------------------------------------------------------
# Launch template — bootstrap + systemd service (Restart=always)
# ---------------------------------------------------------------------------
locals {
  user_data = base64encode(templatefile("${path.module}/user_data.sh.tftpl", {
    region          = var.region
    results_bucket  = var.results_bucket
    data_bucket     = var.data_bucket
    code_bundle_key = var.code_bundle_key
    workers         = var.workers
    asg_name        = var.run_name
  }))
}

resource "aws_launch_template" "run" {
  name_prefix   = "physionet-run-"
  image_id      = data.aws_ssm_parameter.al2023.value
  user_data     = local.user_data
  ebs_optimized = true

  iam_instance_profile {
    arn = aws_iam_instance_profile.run.arn
  }
  vpc_security_group_ids = [aws_security_group.run.id]

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = var.scratch_gb
      volume_type           = "gp3"
      delete_on_termination = true
    }
  }

  metadata_options {
    http_tokens   = "required" # IMDSv2 (the spot-interruption poll uses it)
    http_endpoint = "enabled"
  }

  tag_specifications {
    resource_type = "instance"
    tags          = { Name = "physionet-run" }
  }
  lifecycle {
    create_before_destroy = true
  }
}

# ---------------------------------------------------------------------------
# ASG — 100% Spot, multi-family, capacity-optimized, rebalancing ON
# ---------------------------------------------------------------------------
resource "aws_autoscaling_group" "run" {
  name                = var.run_name # fixed name so the harness can self-scale to 0
  desired_capacity    = 1
  min_size            = 0
  max_size            = 1
  vpc_zone_identifier = data.aws_subnets.default.ids

  # Proactively replace an instance flagged for reclamation; the replacement
  # resumes the checkpointed run.
  capacity_rebalance = true

  mixed_instances_policy {
    instances_distribution {
      on_demand_base_capacity                  = 0
      on_demand_percentage_above_base_capacity = 0 # 100% spot
      spot_allocation_strategy                 = "capacity-optimized"
    }
    launch_template {
      launch_template_specification {
        launch_template_id = aws_launch_template.run.id
        version            = "$Latest"
      }
      dynamic "override" {
        for_each = var.instance_types
        content {
          instance_type = override.value
        }
      }
    }
  }

  tag {
    key                 = "Name"
    value               = "physionet-run"
    propagate_at_launch = true
  }
}
