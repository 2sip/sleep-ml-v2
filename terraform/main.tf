# Terraform example for CI/CD Infrastructure
# This can be used to provision cloud resources for testing or deployment.

terraform {
  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0.1"
    }
  }
}

provider "docker" {
  host = "unix:///var/run/docker.sock"
}

# Example: Managing the Docker image lifecycle or a remote registry
# For PhysioNet, this is mostly for local testing or private staging.
resource "docker_image" "sleep_ml_v2" {
  name = "2sip/sleep-ml-v2:latest"
  keep_locally = true
}

# To use Terraform for CI/CD in a more advanced way, you would:
# 1. Use it to provision GitHub Action Runners on AWS/GCP.
# 2. Use it to provision a Kubernetes cluster to run your scale tests.
# 3. Use the 'terraform' GHA action to automate infra changes on every PR.
