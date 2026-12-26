terraform {
  required_version = ">= 1.6"

  required_providers {
    runpod = {
      source  = "runpod/runpod"
      version = "~> 2.0"
    }
  }
}

provider "runpod" {
  # Reads from terraform.tfvars (runpod_api_key) if set, otherwise falls back to RUNPOD_API_KEY env var.
  api_key = var.runpod_api_key
}
