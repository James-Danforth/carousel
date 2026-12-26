variable "runpod_api_key" {
  description = "RunPod API key (optional if RUNPOD_API_KEY env var is set). Put this in terraform.tfvars (gitignored)."
  type        = string
  default     = null
  sensitive   = true
}

variable "pod_name" {
  description = "Display name for the RunPod training pod."
  type        = string
  default     = "carousel-25m-trainer"
}

variable "volume_name" {
  description = "Name for the persistent RunPod network volume storing checkpoints and tokenizer."
  type        = string
  default     = "carousel-25m-storage"
}

variable "use_network_volume" {
  description = "If true, creates a separate runpod_network_volume (locks pod to one rack/DC). If false (recommended for 4090 availability), uses the pod's built-in persistent_volume across any US data center."
  type        = bool
  default     = false
}

variable "data_center" {
  description = "RunPod data center ID (used when use_network_volume = true)."
  type        = string
  default     = "US-TX-3"
}

variable "us_data_centers" {
  description = "Candidate US data centers when use_network_volume = false (RunPod picks whichever has a free GPU)."
  type        = list(string)
  default     = ["US-TX-3", "US-IL-1", "US-KS-2", "US-MO-1", "US-MO-2", "US-WA-1", "US-CA-2", "US-GA-2", "US-NE-1", "US-CO-1"]
}

variable "gpu_type_id" {
  description = "RunPod GPU model ID."
  type        = string
  default     = "NVIDIA GeForce RTX 4090"
}

variable "gpu_count" {
  description = "Number of GPUs to attach."
  type        = number
  default     = 1
}

variable "cloud" {
  description = "RunPod cloud tier: SECURE (datacenter, recommended) or COMMUNITY."
  type        = string
  default     = "SECURE"
}

variable "volume_size_gb" {
  description = "Persistent network volume size in GB (10-4096; 30 GB easily holds checkpoints, tokenizer, and HF cache)."
  type        = number
  default     = 30
}

variable "volume_type" {
  description = "Network volume storage tier: STANDARD or HIGH_PERFORMANCE."
  type        = string
  default     = "STANDARD"
}

variable "container_disk_gb" {
  description = "Ephemeral container root disk size in GB."
  type        = number
  default     = 30
}

variable "mount_path" {
  description = "Mount path for the persistent network volume inside the pod."
  type        = string
  default     = "/workspace"
}

variable "pytorch_image" {
  description = "PyTorch CUDA container image."
  type        = string
  default     = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
}
