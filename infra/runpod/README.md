# RunPod Terraform Module — Carousel-25M RTX 4090 Trainer

Spins up **1× NVIDIA GeForce RTX 4090 (24 GB)** on RunPod Secure Cloud with a **30 GB persistent network volume** mounted at `/workspace` (checkpoints survive pod stops/restarts).

## Quick Start

1. **Create a RunPod API key** in RunPod Console → Settings → API Keys, and fund your account (**$20** is plenty for 3B Stage 1 + Stage 2 SFT + storage).
2. **Set your API key** in PowerShell:
   ```powershell
   $env:RUNPOD_API_KEY = "rpa_YOUR_KEY_HERE"
   ```
3. **Provision the RTX 4090 + 30 GB volume:**
   ```powershell
   cd model\infra\runpod
   terraform init
   terraform apply
   ```
   *(If `US-TX-3` has no free 4090s at the moment, pass `-var="data_center=US-CA-2"` or `-var="data_center=US-KS-2"` or `-var="data_center=EU-RO-1"`.)*
4. **Connect via SSH** (get the SSH command from RunPod Console → Pods → Connect) and follow the commands printed in `terraform output next_steps`.
5. **Tear down when finished** (stops all GPU and volume billing):
   ```powershell
   terraform destroy
   ```
   *(To destroy only the GPU pod while keeping your `/workspace` checkpoints volume: `terraform destroy -target=runpod_pod.trainer`.)*
