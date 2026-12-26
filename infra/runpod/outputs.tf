output "pod_id" {
  description = "RunPod Pod ID (use in the RunPod console or CLI to connect via SSH/Jupyter)."
  value       = runpod_pod.trainer.id
}

output "network_volume_id" {
  description = "Persistent network volume ID (null when using built-in pod persistent_volume)."
  value       = var.use_network_volume ? runpod_network_volume.checkpoints[0].id : null
}

output "data_center" {
  description = "Data center hosting the pod."
  value       = runpod_pod.trainer.data_center_id
}

output "mount_path" {
  description = "Path inside the pod where persistent storage is mounted."
  value       = var.mount_path
}

output "next_steps" {
  description = "Commands to run inside the pod once connected via SSH."
  value       = <<-EOT
    1. Upload or git-clone `model/` into ${var.mount_path}/model
    2. Start a tmux session and run Stage 1 (3B tokens, ~13-19h on RTX 4090, ~$6-$9):
       tmux new -s carousel
       cd ${var.mount_path}/model && pip install -e . datasets
       python scripts/pretrain_cloud.py \
         --train-tokenizer \
         --d-model 512 --l1-slots 512 --l2-slots 64 --scratchpad-slots 32 \
         --eviction learned --tokens 3000000000 \
         --seq-len 1024 --batch-size 6 --grad-accum 20 --compile \
         --save-dir ${var.mount_path}/checkpoints/carousel25m_stage1
    3. Run Stage 2 SFT (RAG + Chat + Doc-to-Code, ~1-2h, ~$0.50-$1):
       python scripts/sft_rag_cloud.py \
         --init-from ${var.mount_path}/checkpoints/carousel25m_stage1/latest.pt \
         --tokenizer ${var.mount_path}/checkpoints/carousel25m_stage1/tokenizer.json \
         --steps 4000 --batch-size 8 --grad-accum 4 \
         --save-dir ${var.mount_path}/checkpoints/carousel25m_stage2_sft
    4. Download ${var.mount_path}/checkpoints/carousel25m_stage2_sft/latest.pt + tokenizer.json
    5. Run `terraform destroy` to stop all GPU & storage billing!
  EOT
}
