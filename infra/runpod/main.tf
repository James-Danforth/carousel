resource "runpod_network_volume" "checkpoints" {
  name        = var.volume_name
  size        = var.volume_size_gb
  data_center = var.data_center
  type        = var.volume_type
}

resource "runpod_pod" "trainer" {
  name        = var.pod_name
  image       = var.pytorch_image
  gpu_type_id = var.gpu_type_id
  gpu_count   = var.gpu_count
  cloud       = var.cloud
  disk        = var.container_disk_gb

  start_ssh     = true
  start_jupyter = false
  ports         = ["22/tcp"]

  data_center_ids = [runpod_network_volume.checkpoints.data_center]
  network_volumes = [
    {
      volume_id = runpod_network_volume.checkpoints.id
      path      = var.mount_path
    }
  ]
}
