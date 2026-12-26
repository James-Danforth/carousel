resource "runpod_network_volume" "checkpoints" {
  count       = var.use_network_volume ? 1 : 0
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

  # Built-in persistent pod volume (/workspace) when not locked to a single network-volume rack
  persistent_volume = var.use_network_volume ? null : {
    size = var.volume_size_gb
    path = var.mount_path
  }

  data_center_ids = var.use_network_volume ? [runpod_network_volume.checkpoints[0].data_center] : var.us_data_centers
  network_volumes = var.use_network_volume ? [
    {
      volume_id = runpod_network_volume.checkpoints[0].id
      path      = var.mount_path
    }
  ] : null
}
