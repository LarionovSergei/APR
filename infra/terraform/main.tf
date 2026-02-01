module "vpc" {
  source              = "./modules/vpc"
  network_name        = var.network_name
  subnets             = var.subnets
  security_group_name = var.security_group_name
}

module "storage" {
  source       = "./modules/storage"
  bucket_name  = var.storage_bucket_name
  folder_id    = var.yc_folder_id
}

module "monitoring" {
  source             = "./modules/monitoring"
  folder_id          = var.yc_folder_id
  log_group_name     = var.log_group_name
  retention_hours    = var.log_retention_hours
}

module "kubernetes" {
  source                   = "./modules/kubernetes"
  cluster_name             = var.cluster_name
  network_id               = module.vpc.network_id
  subnet_ids               = module.vpc.subnet_ids
  security_group_id        = module.vpc.security_group_id
  zone                     = var.yc_zone
  release_channel          = var.release_channel
  network_policy_provider  = var.network_policy_provider
  log_group_id             = module.monitoring.log_group_id

  cpu_node_count           = var.cpu_node_count
  gpu_node_count           = var.gpu_node_count
  enable_gpu               = var.enable_gpu

  cpu_platform_id          = var.cpu_platform_id
  cpu_cores                = var.cpu_cores
  cpu_memory_gb            = var.cpu_memory_gb

  gpu_platform_id          = var.gpu_platform_id
  gpu_cores                = var.gpu_cores
  gpu_memory_gb            = var.gpu_memory_gb
  gpu_gpus                 = var.gpu_gpus

  node_disk_size_gb        = var.node_disk_size_gb
  node_disk_type           = var.node_disk_type
  folder_id                = var.yc_folder_id
}
