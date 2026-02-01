resource "yandex_iam_service_account" "cluster" {
  name        = var.service_account_name
  description = "Service account for Kubernetes cluster"
}

resource "yandex_iam_service_account" "node" {
  name        = var.node_service_account_name
  description = "Service account for Kubernetes nodes"
}

resource "yandex_resourcemanager_folder_iam_binding" "cluster_sa" {
  folder_id = var.folder_id
  role      = "k8s.clusters.agent"
  members   = ["serviceAccount:${yandex_iam_service_account.cluster.id}"]
}

resource "yandex_resourcemanager_folder_iam_binding" "cluster_sa_tunnel" {
  folder_id = var.folder_id
  role      = "k8s.tunnel.agent"
  members   = ["serviceAccount:${yandex_iam_service_account.cluster.id}"]
}

resource "yandex_resourcemanager_folder_iam_binding" "node_sa_pull" {
  folder_id = var.folder_id
  role      = "container-registry.images.puller"
  members   = ["serviceAccount:${yandex_iam_service_account.node.id}"]
}

resource "yandex_resourcemanager_folder_iam_binding" "node_sa_network" {
  folder_id = var.folder_id
  role      = "vpc.publicAdmin"
  members   = ["serviceAccount:${yandex_iam_service_account.node.id}"]
}

resource "yandex_kubernetes_cluster" "this" {
  name                    = var.cluster_name
  network_id              = var.network_id
  release_channel         = var.release_channel
  network_policy_provider = var.network_policy_provider

  master {
    zonal {
      zone      = var.zone
      subnet_id = var.subnet_ids[0]
    }
    public_ip          = true
    security_group_ids = [var.security_group_id]
  }

  dynamic "master_logging" {
    for_each = var.log_group_id != null ? [1] : []
    content {
      enabled      = true
      log_group_id = var.log_group_id
    }
  }

  service_account_id      = yandex_iam_service_account.cluster.id
  node_service_account_id = yandex_iam_service_account.node.id
}

resource "yandex_kubernetes_node_group" "cpu" {
  cluster_id = yandex_kubernetes_cluster.this.id
  name       = "${var.cluster_name}-cpu"

  instance_template {
    platform_id = var.cpu_platform_id
    resources {
      cores         = var.cpu_cores
      memory        = var.cpu_memory_gb
      core_fraction = 100
    }
    boot_disk {
      type = var.node_disk_type
      size = var.node_disk_size_gb
    }
    network_interface {
      subnet_ids         = var.subnet_ids
      security_group_ids = [var.security_group_id]
      nat                = true
    }
  }

  scale_policy {
    fixed_scale {
      size = var.cpu_node_count
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }

  maintenance_policy {
    auto_upgrade = true
    auto_repair  = true
  }
}

resource "yandex_kubernetes_node_group" "gpu" {
  count      = var.enable_gpu ? 1 : 0
  cluster_id = yandex_kubernetes_cluster.this.id
  name       = "${var.cluster_name}-gpu"

  instance_template {
    platform_id = var.gpu_platform_id
    resources {
      cores         = var.gpu_cores
      memory        = var.gpu_memory_gb
      gpus          = var.gpu_gpus
      core_fraction = 100
    }
    boot_disk {
      type = var.node_disk_type
      size = var.node_disk_size_gb
    }
    network_interface {
      subnet_ids         = var.subnet_ids
      security_group_ids = [var.security_group_id]
      nat                = true
    }
  }

  scale_policy {
    fixed_scale {
      size = var.gpu_node_count
    }
  }

  allocation_policy {
    location {
      zone = var.zone
    }
  }

  maintenance_policy {
    auto_upgrade = true
    auto_repair  = true
  }
}
