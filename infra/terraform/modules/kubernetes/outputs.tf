output "cluster_id" {
  value       = yandex_kubernetes_cluster.this.id
  description = "Kubernetes cluster ID"
}

output "cluster_name" {
  value       = yandex_kubernetes_cluster.this.name
  description = "Kubernetes cluster name"
}

output "cpu_node_group_id" {
  value       = yandex_kubernetes_node_group.cpu.id
  description = "CPU node group ID"
}

output "gpu_node_group_id" {
  value       = var.enable_gpu ? yandex_kubernetes_node_group.gpu[0].id : null
  description = "GPU node group ID"
}
