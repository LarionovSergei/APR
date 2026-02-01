output "network_id" {
  value       = module.vpc.network_id
  description = "VPC network ID"
}

output "subnet_ids" {
  value       = module.vpc.subnet_ids
  description = "Subnet IDs"
}

output "security_group_id" {
  value       = module.vpc.security_group_id
  description = "Security group ID"
}

output "kubernetes_cluster_id" {
  value       = module.kubernetes.cluster_id
  description = "Kubernetes cluster ID"
}

output "kubernetes_cluster_name" {
  value       = module.kubernetes.cluster_name
  description = "Kubernetes cluster name"
}

output "storage_bucket_name" {
  value       = module.storage.bucket_name
  description = "Object Storage bucket name"
}

output "log_group_id" {
  value       = module.monitoring.log_group_id
  description = "Logging group ID"
}
