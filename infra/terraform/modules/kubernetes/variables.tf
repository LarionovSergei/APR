variable "cluster_name" {
  type        = string
  description = "Kubernetes cluster name"
}

variable "network_id" {
  type        = string
  description = "VPC network ID"
}

variable "subnet_ids" {
  type        = list(string)
  description = "Subnet IDs"
}

variable "security_group_id" {
  type        = string
  description = "Security group ID"
}

variable "zone" {
  type        = string
  description = "Default zone"
}

variable "release_channel" {
  type        = string
  description = "Kubernetes release channel"
}

variable "network_policy_provider" {
  type        = string
  description = "Network policy provider"
}

variable "log_group_id" {
  type        = string
  description = "Logging group ID"
  default     = null
}

variable "folder_id" {
  type        = string
  description = "Folder ID"
}

variable "service_account_name" {
  type        = string
  description = "Service account name for cluster"
  default     = "k8s-cluster-sa"
}

variable "node_service_account_name" {
  type        = string
  description = "Service account name for nodes"
  default     = "k8s-node-sa"
}

variable "cpu_node_count" {
  type        = number
  description = "Number of CPU nodes"
}

variable "gpu_node_count" {
  type        = number
  description = "Number of GPU nodes"
}

variable "enable_gpu" {
  type        = bool
  description = "Enable GPU node group"
}

variable "cpu_platform_id" {
  type        = string
  description = "Platform ID for CPU nodes"
}

variable "cpu_cores" {
  type        = number
  description = "CPU cores per CPU node"
}

variable "cpu_memory_gb" {
  type        = number
  description = "Memory per CPU node (GB)"
}

variable "gpu_platform_id" {
  type        = string
  description = "Platform ID for GPU nodes"
}

variable "gpu_cores" {
  type        = number
  description = "CPU cores per GPU node"
}

variable "gpu_memory_gb" {
  type        = number
  description = "Memory per GPU node (GB)"
}

variable "gpu_gpus" {
  type        = number
  description = "Number of GPUs per GPU node"
}

variable "node_disk_size_gb" {
  type        = number
  description = "Node boot disk size (GB)"
}

variable "node_disk_type" {
  type        = string
  description = "Node boot disk type"
}
