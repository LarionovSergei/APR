variable "yc_token" {
  type        = string
  description = "Yandex Cloud API token"
  sensitive   = true
}

variable "yc_cloud_id" {
  type        = string
  description = "Yandex Cloud ID"
}

variable "yc_folder_id" {
  type        = string
  description = "Yandex Cloud folder ID"
}

variable "yc_zone" {
  type        = string
  description = "Default zone"
  default     = "ru-central1-a"
}

variable "network_name" {
  type        = string
  description = "VPC network name"
  default     = "credit-vpc"
}

variable "subnets" {
  type = map(object({
    zone = string
    cidr = string
  }))
  description = "Subnets map"
  default = {
    a = {
      zone = "ru-central1-a"
      cidr = "10.10.0.0/24"
    }
  }
}

variable "security_group_name" {
  type        = string
  description = "Security group name"
  default     = "credit-k8s-sg"
}

variable "cluster_name" {
  type        = string
  description = "Kubernetes cluster name"
  default     = "credit-mlops"
}

variable "release_channel" {
  type        = string
  description = "Kubernetes release channel"
  default     = "REGULAR"
}

variable "network_policy_provider" {
  type        = string
  description = "Network policy provider for cluster"
  default     = "CALICO"
}

variable "cpu_node_count" {
  type        = number
  description = "Number of CPU nodes"
  default     = 2
}

variable "gpu_node_count" {
  type        = number
  description = "Number of GPU nodes"
  default     = 1
}

variable "enable_gpu" {
  type        = bool
  description = "Enable GPU node group"
  default     = true
}

variable "cpu_platform_id" {
  type        = string
  description = "Platform ID for CPU nodes"
  default     = "standard-v2"
}

variable "gpu_platform_id" {
  type        = string
  description = "Platform ID for GPU nodes"
  default     = "gpu-standard-v1"
}

variable "cpu_cores" {
  type        = number
  description = "CPU cores per CPU node"
  default     = 4
}

variable "cpu_memory_gb" {
  type        = number
  description = "Memory per CPU node (GB)"
  default     = 8
}

variable "gpu_cores" {
  type        = number
  description = "CPU cores per GPU node"
  default     = 8
}

variable "gpu_memory_gb" {
  type        = number
  description = "Memory per GPU node (GB)"
  default     = 16
}

variable "gpu_gpus" {
  type        = number
  description = "Number of GPUs per GPU node"
  default     = 1
}

variable "node_disk_size_gb" {
  type        = number
  description = "Node boot disk size (GB)"
  default     = 50
}

variable "node_disk_type" {
  type        = string
  description = "Node boot disk type"
  default     = "network-hdd"
}

variable "storage_bucket_name" {
  type        = string
  description = "Object Storage bucket for artifacts"
  default     = "credit-mlops-artifacts"
}

variable "log_group_name" {
  type        = string
  description = "Logging group name"
  default     = "credit-mlops-logs"
}

variable "log_retention_hours" {
  type        = number
  description = "Log retention in hours"
  default     = 168
}
