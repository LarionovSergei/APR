variable "folder_id" {
  type        = string
  description = "Folder ID"
}

variable "log_group_name" {
  type        = string
  description = "Logging group name"
}

variable "retention_hours" {
  type        = number
  description = "Log retention in hours"
  default     = 168
}
