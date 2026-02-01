variable "bucket_name" {
  type        = string
  description = "Object Storage bucket name"
}

variable "folder_id" {
  type        = string
  description = "Folder ID"
}

variable "force_destroy" {
  type        = bool
  description = "Allow Terraform to destroy bucket with objects"
  default     = false
}
