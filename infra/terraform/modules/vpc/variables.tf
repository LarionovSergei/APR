variable "network_name" {
  type        = string
  description = "VPC network name"
}

variable "subnets" {
  type = map(object({
    zone = string
    cidr = string
  }))
  description = "Subnets map"
}

variable "security_group_name" {
  type        = string
  description = "Security group name"
}
