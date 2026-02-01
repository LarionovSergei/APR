output "network_id" {
  value       = yandex_vpc_network.this.id
  description = "Network ID"
}

output "subnet_ids" {
  value       = [for subnet in yandex_vpc_subnet.this : subnet.id]
  description = "Subnet IDs"
}

output "security_group_id" {
  value       = yandex_vpc_security_group.k8s.id
  description = "Security group ID"
}
