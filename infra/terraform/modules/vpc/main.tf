locals {
  subnet_cidrs = [for subnet in values(var.subnets) : subnet.cidr]
}

resource "yandex_vpc_network" "this" {
  name = var.network_name
}

resource "yandex_vpc_subnet" "this" {
  for_each       = var.subnets
  name           = "${var.network_name}-${each.key}"
  zone           = each.value.zone
  network_id     = yandex_vpc_network.this.id
  v4_cidr_blocks = [each.value.cidr]
}

resource "yandex_vpc_security_group" "k8s" {
  name       = var.security_group_name
  network_id = yandex_vpc_network.this.id

  ingress {
    protocol       = "ANY"
    description    = "Allow intra-cluster traffic"
    v4_cidr_blocks = local.subnet_cidrs
  }

  ingress {
    protocol       = "TCP"
    description    = "Allow HTTP/HTTPS ingress"
    v4_cidr_blocks = ["0.0.0.0/0"]
    ports          = [80, 443]
  }

  egress {
    protocol       = "ANY"
    description    = "Allow all egress traffic"
    v4_cidr_blocks = ["0.0.0.0/0"]
  }
}
