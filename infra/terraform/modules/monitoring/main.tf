resource "yandex_logging_group" "this" {
  name       = var.log_group_name
  folder_id  = var.folder_id
  retention_period = "${var.retention_hours}h"
}
