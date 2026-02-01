resource "yandex_storage_bucket" "artifacts" {
  bucket        = var.bucket_name
  acl           = "private"
  force_destroy = var.force_destroy

  versioning {
    enabled = true
  }
}
