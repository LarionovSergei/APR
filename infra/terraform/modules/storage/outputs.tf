output "bucket_name" {
  value       = yandex_storage_bucket.artifacts.bucket
  description = "Bucket name"
}

output "bucket_id" {
  value       = yandex_storage_bucket.artifacts.id
  description = "Bucket ID"
}
