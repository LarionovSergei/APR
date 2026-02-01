terraform {
  backend "s3" {
    endpoint                    = "storage.yandexcloud.net"
    bucket                      = "CHANGE_ME"
    region                      = "ru-central1"
    key                         = "terraform/credit-api/terraform.tfstate"
    access_key                  = "CHANGE_ME"
    secret_key                  = "CHANGE_ME"
    skip_region_validation      = true
    skip_credentials_validation = true
    skip_metadata_api_check     = true
    force_path_style            = true
  }
}
