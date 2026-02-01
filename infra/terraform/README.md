# Terraform (Yandex Cloud)

This directory contains Infrastructure as Code for:

- VPC
- Managed Kubernetes
- Object Storage
- Monitoring (logging group)

## Remote State (Object Storage)

The backend is configured in `backend.tf`. It is recommended to pass secrets
via a separate file:

```
terraform init -backend-config=backend.hcl
```

Example `backend.hcl`:

```
bucket      = "my-tfstate-bucket"
key         = "terraform/credit-api/terraform.tfstate"
region      = "ru-central1"
endpoint    = "storage.yandexcloud.net"
access_key  = "YC_ACCESS_KEY"
secret_key  = "YC_SECRET_KEY"
```

## Environments

```
terraform plan -var-file=envs/staging/terraform.tfvars
terraform apply -var-file=envs/staging/terraform.tfvars
```

Update `envs/*/terraform.tfvars` with your cloud IDs and token.
