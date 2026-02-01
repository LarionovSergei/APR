# Monitoring and Observability

This directory contains base configuration and runbooks for the monitoring stack:
Prometheus, Grafana, and centralized logging with Loki + Promtail.

## Prometheus

- `monitoring/prometheus/prometheus.yml` - base scrape config (local/dev).
- `monitoring/prometheus/alert_rules.yml` - alert rules (local/dev).
- `k8s/monitoring/servicemonitor.yaml` - ServiceMonitor for kube-prometheus-stack.
- `k8s/monitoring/prometheus-rules.yaml` - PrometheusRule for alerts.

## Grafana

- Dashboards are stored in `monitoring/grafana/dashboards/`.
- Import manually or provision via ConfigMap if you use kube-prometheus-stack.

## Logging (Loki/Promtail)

- `monitoring/loki/loki.yaml` - Loki config (single-node).
- `monitoring/promtail/promtail.yaml` - Promtail config for Kubernetes logs.

## Runbook

- `monitoring/runbook.md`

## Helm (optional, recommended for Kubernetes)

Example commands:

```
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add grafana https://grafana.github.io/helm-charts
helm repo update

kubectl create namespace monitoring
helm install kps prometheus-community/kube-prometheus-stack -n monitoring

helm install loki grafana/loki-stack -n monitoring

kubectl apply -f k8s/monitoring
```

Notes:
- `kps` is the release name used in `ServiceMonitor` / `PrometheusRule` labels.
- Update the service name or labels if you change the API service.
