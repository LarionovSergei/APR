# Incident Runbook

This runbook provides a minimal checklist for common alerts from the credit API.

## High Error Rate

1. Check API logs (Loki / kubectl logs) for 5xx stack traces.
2. Verify model availability (`/health`, `MODEL_PATH`).
3. Check recent deploys and rollback if needed.
4. Inspect resource usage for OOM or CPU throttling.

## High Latency

1. Check CPU/memory saturation for API pods.
2. Review slow requests in logs.
3. Verify downstream dependencies (storage, model loading).
4. Consider scaling replicas.

## No Traffic

1. Verify Ingress and Service are healthy.
2. Check that DNS resolves to the Ingress host.
3. Confirm readiness/liveness probes are passing.
4. Validate any scheduled jobs or load tests.

## Drift Detected (Data/Concept)

1. Review drift reports in `reports/monitoring/`.
2. Confirm data quality and pipeline freshness.
3. Trigger retraining workflow if drift is confirmed.
4. Compare model performance metrics before/after.
