#!/usr/bin/env bash
set -euo pipefail

# Rebuild images only when requested; data and results persist in named volumes.
if [[ "${1:-}" == "--build" ]]; then
    docker compose build
fi

# Pass the epoch count into both training containers for configurable short runs.
EPOCHS="${EPOCHS:-10}"

# Execute methods sequentially to avoid GPU and host memory contention.
docker compose run --rm download
docker compose run --rm -e "EPOCHS=${EPOCHS}" rbljan
docker compose run --rm -e "EPOCHS=${EPOCHS}" mhnet
docker compose run --rm metrics

# Print the final metrics artifact.
docker compose run --rm metrics cat /root/traffic-reproduction/results/metrics_no_log_path.csv
