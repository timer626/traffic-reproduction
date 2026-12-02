#!/usr/bin/env bash
set -euo pipefail

# Rebuild images only when requested; data and results persist in named volumes.
if [[ "${1:-}" == "--build" ]]; then
    docker compose build
fi

# Execute methods sequentially to avoid GPU and host memory contention.
docker compose run --rm download
docker compose run --rm rbljan
docker compose run --rm mhnet
docker compose run --rm metrics

# Print the final metrics artifact.
docker compose run --rm metrics cat /root/traffic-reproduction/results/metrics_no_log_path.csv
