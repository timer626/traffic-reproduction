#!/usr/bin/env bash
set -euo pipefail

# Allow short end-to-end checks while keeping full training as the default.
EPOCHS="${EPOCHS:-10}"

# Keep data download and original RBLJAN preprocessing in one reproducible entrypoint.
python scripts/download_data.py
python scripts/prepare_rbljan_data.py --dataset iscx
python scripts/prepare_rbljan_data.py --dataset ustc
python scripts/rbljan_queue.py --datasets iscx ustc --epochs "${EPOCHS}"
python scripts/collect_metrics.py
