#!/usr/bin/env bash
set -euo pipefail

# Keep data download and original RBLJAN preprocessing in one reproducible entrypoint.
python scripts/download_data.py
python scripts/prepare_rbljan_data.py --dataset iscx
python scripts/prepare_rbljan_data.py --dataset ustc
python scripts/rbljan_queue.py --datasets iscx ustc
python scripts/collect_metrics.py
