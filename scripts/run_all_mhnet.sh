#!/usr/bin/env bash
set -euo pipefail

# Preserve the CUDA library paths configured in the image.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/opt/conda-mhnet/lib}"
export PYTHONPATH="/root/traffic-reproduction/MH-Net:${PYTHONPATH:-}"

# Allow short end-to-end checks while keeping full training as the default.
EPOCHS="${EPOCHS:-10}"

python scripts/download_data.py
cd MH-Net
${MHNET_PYTHON:-python} -u fixed_iscx_split.py
${MHNET_PYTHON:-python} -u fixed_ustc_split.py
${MHNET_PYTHON:-python} ../scripts/run_mhnet.py --dataset iscx --epochs "${EPOCHS}"
${MHNET_PYTHON:-python} ../scripts/run_mhnet.py --dataset ustc --epochs "${EPOCHS}"
${MHNET_PYTHON:-python} ../scripts/collect_metrics.py
