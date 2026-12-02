#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="/opt/conda-mhnet/lib"
export PYTHONPATH="/root/traffic-reproduction/MH-Net:${PYTHONPATH:-}"

python scripts/download_data.py
cd MH-Net
${MHNET_PYTHON:-python} -u fixed_iscx_split.py
${MHNET_PYTHON:-python} -u fixed_ustc_split.py
${MHNET_PYTHON:-python} ../scripts/run_mhnet.py --dataset iscx --epochs 10
${MHNET_PYTHON:-python} ../scripts/run_mhnet.py --dataset ustc --epochs 10
${MHNET_PYTHON:-python} ../scripts/collect_metrics.py
