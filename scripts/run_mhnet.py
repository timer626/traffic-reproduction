"""Train and evaluate MH-Net on a persisted flow-disjoint split."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path('/root/traffic-reproduction')
DATASETS = {
    'ustc': ('ustc-tfc-fixed', 'fixed_ustc_split', 'USTCTFCFixedConfig', 1.0, 0.6),
    'iscx': ('iscx-vpn-fixed', 'fixed_iscx_split', 'ISCXVPNFixedConfig', 0.5, 1.0),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--prefix', default='fixed')
    args = parser.parse_args()

    dataset, module, config_class, coe, coe_graph = DATASETS[args.dataset]
    # Use the active environment instead of a host-specific envs/ path.
    python_executable = os.environ.get('MHNET_PYTHON', sys.executable)
    env = os.environ.copy()
    # Preserve CUDA library paths provided by the Docker image.
    env['LD_LIBRARY_PATH'] = os.environ.get('LD_LIBRARY_PATH', str(ROOT / 'envs/conda-mhnet/lib'))
    train_args = [
        'train_new.py', '--dataset', dataset, '--prefix', args.prefix,
        '--coe', str(coe), '--coe_graph', str(coe_graph), '--seq_aug_ratio', '0.6',
        '--drop_edge_ratio', '0.05', '--drop_node_ratio', '0.1', '--K', '15',
        '--hp_ratio', '0.5', '--tau', '0.07', '--gtau', '0.07',
    ]
    setup = (
        f'from {module} import {config_class}; {config_class}.MAX_EPOCH={args.epochs}; '
        f'import runpy, sys; sys.argv={train_args!r}; '
        "runpy.run_path('train_new.py', run_name='__main__')"
    )
    subprocess.run([python_executable, '-u', '-c', setup], cwd=ROOT / 'MH-Net', env=env, check=True)
    subprocess.run([
        python_executable, '-u', 'test_new.py',
        '--dataset', dataset, '--prefix', args.prefix,
    ], cwd=ROOT / 'MH-Net', env=env, check=True)


if __name__ == '__main__':
    main()
