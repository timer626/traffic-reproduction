"""Run all RBLJAN variants sequentially with separate logs."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path('/root/traffic-reproduction')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--datasets', nargs='+', choices=('iscx', 'ustc'), default=['iscx', 'ustc'])
    # Keep full training by default but allow short end-to-end checks.
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    variants = ('cnn', 'rnn', 'mlp', 'no_gan', 'flow')
    for dataset in args.datasets:
        for variant in variants:
            if args.resume and dataset == 'iscx' and variant == 'cnn':
                continue
            if args.resume and dataset == 'iscx' and variant in ('rnn', 'mlp'):
                continue
            log_path = ROOT / 'logs' / f'{dataset}_rbljan_{variant}.log'
            print(f'Starting {dataset} {variant}', flush=True)
            with log_path.open('w') as log:
                # Use the active environment instead of a host-specific envs/ path.
                subprocess.run([
                    sys.executable, '-u',
                    str(ROOT / 'scripts/run_rbljan.py'),
                    '--dataset', dataset, '--variant', variant, '--epochs', str(args.epochs),
                ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f'Finished {dataset} {variant}', flush=True)


if __name__ == '__main__':
    main()
