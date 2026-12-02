"""Train one RBLJAN variant on a persisted flow-disjoint split."""

import argparse
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path('/root/traffic-reproduction')
DATASETS = {
    'ustc': (
        'USTC-TFC',
        ['Cridex', 'Geodo', 'Htbot', 'Miuref', 'Neris', 'Nsis-ay', 'Shifu', 'Tinba', 'Virut', 'Zeus',
         'BitTorrent', 'FTP', 'Facetime', 'Gmail', 'MySQL', 'Outlook', 'Skype', 'WorldOfWarcraft', 'SMB', 'Weibo'],
    ),
    'iscx': ('ISCX-VPN', ['Chat', 'Email', 'File', 'P2P', 'Streaming', 'VoIP']),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--variant', choices=('cnn', 'rnn', 'mlp', 'no_gan', 'flow'), required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    dataset, classes = DATASETS[args.dataset]
    os.chdir(ROOT / 'RBLJAN')
    sys.path.insert(0, str(ROOT / 'RBLJAN'))
    import utils
    utils.CLASSES = classes
    utils.LABELS = {label: index for index, label in enumerate(classes)}
    utils.NUM_LABELS = len(classes)
    utils.DATA_MAP = {utils.NUM_LABELS: dataset}
    utils.MODEL_SAVE_PATH = str(ROOT / 'models' / f'{dataset}_rbljan_{args.variant}') + '/'
    utils.EXP_PERCENT = 0.1 if args.dataset == 'iscx' else 0.01

    import train
    train.EXP_PERCENT = utils.EXP_PERCENT
    train.EPOCHS = args.epochs + 1

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if args.variant == 'flow':
        train.train_RBLJAN_FLOW(is_save=True, is_load=False, is_shuffle=False)
    elif args.variant == 'no_gan':
        train.train_RBLJAN_no_GAN(is_save=True, is_load=False, is_shuffle=False)
    else:
        train.train_RBLJAN(is_save=True, model_type=args.variant)


if __name__ == '__main__':
    main()
