"""Run small real compatibility checks for both Docker images."""

import argparse
from pathlib import Path
import sys


def check_rbljan():
    sys.path.insert(0, '/root/traffic-reproduction/RBLJAN')
    import torch
    from utils import FocalLoss

    assert torch.cuda.is_available()
    out = torch.randn(8, 20, device='cuda')
    labels = torch.arange(8, device='cuda') % 20
    value = FocalLoss(num_labels=20)(out, labels)
    assert torch.isfinite(value)
    print('RBLJAN_GPU_SMOKE_OK', float(value))


def check_mhnet():
    sys.path.insert(0, '/root/traffic-reproduction/MH-Net')
    import dgl
    import torch

    assert torch.cuda.is_available()
    graph = dgl.graph(([0, 1], [1, 0])).to(torch.device('cuda:0'))
    assert graph.device.type == 'cuda'
    print('MHNET_GPU_SMOKE_OK', graph.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=('rbljan', 'mhnet'), required=True)
    args = parser.parse_args()
    if args.method == 'rbljan':
        check_rbljan()
    else:
        check_mhnet()


if __name__ == '__main__':
    main()
