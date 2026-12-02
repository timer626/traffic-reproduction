"""Configure the flow-disjoint MH-Net adapter for the six ISCX-VPN classes."""

import argparse
from pathlib import Path

from ustc_tfc import USTCTFCConfig, build_graphs, build_npz


class ISCXVPNConfig(USTCTFCConfig):
    RAW_DATA_DIR = Path('/root/traffic-reproduction/RBLJAN/data/ISCX-VPN')
    CLASSES = ['Chat', 'Email', 'File', 'P2P', 'Streaming', 'VoIP']
    DATA_DIR = Path('/root/traffic-reproduction/MH-Net/data/iscx-vpn')
    GRAPH_DIR = Path('/root/traffic-reproduction/MH-Net/graphs/iscx-vpn')
    TRAIN_DATA = str(DATA_DIR / 'train.npz')
    HEADER_TRAIN_DATA = str(DATA_DIR / 'header_train.npz')
    TEST_DATA = str(DATA_DIR / 'test.npz')
    HEADER_TEST_DATA = str(DATA_DIR / 'header_test.npz')
    TRAIN_DATA_4bit = str(DATA_DIR / 'train_4bit.npz')
    HEADER_TRAIN_DATA_4bit = str(DATA_DIR / 'header_train_4bit.npz')
    TEST_DATA_4bit = str(DATA_DIR / 'test_4bit.npz')
    HEADER_TEST_DATA_4bit = str(DATA_DIR / 'header_test_4bit.npz')
    TRAIN_GRAPH_COMBINE = str(GRAPH_DIR / 'train_graph.dgl')
    TEST_GRAPH_COMBINE = str(GRAPH_DIR / 'test_graph.dgl')
    TRAIN_GRAPH_COMBINE_4bit = str(GRAPH_DIR / 'train_graph_4bit.dgl')
    TEST_GRAPH_COMBINE_4bit = str(GRAPH_DIR / 'test_graph_4bit.dgl')
    MIX_MODEL_CHECKPOINT = '/root/traffic-reproduction/MH-Net/checkpoints/iscx_vpn_mhnet.pth'
    NUM_CLASSES = 6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-percent', type=float, default=1.0)
    parser.add_argument('--graphs-only', action='store_true')
    parser.add_argument('--npz-only', action='store_true')
    args = parser.parse_args()
    config = ISCXVPNConfig()
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.graphs_only:
        build_npz(config, args.exp_percent)
    if not args.npz_only:
        build_graphs(config)


if __name__ == '__main__':
    main()
