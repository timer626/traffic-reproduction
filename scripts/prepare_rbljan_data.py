"""Create packet and flow pickles with RBLJAN's original preprocessing."""

import argparse
import os
from pathlib import Path
import sys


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
    args = parser.parse_args()
    dataset, classes = DATASETS[args.dataset]
    os.chdir(ROOT / 'RBLJAN')
    sys.path.insert(0, str(ROOT / 'RBLJAN'))

    import utils
    utils.CLASSES = classes
    utils.LABELS = {label: index for index, label in enumerate(classes)}
    utils.NUM_LABELS = len(classes)
    utils.DATA_MAP = {utils.NUM_LABELS: dataset}

    from data_preprocessing import PCAP_DPKT
    from utils import PKT_MAX_LEN
    source = ['./data/' + dataset + '/']
    packets = PCAP_DPKT(source, './data/' + dataset + '_pkt/', byte_len=PKT_MAX_LEN)
    packets.get_idx_saved()
    flows = PCAP_DPKT(source, './data/' + dataset + '_flow/', byte_len=PKT_MAX_LEN)
    flows.get_flows()


if __name__ == '__main__':
    main()
