"""Build flow-disjoint USTC-TFC inputs for MH-Net.

The original loader assumes many small PCAP files per class. USTC-TFC instead uses
large captures, so this adapter groups packets into bidirectional flows before
splitting train/test data and retains the 15 packets consumed by the model.
"""

import argparse
import pickle
from pathlib import Path

import dpkt
import numpy as np
from sklearn.model_selection import train_test_split

from config import Config


CLASSES = [
    'Cridex', 'Geodo', 'Htbot', 'Miuref', 'Neris', 'Nsis-ay', 'Shifu', 'Tinba', 'Virut', 'Zeus',
    'BitTorrent', 'FTP', 'Facetime', 'Gmail', 'MySQL', 'Outlook', 'Skype', 'WorldOfWarcraft', 'SMB', 'Weibo',
]
EXCLUDED_PORTS = {5353, 137, 138, 5355, 17500, 1900}


class USTCTFCConfig(Config):
    RAW_DATA_DIR = Path('/root/traffic-reproduction/RBLJAN/data/USTC-TFC')
    CLASSES = CLASSES
    DATA_DIR = Path('/root/traffic-reproduction/MH-Net/data/ustc-tfc')
    GRAPH_DIR = Path('/root/traffic-reproduction/MH-Net/graphs/ustc-tfc')
    CHECKPOINT_DIR = Path('/root/traffic-reproduction/MH-Net/checkpoints')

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
    MIX_MODEL_CHECKPOINT = str(CHECKPOINT_DIR / 'ustc_tfc_mhnet.pth')

    NUM_CLASSES = 20
    FLOW_PAD_TRUNC_LENGTH = 15
    BATCH_SIZE = 24
    GRADIENT_ACCUMULATION = 1
    MAX_EPOCH = 10
    NUM_WORKERS = 0
    DROPOUT = 0.0
    DOWNSTREAM_DROPOUT = 0.0
    WEIGHT_DECAY = 0


def packet_flow_key(ip, transport, pcap_path):
    first = (ip.src, transport.sport)
    second = (ip.dst, transport.dport)
    return tuple(sorted((first, second))) + (ip.p, str(pcap_path))


def convert_packet(ip, transport, known_ports):
    payload = bytes(transport.data)
    if len(ip) <= 50 or not payload:
        return None
    if transport.sport in EXCLUDED_PORTS or transport.dport in EXCLUDED_PORTS:
        return None
    if isinstance(transport, dpkt.tcp.TCP) and transport.flags & 0x03:
        return None

    ip.src = b'\x00' * len(ip.src)
    ip.dst = b'\x00' * len(ip.dst)
    ip.id = 0
    ip.off = 0
    ip.sum = 0
    transport.sum = 0
    if transport.sport not in known_ports:
        transport.sport = 0
    if transport.dport not in known_ports:
        transport.dport = 0
    if isinstance(transport, dpkt.tcp.TCP):
        transport.seq = 0
        transport.ack = 0

    header = list(bytes(ip)[:len(ip) - len(payload)])
    return header, list(payload)


def read_flows(label_dir, known_ports, with_metadata=False):
    flows = {}
    for pcap_path in sorted(label_dir.glob('*.pcap')):
        print(f'Reading {pcap_path}', flush=True)
        with pcap_path.open('rb') as stream:
            try:
                reader = dpkt.pcap.Reader(stream)
            except (ValueError, dpkt.dpkt.NeedData):
                continue
            data_link = reader.datalink()
            for _, frame in reader:
                try:
                    if data_link == dpkt.pcap.DLT_EN10MB:
                        ip = dpkt.ethernet.Ethernet(frame).data
                    elif data_link in (dpkt.pcap.DLT_RAW, 101, dpkt.pcap.DLT_IPV4):
                        # VPN captures use link type 101: raw IPv4 without an Ethernet header.
                        ip = dpkt.ip.IP(frame)
                    else:
                        continue
                    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                        continue
                    transport = ip.data
                    if not isinstance(transport, (dpkt.tcp.TCP, dpkt.udp.UDP)):
                        continue
                    key = packet_flow_key(ip, transport, pcap_path)
                    packet = convert_packet(ip, transport, known_ports)
                    if packet is not None:
                        flows.setdefault(key, []).append(packet)
                except (AttributeError, ValueError, dpkt.dpkt.Error):
                    continue
    return list(flows.items()) if with_metadata else list(flows.values())


def pad_truncate(flow, value_type, config):
    packet_length = config.BYTE_PAD_TRUNC_LENGTH if value_type == 'payload' else config.HEADER_BYTE_PAD_TRUNC_LENGTH
    flow = flow[:config.FLOW_PAD_TRUNC_LENGTH]
    padded = [packet[:packet_length] + [config.PAD_TRUNC_DIGIT] * max(0, packet_length - len(packet)) for packet in flow]
    padded.extend([[config.PAD_TRUNC_DIGIT] * packet_length] * (config.FLOW_PAD_TRUNC_LENGTH - len(padded)))
    return padded


def pad_flow(flow, config):
    header = [packet[0] for packet in flow]
    payload = [packet[1] for packet in flow]
    header = pad_truncate(header, 'header', config)
    payload = pad_truncate(payload, 'payload', config)
    return header, payload


def build_npz(config, exp_percent):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open('/root/traffic-reproduction/RBLJAN/data/ports.pkl', 'rb') as stream:
        known_ports = set(pickle.load(stream))

    train_header, train_payload, train_labels = [], [], []
    test_header, test_payload, test_labels = [], [], []
    for label, class_name in enumerate(config.CLASSES):
        flows = read_flows(config.RAW_DATA_DIR / class_name, known_ports)
        if 0 < exp_percent < 1:
            _, flows = train_test_split(flows, test_size=exp_percent, shuffle=True, random_state=41)
        # Split whole flows, not packets, so one flow cannot appear in both train and test.
        train_flows, test_flows = train_test_split(flows, test_size=0.1, shuffle=True, random_state=41)
        print(f'{class_name}: selected={len(flows)}, train={len(train_flows)}, test={len(test_flows)}', flush=True)

        for target_flows, header, payload, labels, target_label in (
            (train_flows, train_header, train_payload, train_labels, label),
            (test_flows, test_header, test_payload, test_labels, label),
        ):
            for flow in target_flows:
                padded_header, padded_payload = pad_flow(flow, config)
                header.append(padded_header)
                payload.append(padded_payload)
                labels.append(target_label)

    for path, data, labels in (
        (config.HEADER_TRAIN_DATA, train_header, train_labels),
        (config.TRAIN_DATA, train_payload, train_labels),
        (config.HEADER_TEST_DATA, test_header, test_labels),
        (config.TEST_DATA, test_payload, test_labels),
    ):
        np.savez_compressed(path, data=np.asarray(data), label=np.asarray(labels))
        print(f'Saved {path}: {len(labels)} flows', flush=True)


def save_graphs(header_path, payload_path, save_path):
    import dgl
    import torch
    from utils import construct_graph

    header_file = np.load(header_path, allow_pickle=True)
    payload_file = np.load(payload_path, allow_pickle=True)
    headers = header_file['data'].reshape(-1, 50)
    payloads = payload_file['data'].reshape(-1, 150)
    labels = header_file['label']
    graphs = []
    for index, (header, payload) in enumerate(zip(headers, payloads), 1):
        graphs.append(construct_graph(bytes=payload, header=header, w_size=5))
        if index % 5000 == 0:
            print(f'{save_path}: {index} graphs', flush=True)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(save_path, graphs, {'glabel': torch.LongTensor(labels)})
    print(f'Saved {save_path}: {len(graphs)} graphs, {len(labels)} flows', flush=True)


def build_graphs(config):
    import preprocess

    preprocess.config = config
    preprocess.train2bit(
        config.TRAIN_DATA, config.TEST_DATA, 'payload', 4,
        config.TRAIN_DATA_4bit, config.TEST_DATA_4bit,
    )
    preprocess.train2bit(
        config.HEADER_TRAIN_DATA, config.HEADER_TEST_DATA, 'header', 4,
        config.HEADER_TRAIN_DATA_4bit, config.HEADER_TEST_DATA_4bit,
    )
    save_graphs(config.HEADER_TRAIN_DATA, config.TRAIN_DATA, config.TRAIN_GRAPH_COMBINE)
    save_graphs(config.HEADER_TEST_DATA, config.TEST_DATA, config.TEST_GRAPH_COMBINE)
    save_graphs(config.HEADER_TRAIN_DATA_4bit, config.TRAIN_DATA_4bit, config.TRAIN_GRAPH_COMBINE_4bit)
    save_graphs(config.HEADER_TEST_DATA_4bit, config.TEST_DATA_4bit, config.TEST_GRAPH_COMBINE_4bit)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-percent', type=float, default=0.01)
    parser.add_argument('--graphs-only', action='store_true')
    parser.add_argument('--npz-only', action='store_true')
    args = parser.parse_args()
    config = USTCTFCConfig()
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.graphs_only:
        build_npz(config, args.exp_percent)
    if not args.npz_only:
        build_graphs(config)


if __name__ == '__main__':
    main()
