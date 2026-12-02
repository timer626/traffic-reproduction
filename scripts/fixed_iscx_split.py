"""Create and persist one flow-disjoint ISCX-VPN split for RBLJAN and MH-Net."""

import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from iscx_vpn import ISCXVPNConfig
from ustc_tfc import build_graphs, pad_flow, read_flows


MANIFEST_DIR = Path('/root/traffic-reproduction/splits/ISCX-VPN/fixed_split_10pct')
RBLJAN_ROOT = Path('/root/traffic-reproduction/RBLJAN/data/ISCX-VPN-fixed')


class ISCXVPNFixedConfig(ISCXVPNConfig):
    DATA_DIR = Path('/root/traffic-reproduction/MH-Net/data/iscx-vpn-fixed')
    GRAPH_DIR = Path('/root/traffic-reproduction/MH-Net/graphs/iscx-vpn-fixed')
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
    MIX_MODEL_CHECKPOINT = '/root/traffic-reproduction/MH-Net/checkpoints/iscx_vpn_fixed_mhnet.pth'


def flow_id(label, key):
    (src, sport), (dst, dport), protocol, pcap_path = key
    value = '|'.join((label, Path(pcap_path).name, src.hex(), str(sport), dst.hex(), str(dport), str(protocol)))
    return hashlib.sha256(value.encode()).hexdigest()


def rbljan_packet(packet):
    header, payload = packet
    header = header[:50] + [0] * max(0, 50 - len(header))
    return (header + payload)[:1500]


def manifest_record(label, key, flow):
    return {
        'flow_id': flow_id(label, key),
        'label': label,
        'source_pcap': Path(key[3]).name,
        'packet_count': len(flow),
    }


def save_npz(config, train_records, test_records):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, records in (('train', train_records), ('test', test_records)):
        headers, payloads, labels = [], [], []
        for label, _, flow in records:
            header, payload = pad_flow(flow, config)
            headers.append(header)
            payloads.append(payload)
            labels.append(config.CLASSES.index(label))
        np.savez_compressed(config.DATA_DIR / f'header_{split}.npz', data=np.asarray(headers), label=np.asarray(labels))
        np.savez_compressed(config.DATA_DIR / f'{split}.npz', data=np.asarray(payloads), label=np.asarray(labels))


def save_rbljan(train_records, test_records):
    for split, records in (('train', train_records), ('test', test_records)):
        packet_dir = RBLJAN_ROOT.parent / f'{RBLJAN_ROOT.name}_pkt' / split
        flow_dir = RBLJAN_ROOT.parent / f'{RBLJAN_ROOT.name}_flow' / split
        packet_dir.mkdir(parents=True, exist_ok=True)
        flow_dir.mkdir(parents=True, exist_ok=True)
        for label in ISCXVPNFixedConfig.CLASSES:
            packets = []
            flows = {}
            for record_label, key, flow in records:
                if record_label != label:
                    continue
                converted = [rbljan_packet(packet) for packet in flow]
                packets.extend(converted)
                flows[flow_id(label, key)] = converted[:10]
            if len(packets) > 200000:
                # Keep RBLJAN's original per-class cap deterministic across runs.
                random.seed(2022)
                packets = random.sample(packets, 200000)
            with (packet_dir / f'{label.lower()}.pkl').open('wb') as stream:
                pickle.dump(packets, stream)
            with (flow_dir / f'{label.lower()}.pkl').open('wb') as stream:
                pickle.dump(flows, stream)
            print(f'{split} {label}: packets={len(packets)}, flows={len(flows)}', flush=True)


def main():
    config = ISCXVPNFixedConfig()
    with open('/root/traffic-reproduction/RBLJAN/data/ports.pkl', 'rb') as stream:
        known_ports = set(pickle.load(stream))

    train_records, test_records = [], []
    for label in config.CLASSES:
        records = read_flows(config.RAW_DATA_DIR / label, known_ports, with_metadata=True)
        _, records = train_test_split(records, test_size=0.1, shuffle=True, random_state=41)
        train, test = train_test_split(records, test_size=0.1, shuffle=True, random_state=41)
        train_records.extend((label, key, flow) for key, flow in train)
        test_records.extend((label, key, flow) for key, flow in test)
        print(f'{label}: train={len(train)}, test={len(test)}', flush=True)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    for split, records in (('train', train_records), ('test', test_records)):
        manifest = [manifest_record(label, key, flow) for label, key, flow in records]
        manifest.sort(key=lambda record: record['flow_id'])
        (MANIFEST_DIR / f'{split}.json').write_text(json.dumps(manifest, indent=2))
    metadata = {
        'dataset': 'ISCX-VPN',
        'selection_percent': 0.1,
        'test_percent': 0.1,
        'random_state': 41,
        'split_unit': 'bidirectional_flow',
        'train_flows': len(train_records),
        'test_flows': len(test_records),
        'classes': config.CLASSES,
    }
    (MANIFEST_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    save_npz(config, train_records, test_records)
    save_rbljan(train_records, test_records)
    build_graphs(config)


if __name__ == '__main__':
    main()
