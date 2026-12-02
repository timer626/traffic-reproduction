"""Download and organize original USTC-TFC and ISCX-VPN data idempotently."""

import csv
import pickle
from pathlib import Path
import subprocess
from zipfile import ZipFile

import py7zr


ROOT = Path('/root/traffic-reproduction')
USTC_CLASSES = [
    'Cridex', 'Geodo', 'Htbot', 'Miuref', 'Neris', 'Nsis-ay', 'Shifu', 'Tinba', 'Virut', 'Zeus',
    'BitTorrent', 'FTP', 'Facetime', 'Gmail', 'MySQL', 'Outlook', 'Skype', 'WorldOfWarcraft', 'SMB', 'Weibo',
]
ISCX_GROUPS = {
    'Chat': ['aim_chat', 'facebook_chat', 'hangouts_chat', 'icq_chat', 'skype_chat'],
    'Email': ['email2'],
    'File': ['ftps', 'sftp', 'skype_files'],
    'P2P': ['bittorrent'],
    'Streaming': ['netflix', 'spotify', 'vimeo', 'youtube'],
    'VoIP': ['facebook_audio', 'hangouts_audio', 'skype_audio', 'voipbuster'],
}


def link(source, destination):
    if not destination.exists():
        destination.symlink_to(source)


def prepare_ustc():
    source_root = ROOT / 'data/USTC-TFC2016'
    if not source_root.exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/yungshenglu/USTC-TFC2016.git', str(source_root)], check=True)
    for group in ('Benign', 'Malware'):
        directory = source_root / group
        for archive in directory.glob('*.7z'):
            expected = directory / archive.stem
            if not expected.exists():
                with py7zr.SevenZipFile(archive, 'r') as z:
                    z.extractall(directory)
    target = ROOT / 'RBLJAN/data/USTC-TFC'
    for label in USTC_CLASSES:
        group = 'Malware' if (source_root / 'Malware' / f'{label}.pcap').exists() else 'Benign'
        directory = target / label
        directory.mkdir(parents=True, exist_ok=True)
        for source in (source_root / group).rglob(f'{label}*.pcap'):
            link(source, directory / source.name)
        print('USTC', label, 'ready', flush=True)


def prepare_iscx():
    archive = ROOT / 'data/ISCX-VPN/iscx-vpn.zip'
    raw = ROOT / 'data/ISCX-VPN/raw'
    if not raw.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            subprocess.run([
                'curl', '-L', '--fail', '--retry', '3',
                'https://www.kaggle.com/api/v1/datasets/download/mitu1957264/iscx-vpn?datasetVersionNumber=1',
                '-o', str(archive),
            ], check=True)
        with ZipFile(archive) as z:
            z.extractall(raw)
    target = ROOT / 'RBLJAN/data/ISCX-VPN'
    for label, prefixes in ISCX_GROUPS.items():
        directory = target / label
        directory.mkdir(parents=True, exist_ok=True)
        for source in raw.glob('*.pcap'):
            if any(source.name.startswith('vpn_' + prefix) for prefix in prefixes):
                link(source, directory / source.name)
        print('ISCX', label, 'ready', flush=True)


def prepare_ports():
    target = ROOT / 'RBLJAN/data/ports.pkl'
    if target.exists():
        return
    source = ROOT / 'RBLJAN/data/service-names-port-numbers.csv'
    if not source.exists():
        # Download the IANA registry required to build ports.pkl on a clean host.
        source.parent.mkdir(parents=True, exist_ok=True)
        temporary = source.with_suffix('.csv.tmp')
        subprocess.run([
            'curl', '-L', '--fail', '--retry', '3',
            'https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.csv',
            '-o', str(temporary),
        ], check=True)
        temporary.replace(source)
    ports = set()
    with source.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['Port Number'].isdigit():
                ports.add(int(row['Port Number']))
    with target.open('wb') as stream:
        pickle.dump(sorted(ports), stream)


def main():
    prepare_ustc()
    prepare_iscx()
    prepare_ports()


if __name__ == '__main__':
    main()
