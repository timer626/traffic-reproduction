"""Collect RBLJAN and MH-Net experiment logs into one metrics CSV."""

import csv
import re
from pathlib import Path


ROOT = Path('/root/traffic-reproduction')
FIELDS = ['dataset', 'method', 'variant', 'epoch', 'evaluation', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'log_path']


def row(dataset, variant, epoch, evaluation, values, path):
    return {
        'dataset': dataset,
        'method': 'RBLJAN' if variant != 'mhnet' else 'MH-Net',
        'variant': variant,
        'epoch': epoch,
        'evaluation': evaluation,
        'accuracy': values[0],
        'macro_precision': values[1],
        'macro_recall': values[2],
        'macro_f1': values[3],
        'log_path': str(path),
    }


def parse_rbljan(path, dataset, variant):
    text = path.read_text()
    parts = re.split(r'epoch: (\d+) start to train', text)
    results = []
    for index in range(1, len(parts), 2):
        epoch = int(parts[index])
        block = parts[index + 1]
        if variant in ('cnn', 'rnn', 'mlp'):
            summary = re.search(
                r'D test accuracy: ([0-9.]+).*?D test macro-precision: ([0-9.]+).*?D test macro-recall: ([0-9.]+).*?D test f1-score: ([0-9.]+)',
                block, re.S,
            )
            if not summary:
                continue
            combined = tuple(float(summary.group(i)) for i in range(1, 5))
            results.append((epoch, combined, block))
        else:
            summary = re.search(
                r'test accuracy: ([0-9.]+), best test accuracy: .*?test macro-precision: ([0-9.]+).*?test macro-recall: ([0-9.]+).*?test f1-score: ([0-9.]+)',
                block, re.S,
            )
            if summary:
                results.append((epoch, tuple(float(summary.group(i)) for i in range(1, 5)), block))
    if not results:
        return []
    epoch, combined, block = max(results, key=lambda item: item[1][3])
    rows = []
    if variant in ('cnn', 'rnn', 'mlp'):
        accuracies = re.findall(r'\n\s+accuracy\s+([0-9.]+)', block)
        macro = re.findall(r'\n\s+macro avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)', block)
        rows.append(row(dataset, variant, epoch, 'combined', combined, path))
        if accuracies and macro:
            rows.append(row(dataset, variant, epoch, 'real', (accuracies[0], *macro[0]), path))
        if len(accuracies) > 1 and len(macro) > 1:
            rows.append(row(dataset, variant, epoch, 'adversarial', (accuracies[1], *macro[1]), path))
    else:
        rows.append(row(dataset, variant, epoch, 'test', combined, path))
    return rows


def parse_mhnet(path, dataset):
    text = path.read_text()
    accuracies = re.findall(r'\n\s+accuracy\s+([0-9.]+)', text)
    macro = re.findall(r'\n\s+macro avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)', text)
    if len(accuracies) < 2 or len(macro) < 2:
        return []
    return [
        row(dataset, 'mhnet', 10, 'flow', (accuracies[-2], *macro[-2]), path),
        row(dataset, 'mhnet', 10, 'packet', (accuracies[-1], *macro[-1]), path),
    ]


def main():
    rows = []
    for path in sorted((ROOT / 'logs').glob('*.log')):
        match = re.match(r'(ustc|iscx)_rbljan_(cnn|rnn|mlp|no_gan|flow)\.log$', path.name)
        if match:
            rows.extend(parse_rbljan(path, *match.groups()))
            continue
        match = re.match(r'(ustc|iscx)_mhnet\.log$', path.name)
        if match:
            rows.extend(parse_mhnet(path, match.group(1)))
    output_dir = ROOT / 'results'
    output_dir.mkdir(exist_ok=True)
    with (output_dir / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / 'metrics_no_log_path.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[field for field in FIELDS if field != 'log_path'])
        writer.writeheader()
        writer.writerows({field: row[field] for field in FIELDS if field != 'log_path'} for row in rows)
    print(f'Wrote {len(rows)} rows to {output_dir / "metrics.csv"}')


if __name__ == '__main__':
    main()
