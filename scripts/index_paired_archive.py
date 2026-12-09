"""Export compressed-file digests and endpoint records. Run alongside an existing evidence archive."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def receipt(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
        source.seek(0)
        with gzip.GzipFile(fileobj=source) as stream:
            first = stream.readline()
            last = b''
            for block in iter(lambda: stream.read(1 << 20), b''):
                data = last + block
                # Keep the last (possibly partial) record, including an optional final newline.
                last = data[data.rfind(b'\n', 0, -1) + 1:]
    header, outcome = json.loads(first), json.loads(last)
    if header.get('kind') != 'header' or outcome.get('kind') != 'outcome':
        raise ValueError(f"missing archive endpoints: {path}")
    return dict(method=path.parent.name, case_id=path.name.removesuffix('.jsonl.gz'),
                sha256=digest.hexdigest(), header=header, outcome=outcome)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    files = sorted(args.evidence.glob('*/*.jsonl.gz'))
    if not files:
        parser.error('no archived flight files')
    for file in files:
        print(json.dumps(receipt(file), separators=(',', ':'), allow_nan=False))
