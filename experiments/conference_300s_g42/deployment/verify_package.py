"""Verify a source package before extraction and again before each allocation."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--source', type=Path)
    a = p.parse_args()
    m = json.loads(a.manifest.read_text(encoding='utf-8'))
    if m['schema'] != 'conference-retrain-package/1':
        raise RuntimeError('Unknown source identity schema')
    if a.archive.stat().st_size != m['archive_bytes'] or digest(a.archive) != m['archive_sha256']:
        raise RuntimeError('Source archive differs from frozen manifest')
    for name in m['files_sha256']:
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:
            raise RuntimeError('Unsafe package path')
    if a.source is not None:
        root = a.source.resolve()
        for name, expected in m['files_sha256'].items():
            path = root / name
            path.resolve().relative_to(root)
            if not path.is_file() or path.is_symlink() or digest(path) != expected:
                raise RuntimeError('Extracted source mismatch: ' + name)
        if digest(root / m['protocol_path']) != m['protocol_sha256']:
            raise RuntimeError('Protocol hash differs')
        if digest(root / m['scenarios_path']) != m['scenarios_sha256']:
            raise RuntimeError('Scenario hash differs')
    print(json.dumps({'source_commit': m['source_commit'], 'source_tree': m['source_tree'],
                      'files': len(m['files_sha256']), 'source_verified': a.source is not None}, sort_keys=True))


if __name__ == '__main__':
    main()
