"""Read-only, standard-library verification of this evidence directory."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        assert root in path.parents, relative
        assert path.is_file() and sha(path.read_bytes()) == digest, relative
    manifest = json.loads((root / 'cloud_manifest.json').read_text(encoding='utf-8'))
    count = 0
    raw_copies = 0
    for archive in manifest['archives']:
        path = root / 'archives' / archive['name']
        assert path.stat().st_size == archive['bytes']
        assert sha(path.read_bytes()) == archive['sha256']
        expected = {r['path']: r for r in manifest['files'] if r['archive'] == archive['name']}
        with zipfile.ZipFile(path) as z:
            assert len(z.namelist()) == len(set(z.namelist())) == len(expected)
            assert set(z.namelist()) == set(expected)
            for name, entry in expected.items():
                data = z.read(name)
                assert len(data) == entry['bytes'] and sha(data) == entry['sha256'], name
                copy = root / 'raw' / name
                if copy.exists():
                    assert copy.read_bytes() == data, 'Raw copy differs: ' + name
                    raw_copies += 1
                count += 1
    print(json.dumps({'status': 'VERIFIED', 'archives': len(manifest['archives']),
                      'archive_members': count, 'raw_copies': raw_copies}))

if __name__ == '__main__':
    main()
