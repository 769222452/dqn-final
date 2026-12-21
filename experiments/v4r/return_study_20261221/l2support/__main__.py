"""Reproduce the complete retrospective audit and its sealed prospective panels."""
import argparse
from pathlib import Path
import run  # bind the independent driver to the pinned solver before NumPy import
from .audit import audit, ok
from .design import scopes, seal
from .review import review, supplemental, load_panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ops', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows, fields = audit(args.ops, args.out)
    print('Audited', len(rows), 'flights and', len(fields), 'fields', flush=True)
    targets, design, locked = seal(scopes(rows), args.out)
    cases = load_panels(args.out/'panels')
    print('Verified panels', {k:len(v) for k,v in cases.items()}, locked['targets'], flush=True)
    result, _ = review(rows, targets, design, args.out)
    supplemental(rows, targets, args.out)
    print('Complete. Retrospective warnings:',result['screens_failed'])
    ok(not result['screens_failed'], 'withhold promotion, do not redraw')


if __name__ == '__main__':
    main()
