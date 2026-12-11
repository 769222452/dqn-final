"""Resume the frozen 24-case diagnostic without retrying partial flights."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from driver import _open, parent, pair, screen, summarize

MIN_FREE_BYTES = 3 * 1024**3
MAX_BYTES_PER_CASE = 512 * 1024**2


def _stamp(out: Path, **event: object) -> None:
    row = dict(utc=datetime.now(timezone.utc).isoformat(), **event)
    with (out / 'operations.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(row, ensure_ascii=False), flush=True)


def _space(out: Path) -> None:
    free = shutil.disk_usage(out).free
    if free < MIN_FREE_BYTES + MAX_BYTES_PER_CASE:
        raise OSError(f'Insufficient free disk for next case: {free} bytes')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    _, manifest, _ = _open(out)
    if len(manifest['selected']) != 24 or manifest['certified_suffix_budget'] != 504:
        raise ValueError('Expanded protocol size differs from the frozen manifest')
    _stamp(out, stage='START', experiment_id=manifest['id'], selected=24)
    for selected in manifest['selected']:
        case_id = selected['case']['case_id']
        try:
            _space(out)
            result = parent(out, case_id)
            _stamp(out, stage='PARENT', case_id=case_id,
                   reached_times=result['reached_times'], hit=result['parent']['hit'])
            screen(out, case_id)
            _stamp(out, stage='SCREEN', case_id=case_id,
                   checkpoints=len(result['reached_times']))
            _space(out)
            launched = pair(out, case_id, max_new=21)
            _stamp(out, stage='PAIR', case_id=case_id,
                   new_certified_suffixes=launched,
                   free_bytes=shutil.disk_usage(out).free)
        except Exception as exc:
            _stamp(out, stage='STOPPED', case_id=case_id,
                   error_type=type(exc).__name__, error=str(exc),
                   traceback=traceback.format_exc())
            return 1
    try:
        result = summarize(out)
    except Exception as exc:
        _stamp(out, stage='STOPPED', error_type=type(exc).__name__,
               error=str(exc), traceback=traceback.format_exc())
        return 1
    _stamp(out, stage='SUMMARIZED', summary_stage=result['stage'],
           parent_cases=result['parent_cases'],
           suffixes_used=result['certified_suffixes_used'],
           candidates=result['completed_candidate_suffixes'],
           distinct_rescued_cases=result['distinct_rescued_cases'])
    return 0 if result['stage'] == 'EXPANDED_PAIRS_RECORDED' else 2


if __name__ == '__main__':
    sys.exit(main())
