"""Resume the frozen 24-case diagnostic without retrying partial flights."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from driver import _open

MIN_FREE_BYTES = 3 * 1024**3
MAX_BYTES_PER_CASE = 512 * 1024**2
DRIVER = Path(__file__).with_name('driver.py')
REPO_ROOT = Path(__file__).resolve().parents[3]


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


def _stage(out: Path, name: str, case_id: str | None = None,
           max_new: int | None = None) -> dict:
    """Run each frozen driver stage in a fresh process.

    Constructing the certified flight sets CF_RUNTIME and process-local model
    caches. A later identity check in that same process would observe a changed
    environment. Process isolation preserves the scientific driver and resume
    checks without changing any flight settings.
    """
    command = [sys.executable, '-B', str(DRIVER), '--out', str(out), name]
    if case_id is not None:
        command.extend(('--case-id', case_id))
    if max_new is not None:
        command.extend(('--max-new', str(max_new)))
    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True,
                               text=True, encoding='utf-8', errors='replace')
    if completed.returncode:
        raise RuntimeError(f'{name} driver exited {completed.returncode}: '
                           f'{completed.stderr}\n{completed.stdout}')
    lines = completed.stdout.strip().splitlines()
    if not lines:
        raise ValueError(f'{name} driver returned no result')
    result = json.loads(lines[-1])
    if case_id is not None and (result.get('stage') != name or result.get('case_id') != case_id):
        raise ValueError(f'{name} driver returned a different case or stage')
    return result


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
            result = _stage(out, 'parent', case_id)
            parent_record = json.loads((out / 'cases' / case_id / 'parent.json').read_text(encoding='utf-8'))
            _stamp(out, stage='PARENT', case_id=case_id,
                   reached_times=result['reached'], hit=parent_record['parent']['hit'])
            _stage(out, 'screen', case_id)
            _stamp(out, stage='SCREEN', case_id=case_id,
                   checkpoints=len(result['reached']))
            _space(out)
            launched = _stage(out, 'pair', case_id, max_new=21)['new_certified_suffixes']
            _stamp(out, stage='PAIR', case_id=case_id,
                   new_certified_suffixes=launched,
                   free_bytes=shutil.disk_usage(out).free)
        except Exception as exc:
            _stamp(out, stage='STOPPED', case_id=case_id,
                   error_type=type(exc).__name__, error=str(exc),
                   traceback=traceback.format_exc())
            return 1
    try:
        result = _stage(out, 'summary')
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
