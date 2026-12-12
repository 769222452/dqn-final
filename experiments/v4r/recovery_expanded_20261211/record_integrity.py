"""Structural checks shared by offline branch readers. No simulation imports."""
from __future__ import annotations

import math


DECISION_KEYS = ('before', 't_end', 'x_end', 'status_reason', 'execution')
EXECUTION_KEYS = ('chosen_action', 'pool_key', 'truth_rollout', 'reward', 'done')
REFUSALS = {'CERTIFICATION_REJECTED', 'EXECUTION_REJECTED', 'AERODYNAMIC_MODEL_DOMAIN_EXIT'}
COMPLETIONS = {'COMPLETED_HIT', 'COMPLETED_MISS'}
STEP_S = 3
END_S = 1200


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _state(x):
    return isinstance(x, list) and bool(x) and all(map(number, x))


class Timeline:
    """Stream through a whole flight or one suffix without retaining raw steps."""

    def __init__(self, start, initial_x=None):
        if not number(start) or start % STEP_S or not 0 <= start < END_S:
            raise ValueError(f'Invalid initial decision time {start}')
        self.next_time, self.x = start, initial_x
        self.starts = set()
        self.refused = False
        self.reason = None

    @classmethod
    def from_header(cls, header, start, snapshot=None):
        if header.get('kind') != 'header' or header.get('schema') != 'plan-flight-evidence/1':
            raise ValueError('Invalid evidence header')
        initial = dict(header.get('initial_state', {}))
        attrs = initial.get('attributes', {})
        if attrs.get('t') != start or not number(attrs.get('t')) or not _state(attrs.get('x')):
            raise ValueError('Evidence initial time or state disagrees with the expected start')
        if snapshot is not None:
            initial.pop('evidence_stats', None)
            initial.pop('exception', None)
            if initial != snapshot:
                raise ValueError('Evidence initial state differs from frozen snapshot')
        return cls(start, attrs['x'])

    def observe(self, row):
        if row.get('kind') != 'decision' or any(k not in row for k in DECISION_KEYS):
            raise ValueError('Unexpected record or missing decision fields')
        before = row['before']
        if not isinstance(before, dict) or not isinstance(before.get('chain_state'), dict):
            raise ValueError('Missing decision state')
        t, end = before.get('t'), row['t_end']
        if not number(t) or not number(end) or t >= END_S:
            raise ValueError('Invalid decision timestamp')
        if t in self.starts:
            raise ValueError(f'duplicate decision time {t}')
        if self.refused or self.reason:
            raise ValueError(f'Decision after terminal record at {t}')
        if t != self.next_time:
            raise ValueError(f'timeline gap or overlap at {t}, expected {self.next_time}')
        x, after = before.get('x'), row['x_end']
        if (not _state(x) or not _state(after) or len(x) != len(after)
                or (self.x is not None and x != self.x)):
            raise ValueError(f'Missing or discontinuous decision state at {t}')
        execution = row['execution']
        if execution is None:
            if end != t or after != x or not row['status_reason']:
                raise ValueError(f'Invalid rejected decision at {t}')
            self.refused = True
        else:
            if end != t + STEP_S:
                raise ValueError(f'Expected one 3 s decision at {t}')
            if (not isinstance(execution, dict) or any(k not in execution for k in EXECUTION_KEYS)
                    or type(execution['chosen_action']) is not int
                    or not isinstance(execution['pool_key'], str) or not execution['pool_key']
                    or not isinstance(execution['truth_rollout'], dict) or not execution['truth_rollout']
                    or not number(execution['reward']) or type(execution['done']) is not bool):
                raise ValueError(f'Missing or invalid execution fields at {t}')
        self.next_time, self.x, self.reason = end, after, row['status_reason']
        self.starts.add(t)

    def finish(self, end, outcome=None):
        if not self.starts or not number(end) or self.next_time != end:
            raise ValueError('Missing decisions or final decision endpoint differs from terminal time')
        if outcome is None:
            return
        category = outcome.get('failure_category')
        if (outcome.get('t_end') != end or outcome.get('reason') != self.reason
                or type(outcome.get('hit')) is not bool
                or outcome['hit'] != (category == 'COMPLETED_HIT')
                or category not in COMPLETIONS | REFUSALS | {'PHYSICAL_CONSTRAINT_VIOLATION'}
                or (category in COMPLETIONS and (end != END_S or self.reason != 'END'))
                or (category in REFUSALS) != self.refused):
            raise ValueError('Evidence terminal category, time or hit contradicts decision timeline')
        stats = outcome.get('evidence_stats', {})
        for name, expected in [('attempted_steps', len(self.starts)),
                               ('committed_steps', len(self.starts) - int(self.refused))]:
            if type(stats.get(name)) is not int or stats[name] != expected:
                raise ValueError(f'Evidence {name} differs from decision timeline')


def check_snapshots(parent, times, starts):
    expected = sorted(set(times) & starts)
    if (set(parent['snapshots']) != {str(t) for t in expected}
            or parent.get('requested_times') != list(times)
            or parent.get('reached_times') != expected):
        raise ValueError(f'Parent snapshots differ from recorded decision times: expected {expected}')
    for t in expected:
        attrs = parent['snapshots'][str(t)]['flight']['attributes']
        if not number(attrs.get('t')) or attrs['t'] != t or attrs.get('done') is not False:
            raise ValueError(f'Snapshot time or terminal flag differs at {t}')


def check_case_files(folder, ranks):
    """Only registered checkpoint/rank names may occur, even for an interrupted attempt."""
    if not folder.is_dir():
        return
    allowed = {'parent_steps.jsonl.gz', 'parent.json', 'parent_reachability.json'}
    for t, count in ranks.items():
        allowed.update((f'screen_{t}.json', f'baseline_{t}.json', f'baseline_{t}_steps.jsonl.gz'))
        for rank in range(count):
            stem = f'pair_{t}_{rank:02d}'
            allowed.update((stem + '.json', stem + '_steps.jsonl.gz'))
    extra = sorted(p.name for p in folder.iterdir() if not p.is_file() or p.name not in allowed)
    if extra:
        raise ValueError(f'Orphan or unexpected case files in {folder.name}: {extra}')


def compare_rows(parent_rows, baseline_rows, checkpoint, parent_end, baseline_end,
                 parent_outcome=None, baseline_outcome=None):
    """Compare only recorded fields. Missing fields on both sides are still errors."""
    errors, first = [], None
    for name, rows, start, end, outcome in (
            ('parent', parent_rows, 0, parent_end, parent_outcome),
            ('baseline', baseline_rows, checkpoint, baseline_end, baseline_outcome)):
        try:
            timeline = Timeline(start)
            for row in rows:
                timeline.observe(row)
            timeline.finish(end, outcome)
        except ValueError as exc:
            errors.append(f'{name}: {exc}')
    tail = [r for r in parent_rows if isinstance(r.get('before'), dict)
            and number(r['before'].get('t')) and r['before']['t'] >= checkpoint]
    if len(tail) != len(baseline_rows):
        errors.append(f'Decision-count mismatch: parent {len(tail)} vs baseline {len(baseline_rows)}')
    for i, (left, right) in enumerate(zip(tail, baseline_rows)):
        changed = [key for key in DECISION_KEYS if key != 'execution' and left.get(key) != right.get(key)]
        a, b = left.get('execution'), right.get('execution')
        if isinstance(a, dict) and isinstance(b, dict):
            changed.extend('execution.'+k for k in EXECUTION_KEYS if a.get(k) != b.get(k))
        elif a is not b:
            changed.append('execution')
        if changed:
            if first is None:
                first = dict(index=i, time_s=left['before']['t'], fields=changed)
            errors.append(f'Decision {i} at {left["before"]["t"]}: {changed} differ')
    return dict(errors=errors, first_difference=first,
                compared_suffix_decisions=min(len(tail), len(baseline_rows)),
                parent_suffix_decisions=len(tail), baseline_decisions=len(baseline_rows))
