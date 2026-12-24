"""Deterministic parent selection for return-guided curriculum rounds."""
import re


REJECT_LIMIT = 3
SPEC = dict(schema='adaptive17/return-lineage/1', reject_limit=REJECT_LIMIT,
            ledger_parent='previous candidate including every aggregate data receipt',
            collector='previous candidate except on rollback, then retained policy',
            weights_from='collector for both student heads',
            reset='acceptance clears the streak; a rollback round starts a new streak')


def parents(history, latest_sha, champion_sha):
    """Choose parents before collecting a round, using completed admissions only.

    A rejection on the first round after a reset counts as the first rejection
    of a fresh group. The previous candidate always carries the data ledger.
    """
    for value in (latest_sha, champion_sha):
        if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value):
            raise ValueError('invalid parent SHA')
    if not history and latest_sha != champion_sha:
        raise ValueError('expected the same initial model for both parents')
    rejected = 0
    for item in history:
        gate = item.get('gate') if isinstance(item, dict) else None
        if not isinstance(gate, dict) or type(gate.get('accepted')) is not bool:
            raise ValueError('missing completed admission')
        if 'reasons' in gate and (not isinstance(gate['reasons'], list)
                                  or gate['accepted'] != (not gate['reasons'])):
            raise ValueError('contradictory admission')
        if gate['accepted']:
            rejected = 0
        else:
            rejected = rejected % REJECT_LIMIT + 1
    if history and (history[-1].get('candidate', latest_sha) != latest_sha
                    or history[-1].get('champion_after', champion_sha) != champion_sha):
        raise ValueError('parent mismatch with previous decision')
    rollback = rejected == REJECT_LIMIT
    collector = champion_sha if rollback else latest_sha
    return dict(ledger_parent=latest_sha, collector=collector, weights_from=collector,
                rollback=rollback, rejected_before=rejected)
