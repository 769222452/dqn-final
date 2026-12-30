"""Reconcile the original 463/530 rows to sealed simulator endpoints using only Python's standard library.

This is a read-only verification. It never queries a controller. Legacy labels
only determine the original denominator. A refly with independent start does
not make the original 166 training tasks out of sample.
"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import json

from independent44 import HERE, require, digest, load, sha, seal, candidates, evidence

REPEAT = 'refly_confirm_fit_wins'
LOCK = '282479426ace30845b66754eb05f0fe6599ab2e38f2faf6f5419dea41cdb505a'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))


def unique(data, keys):
    m = {tuple(r[k] for k in keys): r for r in data}
    require(0 < len(data) == len(m), 'missing or duplicated row')
    return m


def original(path):
    require(sha(path.read_bytes()) == LOCK, 'wrong source')
    data = [r for r in rows(path) if r['split'] == 'fit']
    unique(data, ('seed',))
    require(Counter(r['S_hit'] + r['T_hit'] for r in data) ==
            {'10': 463, '01': 530, '00': 2713, '11': 8134}, 'historical denominator')
    return {r['seed']: r for r in data if r['S_hit'] != r['T_hit']}


def match_task(r, x):
    require(all(r[k] == x[k] for k in ('task', 'seed', 'tile', 'split')) and
            x['split'] == 'fit' and x['task'] == 'cv17_fit_' + x['seed'] + '_0' and
            all(float(r[k]) == x[k] for k in ('target_range_km', 'target_speed_mps')),
            'different historical task')


def summarize(entries):
    n = len(entries)
    require(n > 0 and len({x['seed'] for x in entries}) == n, 'duplicate or empty group')
    require(all(type(r[q]) is int and r[q] in (0,1) for r in entries for q in 'ITJ'), 'hit flags')
    out = dict(n=n, historical_uncovered=sum(not r['J'] for r in entries))
    for m in 'ITJ':
        out['current_' + m] = sum(r[m] for r in entries)
    for s in ('00', '01', '10', '11'):
        sel = [r for r in entries if str(r['I']) + str(r['T']) == s]
        out['pair_' + s] = len(sel)
        out['J_in_' + s] = sum(r['J'] for r in sel)
    require(sum(out['pair_' + s] for s in ('00','01','10','11')) == n and
            out['current_J'] == n - out['historical_uncovered'], 'inconsistent hit counts')
    return out


def reconcile(vault, old):
    root = HERE / 'reports' / 'win_sets39_full'
    ix = load(HERE / 'cohorts/index.json')
    require(ix['source'] == LOCK and ix['entry'] == sha((HERE / 'population.py').read_bytes()), 'cohort identity')
    model = load(HERE / 'freeze/confirm.json')
    frozen = digest(model)
    rid, refly, rr = seal(REPEAT)
    require(refly['candidate'] == frozen and refly['source'] == LOCK and
            refly['selected'] == model['policy_sha'], 'refly identity')
    repeated = {r['seed']: r for r in refly['tasks']}
    require(len(repeated) == len(refly['tasks']) == 166 and set(rr) ==
            {s + '_J' for s in repeated} and set(refly['groups']) == set(repeated), 'fitted denominator')
    detail = {s: r for (s,), r in unique(rows(root / 'reconciled.csv'), ('seed',)).items()}
    require(detail.keys() == old.keys(), 'selected subset')
    done = {}
    tally = Counter()
    for key in ('archive', 'historical', 'rescue_fit'):
        uid, manifest, rec = seal(key)
        tasks, binding = manifest['tasks'], manifest['binding']
        require(digest(tasks) == ix['files'][key]['sha'] and binding == model['binding'] and
                tasks == load(HERE / 'cohorts' / (key + '.json')), 'unregistered cohort')
        if key == 'archive':
            jid, jrec, _, jf = candidates('confirm', key, uid, tasks, binding)
            require(jf == frozen, 'archive model')
            status = 'reflown'
        else:
            require(refly['baseline'][key] == model['training'][key] == uid, 'fit inputs')
            jid, jrec = rid, rr
            status = 'fitted_full'
        for x in tasks:
            seed = x['seed']
            if seed not in old:
                continue
            hist = old[seed]
            match_task(hist, x)
            pair = hist['S_hit'] + hist['T_hit']
            if key != 'archive':
                require(repeated[seed] == x and refly['groups'][seed] == key, 'overlap mismatch')
            require(seed not in done, 'duplicate selection')
            tally[key, pair] += 1
            row = detail[seed]
            require(row['original'] == pair and row['status'] == status and row['cohort'] == key and
                    row['old_S_hit'] + row['old_T_hit'] == pair, 'mislabelled cohort')
            values = dict(seed=seed, original=pair, status=status)
            refs = []
            for role in 'ITJ':
                index, receipts, which = (jid, jrec, frozen) if role == 'J' else (uid, rec, None)
                task, obs, metrics = evidence(vault, index, receipts[seed + '_' + role], role, x, binding, which)
                refs.append((task, obs))
                require(all(row[role + '_' + k] == str(v) for k, v in metrics.items()), 'outcome mismatch')
                values[role] = metrics['hit']
            require(refs[0] == refs[1] == refs[2], 'not the same task/observation')
            done[seed] = values
    require(old.keys() == done.keys() and tally == {('archive','10'):463, ('archive','01'):364,
            ('historical','01'):10, ('rescue_fit','01'):156}, 'missing history')
    missing = {s for s, v in done.items() if not v['J']}
    if missing or (root / 'uncovered.csv').exists():
        missed = rows(root / 'uncovered.csv')
        require(len(missing) == len(missed) and missing == {r['seed'] for r in missed} and
                all(detail[r['seed']] == r for r in missed), 'unreported miss')
    counts = unique(rows(root / 'counts.csv'), ('original', 'status'))
    out = {}
    for pair in ('10','01'):
        for role in ('all','reflown','fitted_full'):
            z = [v for v in done.values() if v['original'] == pair and role in ('all', v['status'])]
            if not z:
                continue
            computed = summarize(z)
            require(all(counts[pair,role][k] == str(v) for k,v in computed.items()), 'count drift')
            out[pair + '_' + role] = computed
    require(len(counts) == len(out), 'extra groups')
    return dict(source=LOCK, model=model['policy_sha'], n=len(done), groups=out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('vault', type=Path)
    p.add_argument('history', type=Path)
    a = p.parse_args()
    print(json.dumps(reconcile(a.vault, original(a.history)), sort_keys=True))
