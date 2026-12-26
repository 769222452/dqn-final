"""Paired outcomes and retention diagnostics. Does not train or rank new models."""
import sys
import json
from pathlib import Path
from collections import Counter
from .diagnose import read, write, check


def used(t, i=0):
    """Only descriptive for terminal hits. Never exposed at decision time."""
    return max(abs(t['dD_km'][i]) / 5., abs(t['dV_mps'][i]) / 25.)


def panel(r):
    # The first collector IS the champion, so no duplicate trajectory was needed.
    paired = {t['case_id']: t for t in r['train']}
    first_round = r['round']=='r01'
    check(len(paired)==len(r['train'])==(0 if first_round else 320), 'champion panel')
    for s in r['samples']:
        trials = s['trials']
        b = trials[0]
        champion = b if first_round else paired[b['case_id']]
        check(all(b[k]==champion[k] for k in ('level','seed','scenario_id','target_range_km','target_speed_mps'))
              and all(b[k][0]==champion[k][0 if first_round else 1] for k in ('G','hit','dD_km','dV_mps'))
              and b['hit'][0]==s['ref'], 'anchor identity')
        good = [t for t in trials if t['hit']==[False,True]]
        delays = [t['action'][1]-s['decision']['t'] for t in good]
        check(all(dt>=0 for dt in delays), 'impossible rescue')
        yield dict(round=r['round'], case=b['case_id'], seed=b['seed'], group=s['group'],
                   time_s=s['decision']['t'], target_km=b['target_range_km'], target_mps=b['target_speed_mps'],
                   retained_hit=champion['hit'][0], collector_hit=s['ref'], measured=len(trials),
                   retained_u=used(champion), collector_u=used(b), rescued_branches=len(good),
                   lost_branches=sum(t['hit']==[True,False] for t in trials),
                   min_first_request_delay_s=min(delays, default=None),
                   new_vs_retained=bool(good) and not champion['hit'][0],
                   restore_vs_retained=bool(good) and champion['hit'][0],
                   only_delayed=bool(good) and min(delays)>=48)


def stratify(name, pairs):
    for j in range(5):
        hits = [t for t in pairs if t['hit'][0] and min(int(used(t)*5),4)==j]
        yield dict(panel=name,lower=j/5,upper=(j+1)/5,baseline_hits=len(hits),
                   state_changes=sum(t['state'][0]>0 for t in hits),
                   losses=sum(not t['hit'][1] for t in hits))


def anchor_sensitivity(r):
    """Rank fit successes using ONLY the retained actor; score the collector afterwards."""
    if not r['train']:
        return
    ranked=sorted((x for x in r['train'] if x['hit'][0]),key=lambda x:(-used(x),x['case_id']))
    chosen={s['case']['case_id'] for s in r['samples'] if s['ref']}
    for j,t in enumerate(ranked):
        yield dict(round=r['round'],rank=j+1,case=t['case_id'],u=used(t),
                   sampled_as_success=t['case_id'] in chosen,lost_by_collector=not t['hit'][1])


def main(src, dest):
    rr = read(src/'audit_576.json.gz')['rounds']
    samples = [x for r in rr for x in panel(r)]
    check(len(set(x['seed'] for x in samples))==len(samples)==48,'dependent reference cases')
    bands = []
    stats = {}
    for key in ('train','screen','admission'):
        vals = [p for r in rr for p in r[key]]
        check(len({x['seed'] for x in vals})==len(vals), 'duplicate scenario')
        stats[key] = dict(n=len(vals),rewards_changed=sum(t['G'][0]!=t['G'][1] for t in vals),
                          both_hit=sum(all(t['hit']) for t in vals),
                          both_miss=sum(not any(t['hit']) for t in vals),
                          gained=sum(t['hit']==[False,True] for t in vals),
                          lost=sum(t['hit']==[True,False] for t in vals))
        bands.extend(stratify(key, vals))
    bands.extend(stratify('training_probes',[s['trials'][0] for r in rr for s in r['samples']]))
    stats['reference_panel']={k:sum(int(x[k]) for x in samples) for k in
        ('measured','rescued_branches','lost_branches','new_vs_retained','restore_vs_retained','only_delayed')}
    stats['delay_counts_s']=dict(Counter(t['action'][1]-s['decision']['t'] for r in rr for s in r['samples']
                                         for t in s['trials'] if t['hit']==[False,True]))
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'paired_anchors.csv',samples)
    write(dest/'anchor_rank.csv',[x for r in rr for x in anchor_sensitivity(r)])
    write(dest/'margin_bands.csv',bands)
    print(stats)
    (dest/'outcomes.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main(*(Path(v) for v in sys.argv[1:]))
