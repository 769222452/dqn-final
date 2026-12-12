"""Reconcile both replay attempts, bind every report, and seal a new delivery."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import verify_and_seal as v
else:
    import verify_and_seal as v

ROOT_NAMES = dict(p1="v4r_recovery_expanded_20261211", p2="v4r_recovery_rank_audit_20261211",
                  transition="v4r_transition_replay_20261212_v2",
                  initial_transition="v4r_transition_replay_20261211", initial_seal="v4r_delivery_20261211",
                  review="v4r_recovery_review_20261212")
ID = v.EXPERIMENT_ID
HALT_LOG_SHA256 = "adc1415a3e56f4125ee7081a36408e1282778167f25d42441b2bc6f3cffdcd59"
read = v.read_json


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def review_inputs(roots):
    P, R, T = roots["p1"], roots["p2"], roots["transition"]
    initial = roots["initial_transition"]
    for report in (roots["review"]/"RESULTS_ZH.md", R/"RANK_AUDIT_ZH.md", R/"screened_candidates.csv"):
        require(report.is_file() and report.stat().st_size > 0, f"Missing or empty report: {report}")
    p = read(P/'manifest.json')
    s, = [read(f) for f in P.glob('summary_*.json')]
    rank = read(R/'rank_analysis.json')
    audit = read(T/'audit.json')
    old, rev = [read(d/'manifest.json') for d in [initial, T]]
    require(v.last_jsonl(P/'operations.jsonl')['stage']=='COMPLETE' and not (P/'.certified_suffix_lock').exists(),'P1 active')
    require(v.sha256(P/'postprocess.jsonl') == HALT_LOG_SHA256, 'Original halt log changed')
    require(p['id']==s['experiment_id']==rank['experiment_id']==ID and p['final_test_opened'] is False, 'Run mismatch')
    require(s['stage']=='EXPANDED_PAIRS_RECORDED' and s['selected_cases']==s['parent_cases']==24 and
            s['completed_screens']==s['completed_baselines']==s['reached_states']==72 and
            s['expected_candidate_suffixes']==s['completed_candidate_suffixes']==rank['certified_candidates']==310
            and rank['status']=='COMPLETE' and not rank['unresolved_attempts'] and not rank['uncertified_retained'], 'Incomplete')
    require({k for k in set(rev)|set(old) if rev.get(k)!=old.get(k)}=={'schema','id','source','control_code'},'Changed control inputs')
    require(rev['source']['commit']=='830bbeaf8e63108cddaac6f479669347b47af960' and
            rev['parent_policy']['content_sha256']==p['parent_policy']['content_sha256'] and
            rev['final_test_opened'] is False and rev['id']==audit['experiment_id'] and
            rev['snapshot_time_s']==audit['snapshot_time_s']==87 and audit['status']=='VALID' and
            not audit['errors'] and audit['first_difference'] is None and
            audit['compared_suffix_decisions']==audit['parent_suffix_decisions']==audit['baseline_decisions']==371,'Transition audit')
    require(audit['files'], 'Missing transition file references')
    for f, rec in audit['files'].items():
        path = v.relative_file(T, f)
        require(path == Path(rec['path']) and v.sha256(path) == rec['sha256'], f)
    require(read(initial/'parent.json')['evidence_sha256']==v.sha256(initial/'parent_steps.jsonl.gz'),'First parent evidence')
    names={c['case']['case_id'] for c in p['selected']}
    timestamps={(i,t) for i in names for t in p['times']}
    require(len(timestamps)==72 and len(names)==24 and len(rank['per_state'])==72 and
            timestamps=={(x['case_id'],x['time_s']) for x in rank['per_state']},'States')
    files=v.make_inventory(dict(p1=P))
    check={f['path']:f['sha256'] for f in files}
    require(check['manifest.json']==rank['input_manifest_sha256'],'P2 manifest')
    evidence_paths={name for name in check if name.startswith('cases/') and not name.endswith('/parent_reachability.json')}|{'manifest.json'}
    require(evidence_paths==set(rank['input_file_sha256']),'P2 coverage')
    for name, digest in rank['input_file_sha256'].items():
        require(check[name]==digest,name)
    for cid in names:
        ref=f'cases/{cid}/'
        parent=read(P/ref/'parent.json')
        require(check[ref+'parent_reachability.json']==parent['reachability_sha256'],cid)
        require(check[ref+'parent_steps.jsonl.gz']==parent['evidence_sha256'],cid)
    seen=set()
    n=0
    for f in (P/'replay_audits').glob('*.json'):
        a=read(f)
        key=a['case_id'],a['snapshot_time_s']
        require(a['experiment_id']==ID and a['status']=='VALID' and not a['errors'] and a['terminal_equal']
                and a['first_difference'] is None and key not in seen and a['compared_suffix_decisions']==a['baseline_decisions'],str(key))
        for entry in a['files'].values():
            require(check[Path(entry['path']).relative_to(P).as_posix()]==entry['sha256'],str(key))
        seen.add(key)
        n+=a['compared_suffix_decisions']
    require(seen==timestamps,'Missing replay')
    rows=[{k:f[k] for k in ('bytes','path','sha256')} for f in files if f['path'].startswith(('cases/','replay_audits/','summary_')) or f['path']=='manifest.json']
    result=dict(experiment_id=ID,initial_postprocess='HALTED',initial_control=old['id'],initial_status=read(initial/'parent.json')['status'],
                replacement_control=rev['id'],replacement_audit_sha256=v.sha256(T/'audit.json'),initial_logs_preserved=True,
                validated_replays=len(seen),compared_decisions=n,transition_decisions=audit['compared_suffix_decisions'],
                verified_rank_inputs=len(evidence_paths),p1_evidence_count=len(rows),status='VERIFIED')
    previous = roots["review"]/"postprocess_recovery.json"
    if previous.exists():
        require(read(previous) == result, "Existing review disagrees with the evidence")
    return result


def check_and_inventory(roots, out):
    return v.prepare(roots, out, ID, lambda: review_inputs(roots))


def seal(roots, out, receipt_sha256):
    return v.seal_verified(out, roots, ID, receipt_sha256)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "seal", "check"))
    parser.add_argument("--base", type=Path, required=True, help="Directory containing all six source trees")
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    roots = {k: args.base.resolve()/name for k, name in ROOT_NAMES.items()}
    if args.action == "verify":
        digest = check_and_inventory(roots, args.delivery)
        print(json.dumps(dict(status="VERIFIED", receipt_sha256=digest)))
        return
    if args.action == "seal":
        if not args.receipt_sha256:
            parser.error("seal requires the receipt SHA-256 printed by verify")
        body = seal(roots, args.delivery, args.receipt_sha256)
    else:
        body = v.verify_sealed(args.delivery, roots, ID)
    print(json.dumps(dict(status="SEALED" if args.action == "seal" else "VERIFIED",
                          file_count=body["file_count"], total_bytes=body["total_bytes"],
                          sha256=v.sha256(args.delivery/v.MANIFEST))))


if __name__ == "__main__":
    main()
