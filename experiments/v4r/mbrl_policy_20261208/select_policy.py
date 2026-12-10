"""Pre-registered policy selection: the dev winner flies the independent test.

Rule, fixed before the loop runs: among v1/v2/v3 the policy with the most dev
hits is selected; ties go to the later round. Dev is 68000..68015 only.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'src'))
from audit_learned_drag import audit_files, load
from target_rl import config
from target_rl.plan_identity import file_sha256
from target_rl.v4r.paired_identity import verify_development_split, verify_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dev', type=Path)
    parser.add_argument('out_json', type=Path)
    parser.add_argument('out_path', type=Path)
    parser.add_argument('policies', nargs=3)
    args = parser.parse_args()
    dev, out_json, out_path = (p.resolve() for p in (args.dev, args.out_json, args.out_path))
    order = ('mbrl_v1', 'mbrl_v2', 'mbrl_v3')
    paths = dict(zip(order, (str(Path(p).resolve()) for p in args.policies)))
    manifest, opened, flights, result_path = (dev/name for name in
                                            ('manifest.json', 'opened.json', 'flights.jsonl', 'result.json'))
    try:
        # The driver pins its repository cwd at import time. Resolve caller paths first.
        from v4r_learned_drag import cases_for
        result_sha256 = file_sha256(result_path)
        result = load(result_path)
        if 'manifest_sha256' not in result['opened']:
            raise ValueError('selection requires a development manifest bound at opening')
        verify_development_split(result, manifest, expected_cfg=config.load(),
                                 expected_cases=cases_for(68000, 68015, allow_configured=True),
                                 expected_root=ROOT, require_manifest=True)
        identities = verify_selection(result, {name: Path(p).resolve() for name, p in paths.items()})
        audit = audit_files(manifest, opened, flights, result_path)
        if audit['status'] != 'VALID':
            raise ValueError('\n'.join(audit['errors']))
        if audit['inputs_sha256']['result'] != result_sha256:
            raise ValueError('development result changed during selection verification')
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    methods = audit['summary']['methods']
    best = max(order, key=lambda m: (methods[m]['hits'], order.index(m)))
    row = dict(selected=best, selected_model=identities[best], dev_result_sha256=result_sha256,
               dev_manifest_file_sha256=audit['inputs_sha256']['manifest'],
               dev_flights_sha256=audit['inputs_sha256']['flights'],
               dev_hits=methods[best]['hits'], dev_hit_rate=methods[best]['hit_rate'],
               all_dev_hits={m: methods[m]['hits'] for m in order},
               all_dev_hit_rate={m: methods[m]['hit_rate'] for m in order})
    out_json.write_text(json.dumps(row, indent=1), encoding='utf-8')
    out_path.write_text(paths[best]+'\n', encoding='utf-8')
    print('SELECTED', best, methods[best]['hits'], 'hits, rate', methods[best]['hit_rate'], flush=True)


if __name__ == '__main__':
    main()
