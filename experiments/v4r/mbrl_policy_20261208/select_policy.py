"""Pre-registered policy selection: the dev winner flies the independent test.

Rule, fixed before the loop runs: among v1/v2/v3 the policy with the most dev
hits is selected; ties go to the later round. Dev is 68000..68015 only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'src'))
from target_rl.plan_identity import file_sha256
from target_rl.v4r.paired_evidence import strict_json
from target_rl.v4r.paired_identity import verify_development_split, verify_selection

dev, out_json, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
paths = dict(zip(('mbrl_v1', 'mbrl_v2', 'mbrl_v3'), sys.argv[4:7]))
dev_path = Path(dev)/'result.json'
result = strict_json(dev_path.read_text(encoding='utf-8'))
verify_development_split(result, dev_path.with_name('manifest.json'))
identities = verify_selection(result, paths)
methods = result['summary']['methods']
order = ['mbrl_v1', 'mbrl_v2', 'mbrl_v3']
for name in order:
    if name not in methods:
        raise SystemExit('Dev evaluation is missing '+name)
best = max(order, key=lambda m: (methods[m]['hits'], order.index(m)))
row = dict(selected=best, selected_model=identities[best], dev_result_sha256=file_sha256(dev_path),
           dev_hits=methods[best]['hits'], dev_hit_rate=methods[best]['hit_rate'],
           all_dev_hits={m: methods[m]['hits'] for m in order},
           all_dev_hit_rate={m: methods[m]['hit_rate'] for m in order})
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(row, f, indent=1)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(paths[best]+'\n')
print('SELECTED', best, methods[best]['hits'], 'hits, rate', methods[best]['hit_rate'], flush=True)
