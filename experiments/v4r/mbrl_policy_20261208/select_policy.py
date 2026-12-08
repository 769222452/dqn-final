"""Pre-registered policy selection: the dev winner flies the independent test.

Rule, fixed before the loop runs: among v1/v2/v3 the policy with the most dev
hits is selected; ties go to the later round. Dev is 68000..68015 only.
"""
import json
import sys

dev, out_json, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
paths = dict(zip(('mbrl_v1', 'mbrl_v2', 'mbrl_v3'), sys.argv[4:7]))
methods = json.load(open(dev+'/result.json', encoding='utf-8'))['summary']['methods']
order = ['mbrl_v1', 'mbrl_v2', 'mbrl_v3']
for name in order:
    if name not in methods:
        raise SystemExit('Dev evaluation is missing '+name)
best = max(order, key=lambda m: (methods[m]['hits'], order.index(m)))
row = dict(selected=best, dev_hits=methods[best]['hits'], dev_hit_rate=methods[best]['hit_rate'],
           all_dev_hits={m: methods[m]['hits'] for m in order},
           all_dev_hit_rate={m: methods[m]['hit_rate'] for m in order})
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(row, f, indent=1)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(paths[best]+'\n')
print('SELECTED', best, methods[best]['hits'], 'hits, rate', methods[best]['hit_rate'], flush=True)
