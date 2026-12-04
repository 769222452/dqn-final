"""Re-evaluate every recorded geometry query; no flight or controller changes."""
from pathlib import Path
import csv
import json
import sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from certified_flight.aero import AeroDatabase

def main():
    out = Path(__file__).parent/'geometry_inspection'
    evidence = json.loads((out/'accepted_morph_queries.json').read_text())
    db = AeroDatabase(ROOT/'data/geometry_f8d2000b')
    rows = []
    for row in evidence['rows']:
        alpha, cd, feasible = db.equal_lift(row['planned_mach'], row['CL_cmd'])
        ix = np.argsort(cd, kind='stable')
        k = db.index[row['target_geometry']]
        rows.append(dict(t_s=row['t_start_s'], mach=row['planned_mach'], CL=row['CL_cmd'],
            recorded=row['target_geometry'], best=db.ids[ix[0]], second=db.ids[ix[1]],
            recorded_rank=int(np.sum(cd < cd[k]-1e-12)+1), feasible=int(feasible.sum()),
            CD_best=float(cd[ix[0]]), CD_second=float(cd[ix[1]]),
            second_gap_percent=float(100*(cd[ix[1]]/cd[ix[0]]-1)),
            locked=row['transition_locked'], started=row['transition_started']))
    with (out/'query_ranking.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    grid = []
    for mach in np.linspace(db.M[0], db.M[-1], 24):
        for cl in np.linspace(.015, .06, 19):
            choice = db.generate(float(mach), float(cl))
            grid.append({'mach':float(mach), 'CL':float(cl), **choice})
    (out/'grid_queries.json').write_text(json.dumps(grid, indent=2), encoding='utf-8')
    result = dict(source_steps_sha256=evidence['source_steps_sha256'], geometry_count=len(db.ids),
        runtime_allowed_ids=evidence['runtime']['physical'].get('allowed_geometry_ids'),
        queries=len(rows), all_recorded_rank_one=all(r['recorded_rank']==1 for r in rows),
        best_counts=dict(Counter(r['best'] for r in rows)),
        feasible_min=min(r['feasible'] for r in rows), feasible_max=max(r['feasible'] for r in rows),
        locks=sum(r['locked'] for r in rows), starts=sum(r['started'] for r in rows),
        second_gap_percent=[min(r['second_gap_percent'] for r in rows),max(r['second_gap_percent'] for r in rows)],
        mach_range=[min(r['mach'] for r in rows),max(r['mach'] for r in rows)],
        CL_values=sorted(set(r['CL'] for r in rows)),
        grid_winners=dict(Counter(r.get('geometry_id',r['status']) for r in grid)))
    (out/'SUMMARY.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
