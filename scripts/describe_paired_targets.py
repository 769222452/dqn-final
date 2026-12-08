"""Summarize coverage from a frozen case manifest. No sampling, control or simulation."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from target_rl.plan_identity import file_sha256
from target_rl.v4r.paired_evidence import strict_json, validate_manifest


def clip_by_hull(points, polygon, margin=0.):
    """Clip a convex polygon by the inward-shifted half planes of a CCW convex hull."""
    hull = polygon[ConvexHull(polygon).vertices]
    for start, end in zip(hull, np.roll(hull, -1, axis=0)):
        if len(points) < 3:
            return np.empty((0, 2))
        edge = end-start
        normal = np.array([-edge[1], edge[0]])/np.linalg.norm(edge)
        depth = (points-start)@normal-margin
        clipped = []
        for i, b in enumerate(points):
            a = points[i-1]
            da, db = depth[i-1], depth[i]
            if (da >= 0) != (db >= 0):
                clipped.append(a+(da/(da-db))*(b-a))
            if db >= 0:
                clipped.append(b)
        points = np.asarray(clipped)
    return points


def area(p):
    return abs(np.dot(p[:, 0], np.roll(p[:, 1], -1))-np.dot(p[:, 1], np.roll(p[:, 0], -1)))/2 if len(p) >= 3 else 0.


def describe(manifest, region):
    cfg = manifest['resolved_config']
    cases = manifest['cases']
    validate_manifest(cases, manifest['methods'])
    scale = np.array(cfg['targets']['v2']['scale'])
    whole = np.asarray(region['region'], float)/scale
    fixed = np.asarray(region['fixed_hull'], float)/scale
    eligible = clip_by_hull(whole, whole, cfg['targets']['v2']['margin'])
    if area(eligible) <= 0:
        raise ValueError('empty eligible target region')
    fixed_share = area(clip_by_hull(eligible, fixed))/area(eligible)
    tolerance = np.array([cfg['hit']['range_km'], cfg['hit']['speed_mps']])
    rows = [dict(case_id=c['case_id'], scenario=c['scenario_id'], stratum=c['case_id'][-1],
                 range_km=c['target']['range_km'], speed_mps=c['target']['speed_mps']) for c in cases]
    strata = {}
    for label in 'FM':
        coords = np.array([[r['range_km'], r['speed_mps']] for r in rows if r['stratum'] == label])
        low, high = coords.min(axis=0), coords.max(axis=0)
        left, right = high-tolerance, low+tolerance
        strata[label] = dict(n=len(coords), weight=len(coords)/len(rows), min=low.tolist(), max=high.tolist(),
                             span=(high-low).tolist(), eligible_area_share=fixed_share if label == 'F' else 1-fixed_share,
                             common_tolerance_rectangle=[left.tolist(), right.tolist()] if (left <= right).all() else None)
    return rows, dict(axes=['range_km', 'speed_mps'], strata=strata, original_region=region['region'],
                      fixed_hull=region['fixed_hull'], eligible_region=(eligible*scale).tolist(),
                      region_metadata={k:v for k,v in region.items() if not isinstance(v,list)},
                      interpretation='post-hoc description of finite-sample empirical hulls')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'region', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    manifest, region = [strict_json(path.read_text(encoding='utf-8')) for path in [a.manifest, a.region]]
    digest = file_sha256(a.region)
    if manifest['target_region'][manifest['resolved_config']['v4r']['region_file']]['sha256'] != digest:
        p.error('region hash differs from manifest')
    rows, report = describe(manifest, region)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.out.mkdir(parents=True, exist_ok=False)
    report.update(region_sha256=digest, manifest_file_sha256=file_sha256(a.manifest))
    (a.out/'coverage.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (a.out/'targets.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for field, label, style in [('original_region','Original region','k-'), ('fixed_hull','Fixed hull','k:'),
                                ('eligible_region','After margin','k--')]:
        poly = np.asarray(report[field])
        ax.plot(*np.vstack([poly, poly[0]]).T, style, lw=1.1, label=label)
    for s, color in [('F','#36648b'), ('M','#bd562c')]:
        points = [r for r in rows if r['stratum'] == s]
        ax.scatter([r['range_km'] for r in points], [r['speed_mps'] for r in points],
                   s=10, color=color, label=s)
    ax.set(xlabel='Target range (km)', ylabel='Target speed (m/s)')
    ax.legend(frameon=False)
    fig.savefig(a.out/'targets.png', dpi=240)
    plt.close(fig)


if __name__ == '__main__':
    main()
