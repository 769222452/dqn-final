"""Static, equal-lift geometry audit. No rollouts or changes to the selector.

Run from abc_correction_20261219 with LABEL_SRC and RELAY17_ROOT configured:
    python -B -m relay17.static_check
"""
import csv
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


MACH = (4.5, 5., 6., 7., 7.5)
LIFT = (.025, .03, .04, .05, .075, .1)
WEIGHTS = (.1, .25, .5)


def audit(scratch):
    import center17 as c
    from certified_flight import codegen
    from scipy.interpolate import PchipInterpolator
    import numpy as np
    from unittest.mock import patch

    # Isolate even the runtime's generated C, loaded DLLs and empty proof folders.
    cache = scratch / 'codegen'
    cache.mkdir()
    for binary in codegen.CACHE.glob('*.dll' if os.name == 'nt' else '*.so'):
        shutil.copyfile(binary, cache / binary.name)
    with patch.object(c.config, 'runs_dir', return_value=scratch), patch.object(codegen, 'CACHE', cache):
        sim = c.ca.runtime()
    db = sim.db
    ref = int(sim.truth.ref)
    levels = tuple(c.CFG['actions']['morph_levels'])
    c.check(ref == int(sim.start) and db.ids[ref] == c.LOCK, 'reference geometry drift')
    c.check(len(set(db.ids)) == 2091 and np.array_equal(db.candidates, np.arange(2091))
            and db.fixed is None and db.valid.all(), 'not the full verified F8D2000B library')
    c.check(levels == (0., .2, .4, .6, .8, 1.), 'morph ladder drift')
    pm = c.CFG['plant']
    names = ('nominal', 'best6', 'best_all', 'lambda10', 'lambda25', 'lambda50')
    rows = []
    for mach in MACH:
        ref_curve = PchipInterpolator(db.A, db.curves(mach, [ref])[0, :, 1], extrapolate=False)
        for cl in LIFT:
            alpha, cd, ok = db.equal_lift(mach, cl)
            available = np.flatnonzero(ok)
            c.check(len(available) > 0, f'no equal-lift solution for M={mach}, CL={cl}')
            ref_cd = np.full_like(cd, np.nan)
            ref_cd[ok] = ref_curve(alpha[ok])
            c.check(np.isfinite(ref_cd[ok]).all() and np.isfinite(cd[ok]).all(), 'nonfinite CD')
            # No previous target and no hysteresis in a single-point static comparison.
            ladder = []
            original = db.level
            try:
                for w in levels:
                    db.level = w if w else None
                    choice = db.generate(mach, cl, current=None)
                    c.check(choice['status'] == 'MATCHED', 'unmatched generator result')
                    ladder.append(choice['geometry_index'])
            finally:
                db.level = original
            nom = ladder[0]
            c.check(nom == int(np.argmin(cd)), 'nominal generator differs from full minimum')
            scores = [cd[ok] + weight * (ref_cd[ok] - cd[ok]) for weight in WEIGHTS]
            picks = [int(available[np.argmin(score)]) for score in scores]

            # Only after all deployable candidates are fixed, evaluate the mismatch.
            # At fixed Mach and common environment, scenario factors cancel in ratios.
            rel = np.full_like(cd, np.inf)
            rel[ok] = ref_cd[ok] + pm['morph_effect'] * (cd[ok] - ref_cd[ok])
            mult = 1. + pm['extra_drag'] + pm['drag_mach_slope'] * (mach - 6.)
            c.check(mult > 0 and np.all(rel[ok] > 0), 'invalid mismatch model')
            best6_pos = int(np.argmin(rel[ladder]))
            indices = [nom, ladder[best6_pos], int(np.argmin(rel)), *picks]
            row = dict(mach=mach, CL=cl, CL_unit_bias=cl * (1 + pm['lift_error']),
                       n_feasible=len(available), ref_index=ref, ref_id=db.ids[ref],
                       mach_multiplier=mult, best6_w=levels[best6_pos])
            for name, k in zip((*names, *(f'w{i}' for i in range(6))), (*indices, *ladder), strict=True):
                cl_k, cd_k = db.coefficients_k(k, mach, alpha[k])
                check_ref = db.coefficients_k(ref, mach, alpha[k])[1]
                c.check(ok[k] and abs(cl_k-cl) < 1e-9 and abs(cd_k-cd[k]) < 1e-11
                        and abs(check_ref-ref_cd[k]) < 1e-11, 'equal-lift or reference check')
                row.update({f'{name}_{key}': value for key, value in dict(
                    index=k, id=db.ids[k], alpha_deg=np.degrees(alpha[k]), CL=cl_k, CD=cd[k],
                    CD_ref=ref_cd[k], CD_rel=rel[k], CD_unit_bias=mult*rel[k],
                    reduction_pct=100. * (1. - rel[k]/rel[nom])).items()})
            for key, score in zip(names[3:], scores, strict=True):
                row[key + '_score'] = float(np.min(score))
            rows.append(row)

    c.check(len(rows) == len({(x['mach'], x['CL']) for x in rows}) == 30, 'incomplete static grid')
    summary = []
    for key, label in zip(names, ('名义最低阻', '六档事后最低阻', '全库事后最低阻',
                                  'λ = 0.10', 'λ = 0.25', 'λ = 0.50'), strict=True):
        delta = np.asarray([row[key + '_reduction_pct'] for row in rows])
        win, loss = int(sum(delta > 1e-9)), int(sum(delta < -1e-9))
        diff = sum(row[key + '_index'] != row['nominal_index'] for row in rows)
        summary.append(f'| {label} | {diff} | {win} / {30-win-loss} / {loss} | {delta.mean():.4f} | '
                       f'{np.median(delta):.4f} | {delta.min():.4f} | {delta.max():.4f} |')
    text = f"""# 等升力静态选形核查

按 Center17 的实际运行配置加载并核验 {len(db.ids)} 个构型。参考构型为 {db.ids[ref]}，零基索引 {ref}。30 个点来自马赫数 {list(MACH)} 与名义升力系数 {list(LIFT)} 的全部组合。每个点可解的构型数为 {min(r['n_feasible'] for r in rows)} 至 {max(r['n_feasible'] for r in rows)}。

正值表示相对名义选形的失配模型阻力下降。表中百分比为逐点计算后等权汇总，绝对差不超过 10⁻⁹ 个百分点计为持平。

| 选形方法 | 与名义构型不同的点数 | 降低 / 持平 / 增加 | 均值 % | 中位数 % | 最小 % | 最大 % |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(summary)}

## 计算口径

1. 调用原 AeroDatabase.equal_lift 对各构型独立反解攻角 αᵢ。仅使用升力可解的构型。Cᵢ 为候选在该攻角的名义压力阻力系数，Rᵢ 为参考构型在相同马赫数、相同 αᵢ 的阻力系数。参考构型不另求等升力攻角。对每项入选结果均用 coefficients_k 独立复算。
2. 名义最低阻和六档候选均调用原 generate，未指定上一目标构型。三组固定评分按 Cᵢ + λ(Rᵢ − Cᵢ) 从全体可解候选中取最小值。评分只使用名义数据库。相等时按原索引顺序选择第一项。
3. 选形后按照 certified_flight/truth.py 的 TruthPair.coefficients 核算相对阻力 Bᵢ = Rᵢ + {pm['morph_effect']}(Cᵢ − Rᵢ)。同点的阻力均乘以 1 + {pm['extra_drag']} + {pm['drag_mach_slope']}(M − 6)，再共同乘以密度与阻力偏差系数。共因子在同点相对比较时抵消。表中减阻率为 100 × (1 − Bᵢ/B名义选形)。六档和全库的事后最低阻仅用于衡量已搜索集合的静态潜力。没有使用失配参数来调整三组评分。
4. 同一环境下的实际升力也有相同乘数。CSV 的 CL_unit_bias 和 CD_unit_bias 将场景的密度、升力及阻力偏差乘数设为 1，保留配置的升力误差 {pm['lift_error']} 与上述阻力失配。未抽取 L2 场景。w0 至 w5 对应六档 {list(levels)}。各方法的 CD、CD_ref、CD_rel 分别对应 Cᵢ、Rᵢ、Bᵢ。
5. 这里没有连续飞行、过渡锁定、当前构型保持、认证筛选或任务终点判定。静态差值无法证明闭环成功率提高，也不能据此判定某个任务物理可达或不可达。

## 复核信息

- 气动表 SHA-256 为 {c.file_sha256(db.directory / 'aerodynamics/p2_grid.npz')}
- Center17 配置 SHA-256 为 {c.file_sha256(c.BASE / 'inputs/center17.yaml')}
- 从 abc_correction_20261219 目录运行 python -B -m relay17.static_check，LABEL_SRC 指向物理仓库，RELAY17_ROOT 指向实验输出目录。静态结果位于该目录同级的 static 文件夹。
"""
    out = Path(os.environ['RELAY17_ROOT']).resolve().parent / 'static'
    out.mkdir(exist_ok=True, parents=True)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    outputs = {out / '静态.csv': stream.getvalue().encode('utf-8-sig'),
               out / '静态说明.md': text.encode('utf-8')}
    for path, data in outputs.items():
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f'Unexpected prior output: {path}')
    for path, data in outputs.items():
        if not path.exists():
            with path.open('xb') as f:
                f.write(data)
    print(text)


if __name__ == '__main__':
    # Windows keeps runtime DLLs locked until the worker exits.
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix='center17_static_') as folder:
            subprocess.run([sys.executable, '-B', '-m', 'relay17.static_check', folder], check=True)
    else:
        audit(Path(sys.argv[1]))
