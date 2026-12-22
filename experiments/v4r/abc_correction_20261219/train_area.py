"""Independent V4R curriculum trial. Never opens the final test set."""
import argparse
import io
import csv
from pathlib import Path
import launch
from app import area_run as area
from app.area_design import ROUTES
from app import batches as b
from app.contract import check, read, file_sha256
from target_rl.plan_identity import _store_initialization_lock

def publish(root,summary,dev):
    rows=[];details=[];lines=['# 逐步扩展与全范围联合抽样的三代对照','',
      '允许变构，种子 17。两组各 1,480 次飞行，开发集共用 30 个目标、60 个扰动场、120 个案例。固定构型未参加本轮。','',
      '| 组别 | 代 | 开发命中数 / 120 | 四次全中目标 / 30 | 真实越限 | 认证拒绝 | 采纳决策 | 保留代 |',
      '|---|---:|---:|---:|---:|---:|---|---:|']
    for n,g in enumerate(summary['generations'],1):
        for r in ROUTES:
            rec=g[r];s=rec['development'];st=s['statuses']
            hit4=s['success_counts_0_to_4'][4]
            a=st.get('PHYSICAL_CONSTRAINT_VIOLATION',0);c=st.get('CERTIFICATION_REJECTED',0)
            lines.append(f"| {r} | {n} | {s['hits']} | {hit4} | {a} | {c} | {rec['decision']} | {rec['retained']} |")
            rows.append(dict(route=r,generation=n,candidate=rec['candidate'],retained=rec['retained'],
                      hits=s['hits'],n=s['n'],mean_G=s['mean_G'],all_four=hit4,
                      physical=a,certification=c,decision=rec['decision'],
                      new_labels=rec['fit']['label_ledger']['new_fit_labels'],
                      gate_reasons=','.join((rec['gate'] or {}).get('reasons',[]))))
            for v in dev[r,n]:
                details.append(dict(route=r,generation=n,**{k:v[k] for k in ('case_id','seed','target_range_km',
                  'target_speed_mps','hit','failure_category','G','dD_km','dV_mps','n_switches','wall_s')}))
    z=summary['generations'][-1]['paired_retained']
    lines+=['',f"保留策略配对结果为全范围 {z['wide']['hits']}/120，逐步扩展 {z['grow']['hits']}/120。仅扩展成功 {z['only_grow']} 例，仅全范围成功 {z['only_wide']} 例。",
            '',f"逐步扩展减全范围为 {100*z['delta_hit']:.2f} 个百分点，按 6 个完整交叉组重采样得到的探索性 95% 区间为 [{100*z['exploratory_ci95_hit'][0]:.2f}, {100*z['exploratory_ci95_hit'][1]:.2f}] 个百分点。",
            '','四次全中只描述当前样本。单种子和六个交叉组不足以证明 90% 可靠域、训练收敛或独立泛化。未运行最终测试。']
    for name,seq in [('history.csv',rows),('dev.csv',details)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(seq[0]))
        w.writeheader();w.writerows(seq);b.atom(root/name,buf.getvalue().encode('utf-8-sig'))
    b.atom(root/'report_ZH.md',('\n'.join(lines)+'\n').encode())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=('prepare','train','verify'))
    ap.add_argument('--workers',type=int,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    root=args.out.resolve()
    check(not root.is_relative_to(launch.BASE) and not root.is_relative_to(launch.SRC),'isolate output')
    meta,co=area.spec(args.workers)
    with _store_initialization_lock(root):
        if args.command=='prepare':
            check(not (root/'identity.json').exists(),'separate preflight')
            b.save(root/'prepared.json',meta);b.save(root/'cohorts.json',co)
            print('AREA_PREFLIGHT_OK',meta['id'],file_sha256(root/'cohorts.json'),flush=True)
            return
        verify=args.command=='verify'
        if verify or (root.exists() and any(root.iterdir())):
            check(read(root/'identity.json')==meta and read(root/'cohorts.json')==co,'wrong identity')
        if not verify:
            b.save(root/'identity.json',meta);b.save(root/'cohorts.json',co)
            check(not (root/'done.json').exists(),'already complete')
            b.progress(root,'start',experiment=meta['id'],workers=args.workers)
        else:
            check((root/'summary.json').is_file() and (root/'receipts.json').is_file(),'missing final summaries')
        b.check_stop(root)
        launch.c.runtime()
        summary,dev=area.compute(root,meta,co,verify)
        publish(root,summary,dev)
        if verify:
            check(area.spec(args.workers)[0]==meta,'experiment changed during execution')
            files={f:file_sha256(root/f) for f in ('summary.json','cohorts.json','identity.json',
                   'receipts.json','history.csv','dev.csv','report_ZH.md')}
            b.save(root/'done.json',dict(experiment=meta['id'],files=files,flights=2960,test_access=False))
            print('AREA_VERIFIED',meta['id'],file_sha256(root/'done.json'),flush=True)
        else:
            b.progress(root,'pending_verification',experiment=meta['id'])
if __name__=='__main__':
    main()
