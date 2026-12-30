"""Export nearest target pairs from the two public-facing maps. Re-run with the two cases.csv paths and a new ZIP path."""
import csv, hashlib, io, json, sys, zipfile, collections
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

FINGERPRINT=['0d178fa159655f83bbec5384a105e99d53cf04d581a60ca8d12ff35fc94b85a0',
             '887aef453ab85bf59a23ab256240b2fa58121244b7e42224749ba1342f22476b']
def check(ok, why):
    if not ok:raise ValueError(why)
def cells(p,index):
    check(hashlib.sha256(p.read_bytes()).hexdigest()==FINGERPRINT[index],'wrong cases.csv')
    tiles=collections.defaultdict(list)
    outcomes={}
    with p.open(encoding='utf-8-sig',newline='')as f:
        for r in csv.DictReader(f):
            s=int(r['seed'])
            x,y=float(r['target_range_km']),float(r['target_speed_mps'])
            i,j=int((x-2075)//12.5),int((y-1175)//25.)
            check(0<=i<26 and 0<=j<25 and s not in outcomes and r['level']=='L2','task scope')
            tiles[j*26+i].append((s,x,y))
            hit=r['hit']=='True'
            check(hit==(r['failure_category']=='COMPLETED_HIT')==(
                   r['reason']=='END'and float(r['t_end'])==1200 and r['failed']=='False'and
                   r['physical_violation']=='False'and abs(float(r['dD_km']))<=5 and abs(float(r['dV_mps']))<=25),'hit rule')
            outcomes[s]=int(hit)
    check(set(tiles)==set(range(650)) and {len(g)for g in tiles.values()}=={100},'incomplete')
    return tiles,outcomes

def pair(fix,morph):
    a,f=cells(fix,0); b,m=cells(morph,1)
    check(not f.keys()&m.keys(),'overlapping seed')
    check(not {(x,y)for v in a.values()for s,x,y in v}&{(x,y)for v in b.values()for s,x,y in v},'same coordinates')
    out=io.StringIO(newline='');w=csv.writer(out)
    w.writerow(['配对号','网格号','网格航程下界_km','网格末速下界_mps',
        '固定R38_扰动种子','固定R38_目标航程_km','固定R38_目标末速_mps',
        '变构R17_扰动种子','变构R17_目标航程_km','变构R17_目标末速_mps',
        '航程绝对差_km','末速绝对差_mps','固定R38_命中','变构R17_命中'])
    gaps=[];counts=[];grid=[]
    for g in range(650):
        i,j=g%26,g//26
        left=sorted(a[g]);right=sorted(b[g])
        # Input to assignment contains target coordinates only. Never pair on outcomes.
        p=np.asarray(left)[:,1:3];q=np.asarray(right)[:,1:3]
        d=p[:,None,:]-q[None,:,:]
        l,r=linear_sum_assignment(np.hypot(d[:,:,0]/5.,d[:,:,1]/25.))
        check(len(set(l))==len(set(r))==100,'duplicate')
        grid.append(sum(m[rec[0]]for rec in right)-sum(f[rec[0]]for rec in left))
        for il,ir in zip(l,r):
            x,y=left[il],right[ir];abs_d=abs(d[il,ir])
            gaps.append(abs_d);counts.append((f[x[0]],m[y[0]]))
            w.writerow([len(gaps),g+1,2075+12.5*i,1175+25*j,*x,*y,*abs_d,*counts[-1]])
    err=np.array(gaps);h=np.array(counts)
    check(h.shape==(65000,2)and h.sum(0).tolist()==[17317,26731],'lost task')
    check(collections.Counter(np.sign(grid))=={-1:7,0:246,1:397},'wrong grid difference')
    check(np.allclose(err.mean(0),[.6399143504700389,2.043030252998915],atol=1e-10,rtol=0),'gap')
    stat=dict(n=len(h),avg=err.mean(0).tolist(),p95=np.quantile(err,.95,axis=0).tolist(),
              maximum=err.max(0).tolist(),same_seed=0,same_coords=0,source=FINGERPRINT)
    for title,bound in [('all',None),('within_5km_25mps',(5,25)),('within_1km_5mps',(1,5))]:
        v=h if bound is None else h[np.all(err<=bound,axis=1)]
        stat[title]=dict(n=len(v),hits=v.sum(0).tolist(),delta=float((v[:,1]-v[:,0]).mean()*100))
    return out.getvalue().encode('utf-8-sig'),stat

def make(fix,morph,path):
    data,s=pair(fix,morph)
    within=s['within_1km_5mps'];n=within['n']
    msg=f"""用于汇报的两组历史任务坐标配对
固定构型 R38 和允许变构 R17 各 65,000 例，按相同目标范围的 650 个网格对齐，主比较保留所有记录。
每格两组各 100 例。格内用匈牙利算法求一对一分配，最小化归一化目标距离的总和。
单对距离为 sqrt[(航程差/5 km)² + (末速差/25 m/s)²]。匹配过程仅使用目标坐标，命中与否在配对后读取。
网格号从 1 起，先沿目标航程递增，再沿目标末速递增。每格 12.5 km × 25 m/s。
每条任务只用一次，命中取 1，未命中取 0。目标绝对偏差均值为 {s['avg'][0]:.2f} km、{s['avg'][1]:.2f} m/s。
两组在目标坐标和扰动种子上都没有精确重合，训练版本也不同。适合做覆盖分布描述，不能逐对归因。
全部 65,000 对的命中率相差 {s['all']['delta']:.2f} 个百分点，近邻匹配不会改变这一差值。
补充描述仅查看航程目标相差不超过 1 km 且末速目标相差不超过 5 m/s 的 {n:,} 对，差值为 {within['delta']:.2f} 个百分点。
这项事后敏感性核查未参与筛选策略，也不替代全样本结果。统计 JSON 中两项成对数字的顺序依次为固定与变构，或航程和末速。
用 Python、NumPy、SciPy 运行 pairs84.py 依次传入固定和变构原始 cases.csv 路径及新的 ZIP 输出文件名即可重建。
"""
    entries={'目标近邻配对_65000对.csv':data,'说明.txt':msg.encode('utf-8-sig'),
       '统计.json':json.dumps(s,ensure_ascii=False,indent=2).encode(),'pairs84.py':Path(__file__).read_bytes()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED)as z:
        for name,blob in entries.items():
            z.writestr(zipfile.ZipInfo(name,(2026,12,30,0,0,0)),blob,compress_type=zipfile.ZIP_DEFLATED)
    if path.exists():check(path.read_bytes()==buf.getvalue(),'existing different archive')
    else:
        with path.open('xb')as fp:fp.write(buf.getvalue())
    with zipfile.ZipFile(path)as z:
        check(z.testzip()is None and all(z.read(k)==v for k,v in entries.items()),'zip')
        rows=csv.reader(io.StringIO(z.read(next(iter(entries))).decode('utf-8-sig')))
        cols=next(rows);seen1=set();seen2=set();n=0
        for row in rows:
            n+=1
            check(len(row)==len(cols)and int(row[0])==n,'export')
            seen1.add(row[4]);seen2.add(row[7])
        check(len(seen1)==len(seen2)==65000 and seen1.isdisjoint(seen2),'export identity')
    print(s['all'],s['within_1km_5mps'],s['within_5km_25mps'],path.stat().st_size)

if __name__=='__main__':
    make(*(Path(p)for p in sys.argv[1:]))
