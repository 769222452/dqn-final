"""Predeclare 29 additional ABC fit panels with no policy inputs."""
import csv,hashlib,io,json,collections
from pathlib import Path
D=Path(__file__).resolve().parents[1]
I=D/'inputs'
p=json.loads((I/'run_protocol.json').read_bytes())
salt=2026121801
def digest(*parts):
    return hashlib.sha256(json.dumps([salt,*parts],separators=(',',':')).encode()).digest()
def uniform(k):
    return (int.from_bytes(k,'big')+.5)/2**48
points=collections.defaultdict(list)
with (I/'B1_inventory.csv').open(encoding='utf-8-sig')as f:
    for a in csv.DictReader(f):
        if a['reference']=='inside':
            d,v=float(a['D_km']),float(a['V_mps'])
            points[int(d//10)].append((d,v,int(a['seed']),a['mode']))
def draw(panel,n):
    groups={k:[] for k in 'ABC'}
    want=dict(zip('ABC',n))
    for i in range(200000):
        h=digest('point',panel,i)
        x=round(1500+1200*uniform(h[:6]),12)
        y=round(1050+800*uniform(h[6:12]),12)
        box=int(x//10)
        near=[(s,arm)for j in range(box-1,box+2) for d,v,s,arm in points[j] if abs(x-d)<=5 and abs(y-v)<=25]
        count=len({s for s,m in near})
        layer='CBA'[min(2,count)]
        if len(groups[layer])<want[layer]:
            source='+'.join(sorted({m for s,m in near})) or 'none'
            groups[layer].append((layer,x,y,count,source,i))
        if all(len(groups[l])==want[l] for l in 'ABC'):break
    else: raise ValueError('draw budget insufficient')
    slots=[[],[]]
    for layer,g in groups.items():
        for j,item in enumerate(g):slots[j%2].append(item)
    for slot,g in enumerate(slots):
        g.sort(key=lambda r:digest('permutation',panel,slot,r[-1]))
    return slots
def output(path,rows):
    data=io.StringIO(newline='')
    q=csv.writer(data,lineterminator='\n')
    q.writerow('panel,case_id,scene,slot,support_band,range_km,speed_mps,reference_scenes,reference_arms,draw'.split(','))
    q.writerows(rows)
    with path.open('xb')as f:f.write(data.getvalue().encode())

allrows=[]
for i in range(1,30):
    panel=f'fresh{i:02d}'
    slots=draw(panel,[300,180,120])
    start=38170000+(i-1)*300
    for sid,items in enumerate(zip(*slots,strict=True),start):
        for slot,item in enumerate(items):
            allrows.append([panel,f'abc17_{panel}_{sid}_{slot}',sid,slot,*item])
assert len(allrows)==len({(r[5],r[6]) for r in allrows})==17400
dst=I/'fresh.csv'
if not dst.exists():output(dst,allrows)
else:
    with dst.open(encoding='utf-8')as f:
        rows=list(csv.reader(f))[1:]
    assert rows==[list(map(str,r)) for r in allrows]
print(hashlib.sha256(dst.read_bytes()).hexdigest())
