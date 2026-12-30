"""Read-only progress. Only completed pairs count, no career record or unobserved branch is imputed."""
from bench import *
def current(name):
    folder=D/'runs'/name
    f=folder/'progress.jsonl'
    if not f.exists():
        print(name,'waiting for first record')
        return
    lines=f.read_bytes().splitlines(keepends=True)
    p=read(folder/'plan.json')
    vals=[json.loads(l) for l in lines if l.endswith(b'\n')]
    if not vals:return
    z={q['key']:q for q in vals}
    print(name,len(z),'unique',('sealed' if (folder/'seal.json').exists() else 'pending'),
          'elapsed minutes from first %.1f'%((vals[-1]['stamp']-vals[0]['stamp'])/60),end=' ')
    if 'roles'in p:
        pairs=[(z[x['seed']+'_I'],z[x['seed']+'_T']) for x in p['tasks'] if all(x['seed']+'_'+m in z for m in 'IT')]
        print('pairs',len(pairs),'of',len(p['tasks']),Counter(str(a['hit'])+str(b['hit'])for a,b in pairs),
              'physical',sum(r['violation']for r in z.values()),'early',sum(r['time']<1200 for r in z.values()))
    elif 'trials'in vals[-1]:
        print('of',len(p['tasks']),'measured',sum(r['status']=='MEASURED' for v in z.values()for r in v['trials'].values()))
        for k in sorted(set(k for r in z.values()for k in r['trials'])):
            sel=[(r,r['trials'][k]) for r in z.values() if k in r['trials']]
            good=[(r,t) for r,t in sel if t.get('recovered')]
            print(k,len(sel),'recovered',len(good),'from short',sum(x['d']< -5 for x,y in good),
                  'lost',sum(t.get('lost',0)for r,t in sel),'new safety',sum(t.get('new_violation',0)for r,t in sel))
    else:print(Counter(r.get('method')for r in z.values()))
if __name__=='__main__':
    for k in sys.argv[1:]: current(k)
    print('disk MiB',[(str(p.drive),shutil.disk_usage(p).free//2**20) for p in (VAULT,D)])
