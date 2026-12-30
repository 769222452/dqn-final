"""Describe, never select: disjoint direction summaries and matched, unsmoothed task maps."""
import argparse
from collections import Counter
from itertools import product
import re
from pathlib import Path

from figures34 import D,save,table,sha,check,read,readt,emit,np,plt,NAVY,TEAL,GREY,RUST
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import population

DIRECTIONS = [('short_fast','短航程 · 高末速'),('fast','高末速'),('long_fast','长航程 · 高末速'),
              ('short','短航程'),('center','中心'),('long','长航程'),
              ('short_slow','短航程 · 低末速'),('slow','低末速'),('long_slow','长航程 · 低末速')]
SCOPES={'development':('timing',2,'均衡开发集','参与选模'), 'confirm':('confirm',8,'独立主确认集','冻结后评价')}


def point(tile):
    m=re.fullmatch(r'x(-?\d+)y(-?\d+)',tile)
    check(m is not None,'tile')
    return tuple(map(int,m.groups()))


def validated(group):
    name,per,_,_=SCOPES[group]
    root=D/'reports'/('eval_'+name+'_'+group)
    proof=read(root/'ledger44.json')
    check(proof['cohort']==group and proof['policy']==name,'model or cohort')
    check(all(sha((root/k).read_bytes())==v for k,v in proof['reports'].items()),'ledger files')
    rows=readt(root/'pairs.csv')
    outcome={x['seed']:x for x in readt(root/'outcomes44.csv')}
    tasks=population.cases(group)
    grid=read(population.BASE/'index.json')['grid']
    check(len(rows)==len(outcome)==len(tasks)==len({x['seed'] for x in rows})==136*per,'case count')
    check(Counter(t['tile'] for t in tasks)=={t:per for t in grid},'grid')
    for raw,x in zip(rows,tasks,strict=True):
        s=x['seed']
        check(all(raw[k]==x[k] for k in ['task','seed','tile','direction']) and
              all(float(raw[k])==x[k] for k in ['target_range_km','target_speed_mps']) and
              grid[x['tile']]==x['direction'],'task')
        for k in 'ITJ':
            check(raw[k+'_hit']==outcome[s][k] in ('0','1'),'disagreement')
            raw[k]=int(raw[k+'_hit'])
        check(str(raw['I'])+str(raw['T'])==raw['pair'],'wrong status')
        check(int(raw['lost_union'])==int(max(raw['I'],raw['T']) and not raw['J']),'union')
    check(all(sum(r[k]for r in rows)==proof['totals'][k] for k in 'ITJ'),'role totals')
    return rows,grid,proof


def counts(rows):
    n=len(rows)
    check(n==len({r['seed'] for r in rows})>0,'not unique')
    sums={k:sum(x[k]for x in rows) for k in 'ITJ'}
    up=sum(x['J']>x['T'] for x in rows)
    down=sum(x['J']<x['T'] for x in rows)
    dj=sums['J']-sums['T']
    keep=sum(x['J']<x['I'] for x in rows)
    extra=sum(x['J']>max(x['T'],x['I']) for x in rows)
    union=sum(max(x['I'],x['T']) for x in rows)
    left=sum(x['J']<max(x['I'],x['T']) for x in rows)
    check(dj==up-down and sums['J']==union-left+extra,'total')
    return dict(n=n,**sums,win_T=up,loss_T=down,net_T=dj,delta_pp=100*dj/n,
        loss_I=keep,union=union,missed_union=left,both_missed_recovered=extra)


def aggregate(rows,grid,per):
    check(len(grid)==136 and len(rows)==136*per and len({r['seed'] for r in rows})==len(rows),'denominator')
    check(set(grid.values())=={d for d,_ in DIRECTIONS},'directions')
    check(all(grid[t['tile']]==t['direction'] for t in rows),'stratum mismatch')
    tiles=[]
    for code,direction in sorted(grid.items(),key=lambda z:point(z[0])):
        x,y=point(code)
        data=[t for t in rows if t['tile']==code]
        check(len(data)==per,'uneven distribution')
        tiles.append(dict(tile=code,direction=direction,x=x,y=y,km_lo=2187.5+12.5*x,v_lo=1325+25*y,**counts(data)))
    regions=[dict(direction=k,**counts([r for r in rows if r['direction']==k])) for k,_ in DIRECTIONS]
    sensitivity=[dict(excluding=k,**counts([r for r in rows if r['direction']!=k])) for k,_ in DIRECTIONS]
    check(all(sum(q[m] for q in regions)==sum(q[m] for q in tiles) for m in ['I','J','T','n','net_T']),'sum')
    return tiles,regions,sensitivity


def grid_plot(tiles,regions,group):
    _,per,label,role=SCOPES[group]
    check(len(tiles)==136 and all(t['n']==per for t in tiles),'tile size')
    xs=[t['x'] for t in tiles];ys=[t['y'] for t in tiles]
    x0,x1,y0,y1=min(xs),max(xs)+1,min(ys),max(ys)+1
    check((x0,x1,y0,y1)==(-1,11,-1,11),'grid range changed')
    frac=LinearSegmentedColormap.from_list('absolute',['#F1F5F7','#C2E5DE','#72C3B9','#31869D','#183B61'])
    f=plt.figure(figsize=(14.8,7.5))
    f.text(.035,.951,'在相同目标与扰动下，哪些区域的学生表现有改善？',weight='bold',fontsize=18)
    f.text(.975,.951,f'{label}    /    {role}',ha='right',fontsize=11.6,color=GREY)
    grid=f.add_gridspec(1,3,left=.065,right=.983,top=.82,bottom=.257,wspace=.155)
    for i,(k,title) in enumerate([('I','原学生'),('T','全程教师'),('J','新学生')]):
        ax=f.add_subplot(grid[0,i])
        ax.set_xlim(x0,x1)
        ax.set_ylim(y0,y1)
        ax.set_aspect('equal')
        total=sum(t[k] for t in tiles)
        n=per*len(tiles)
        ax.set_title(title,fontsize=13.6,pad=12)
        ax.text(1,1.036,f'{total} / {n}    {total/n:.1%}',fontsize=11.5,ha='right',transform=ax.transAxes,weight='bold')
        ax.set_xticks(range(x0,x1+1,2),[str(int(2187.5+12.5*x)) for x in range(x0,x1+1,2)])
        ax.set_yticks(range(y0,y1+1,2),[str(1325+25*y) for y in range(y0,y1+1,2)])
        if i:ax.tick_params(labelleft=False)
        else:ax.set_ylabel('目标末速 / (m/s)',labelpad=8)
        ax.tick_params(axis='both',labelsize=9.1,length=3,color=GREY)
        ax.set_xlabel('目标航程 / km',labelpad=6,fontsize=10)
        ax.set_facecolor('white')
        for x,y in product(range(x0,x1),range(y0,y1)):
            ax.add_patch(Rectangle((x,y),1,1,facecolor='white',edgecolor='#D2DBDF',lw=.45,hatch='///'))
        for t in tiles:
            score=t[k]/per
            ax.add_patch(Rectangle((t['x'],t['y']),1,1,facecolor=frac(score),edgecolor='white',lw=.7))
            ax.text(t['x']+.5,t['y']+.49,str(t[k]),ha='center',va='center',fontsize=8.6,
                    color='white' if score>.60 else NAVY)
        ax.add_patch(Rectangle((3,3),4,4,fill=False,ec='#D89736',lw=1.65))
        for side in ax.spines.values():side.set_visible(True);side.set_color('#BFCED6')
    legend=f.add_axes([.175,.163,.385,.024])
    legend.imshow(np.linspace(0,1,256)[None,:],extent=(0,1,0,1),aspect='auto',cmap=frac)
    legend.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
    legend.set_yticks([])
    legend.tick_params(axis='x',length=0,labelsize=9.2,pad=4)
    f.text(.065,.167,'格内成功率',fontsize=11.2)
    f.text(.615,.166,'橙框为初始 16 格，斜线格未采样。',fontsize=10.8,color=GREY)
    f.text(.065,.051,f'每格 {per} 个独立目标与 L2 扰动，格内数字为命中数。三组使用同一套任务。每格 12.5 km × 25 m/s，未做插值，不能据此判定物理边界。',
           color=GREY,fontsize=10.4)
    return f


def effect_plot(regions,group):
    _,_,label,role=SCOPES[group]
    f=plt.figure(figsize=(11.5,6.4))
    f.text(.044,.936,'新学生相对全程教师的配对得失',fontsize=17.5,weight='bold')
    f.text(.96,.937,f'{label}    /    {role}',ha='right',color=GREY,fontsize=11)
    cols=[.04,.24,.388,.52,.66,.794,.936]
    ax=f.add_axes((.04,.14,.92,.72))
    ax.set_xlim(0,1);ax.set_ylim(-.6,9.65)
    ax.axis('off')
    titles=['任务区','例数','教师命中','学生命中','学生独赢','教师独赢','净增']
    for j,(x,t) in enumerate(zip(cols,titles)):
        ax.text(x,9.1,t,ha='left' if j==0 else 'right',weight='bold',va='center',color=GREY)
    for i,(d,title) in enumerate(DIRECTIONS):
        z=next(row for row in regions if row['direction']==d)
        y=8-i
        if i%2==0:ax.add_patch(Rectangle((0,y-.47),1,.94,fc='#F1F6F8',ec='none'))
        for j,(x,s) in enumerate(zip(cols,[title,z['n'],z['T'],z['J'],z['win_T'],z['loss_T'],
                                         f"{z['net_T']:+d}" if z['net_T'] else '0'])):
            color=TEAL if j==4 else RUST if j==5 else NAVY
            ax.text(x,y,str(s),ha='left' if j==0 else 'right',va='center',weight='bold' if j==6 else 'normal',color=color)
    f.text(.044,.049,'两种策略分别从起点运行。“独赢”只针对新学生与教师。净增为前者独赢减去后者独赢。',color=GREY,fontsize=10.7)
    return f


def run(group):
    rows,grid,ledger=validated(group)
    m,r,s=aggregate(rows,grid,SCOPES[group][1])
    out=D/'reports'/('regional57_'+group)
    names={'cells.csv':m,'regions.csv':r,'leave_one_direction_out.csv':s}
    for k,v in names.items():table(out/k,v)
    save(out/'scope.json',dict(group=group,basis=ledger['identity'],script=sha(Path(__file__).read_bytes()),
         files={k:sha((out/k).read_bytes()) for k in names},total=counts(rows)))
    emit(grid_plot(m,r,group),'regions_'+group)
    emit(effect_plot(r,group),'effects_'+group)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('group',choices=SCOPES)
    run(a.parse_args().group)
