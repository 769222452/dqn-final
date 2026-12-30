"""Causally indexed menu and training data for finite-horizon return fitting."""
from bench import *
import mix36, energy35, improve36, improve37, improve38, coast37, population, student34
import value35 as val, sweep35
from learn34 import at
from response34 import variables,level

SOURCES=mix36.SOURCES+('coast37','improve37','improve38','bank37')

def clock(spec):
    r=val.choice_clock(spec['base'])
    if spec['ramp']:r.update({k:improve37.clock(k)for k in improve37.ARMS})
    if spec.get('memory'):r.update({k:improve38.clock(k) for k in improve38.ARMS})
    return r

def enabled(k,p):
    if k in improve36.ARMS:return improve36.eligible(p)
    if k in improve37.ARMS:return improve37.eligible(p)
    if k in improve38.ARMS:return improve38.eligible(p)
    return True

def program_table(spec):
    programs=mix36.act_table(spec['base'])
    if spec['ramp']:
        programs.update({k:improve37.program(k,spec['ramp'])for k in improve37.ARMS})
    if spec.get('memory'):
        programs.update({k:improve38.program(k,spec['memory'])for k in improve38.ARMS})
    check(set(programs)==set(clock(spec)),'menu mismatch')
    return programs

def features(p,prior,coef):
    check(prior.tick+1==p.tick,'nonlocal history')
    o=p.obs
    z=val.representation(p,prior)
    k,a,t=variables(o)
    # Slow/fast and timing features, computed before any new action. The coasting
    # extrapolation only has support near a low required average deceleration.
    d,v,mean,dm=coast37.demands(o,coef)
    c=np.clip((.77-a)/.20,0.,1.)
    w=level(p.student[5])/5.
    cprev=level(prior.student[5])/5.
    slope=800.*(prior.obs[1]-o[1])/48.
    q=o[7]*.1+.9
    rho=o[6]*.1+1.
    active=1 if p.tick<17 else 2
    pressure=min(p.student[active],rho*.95)
    wd=level(p.student[active+3])/5.
    r=max(0.,.95*rho-q)
    fut=a+5.2*1000*k/(t*(t+42.))
    additions=np.array([
        c*np.arcsinh(d/4.),c*np.arcsinh(v/20.),c*(mean-.47)*12.,c*(dm-.47)*12.,
        c*(a-mean)*8.,c*np.tanh((v+18.)/11.),c*np.tanh((d-3.)/4.),
        c*wd*3.,c*(pressure-.78)*5.,c*(r-.14)*3.,
        np.tanh((a-.5)*15.),np.tanh((a-1.18)*6.),np.tanh((slope-mean)*6.)*c,
        np.tanh((fut-.55)*6.),np.tanh((fut-1.20)*4.),(w-cprev)*1.6,
        np.tanh((fut-.51-1.12*w)*3.),(prior.obs[15]-o[15])*1.3])
    value=np.r_[z,.48*np.clip(additions,-2.5,2.5)]
    check(value.shape==(53,) and np.isfinite(value).all(),'feature shape')
    return value

def verify_extra(x,z,key,r,aux,program):
    uid,rs=aux
    seed=x['seed'];b=rs[key];u=unpack(uid,key,b['sha'])
    student34.identical(z,u)
    check(set(b['trials'])==set(program.ARMS),'partial panel')
    for a in program.ARMS:
        t=b['trials'][a]
        v=u['trials'][a]
        check(v is not None and t['status'] in ('MEASURED','UNCHANGED'),'missing early trial')
        check(all(t[h]==value for h,value in row(v).items()),'outcome receipt')
        change=student34.first_change(z,v)
        check(all(t[k]==v for k,v in change.items()) and
              (t['status']=='UNCHANGED')==(t['adv'] is None),'trial discrepancy')
        r['trials'][a]=t

def build(groups,ramp=True,memory=False):
    base,rows=mix36.inputs(groups)
    aux=improve37.material()
    seeds={r['seed']:r for r in rows}
    spec=dict(base=base,ramp=aux if ramp else None,coast=aux['coast'],memory=improve38.material() if memory else None)
    ids=mix36.sources(groups,base)
    ids['early_historical']=verified('early_historical')[0]
    clocks=clock(spec)
    beta=np.asarray(spec['coast']['coef'])
    for g in groups:
        uid,r=verified(g,True)
        subgroups=[]
        for mode,program in [('ramp',improve37),('memory',improve38)]:
            if not spec[mode]:continue
            side=mode+'_'+g
            panel=read(D/'runs'/side/'plan.json')
            extra=verified(side,True)
            ids[side]=extra[0]
            check(panel['group']==g and panel['module']==program.__name__ and panel['reference']==uid and
                  panel['binding']==buildid() and panel['files']==sweep35.signature(program.__name__) and panel['aux']==spec[mode],
                  'wrong conditional panel')
            check(panel['tasks']==program.coverage(g) and
                  set(extra[1])=={q['seed']+'_B'for q in panel['tasks']},'missing task')
            subgroups.append((extra,program))
        for x in population.cases(g):
            s=x['seed'];k=s+'_I'
            u=unpack(uid,k,r[k]['sha']);z=seeds[s]
            seq=u['decisions']
            for extra,program in subgroups:
                if s+'_B' in extra[1]:verify_extra(x,u,s+'_B',z,extra,program)
            z['inputs']={}
            z['menu']={}
            for j in sorted(set(clocks.values())):
                if j>=len(seq):continue
                p=at(seq[j]);prior=at(seq[j-1])
                opts=tuple(a for a,i in sorted(clocks.items()) if j==i and enabled(a,p))
                if not opts:continue
                z['inputs'][j]=features(p,prior,beta)
                z['menu'][j]=opts
                for a in opts:
                    trial=z['trials'][a]
                    check(trial['status'] in ('MEASURED','UNCHANGED'),'on-policy coverage')
                    check(trial['status']!='MEASURED' or
                           (trial['adv']==trial['G']-z['base']['G'] and trial['plan_s']>=j*48),'wrong label')
            exposed={k for a in z['menu'].values()for k in a}
            observed={k for k,v in z['trials'].items() if v['status']!='NOT_REACHED'}
            check(exposed==observed,'action set at deployment differs from training')
    return spec,rows,ids

def where(key,g):
    if key in improve38.ARMS:return 'memory_'+g
    if key in improve37.ARMS:return 'ramp_'+g
    if key in improve36.ARMS:return 'early_'+g
    return 'energy_'+g

def summary(rows):
    total=Counter()
    for r in rows:
        for j,opts in r['menu'].items():
            for a in opts:
                item=r['trials'][a]
                if item['status']=='UNCHANGED':group='unchanged'
                elif item['adv']>0:group='positive'
                elif item['adv']<0:group='negative'
                else:group='zero'
                total[(j,a,group)]+=1
    return [dict(tick=j,arm=k,**{a:total[(j,k,a)]for a in ('positive','negative','zero','unchanged')})
            for j,k in sorted(set((j,k) for j,k,s in total))]
