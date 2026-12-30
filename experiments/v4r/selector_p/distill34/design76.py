"""Non-deployable research design and transport checks. No cached outcomes in actors."""
from bench import *
import pulse76, population, panel54, attribution56, re

ROOT=D/'reports'/'stage76'

def scout():
    x=readt(D/'reports/casebook59_confirm/cases.csv')
    y={r['seed']:r for r in population.cases('confirm')}
    check(len(x)==len(y)==1088,'wrong archive')
    exceptional=[r for r in x if r['class_name'] in ('missed_common','missed_teacher_only')]
    check(len(exceptional)==8,'wrong missed union')
    others=[r for r in x if r['J_violation']=='1' and r not in exceptional]
    check(len(others)==1,'wrong safety context')
    # Match positives on target coordinates only. For each failure take a
    # maintained hit and a new hit recovered by J. No coordinates in control.
    probes=[]
    for r in exceptional:
        for group in ('retained','recovered'):
            choices=[s for s in x if s['J_hit']=='1' and int(s['I_hit'])==int(group=='retained')
                     and s not in probes]
            def distance(u):
                return (((float(u['target_km'])-float(r['target_km']))/12.5)**2+
                   ((float(u['target_mps'])-float(r['target_mps']))/25.)**2,u['seed'])
            probes.append(min(choices,key=distance))
    cases=[y[r['seed']]for r in exceptional+others+probes]
    roles={r['seed']:r['class_name']for r in exceptional+others}
    roles.update({r['seed']:('retained' if r['I_hit']=='1'else 'recovered')for r in probes})
    data=readt(D/'reports/attribution56/cases.csv')
    old={(r['seed'],r['role']):int(r['hit'])for r in data}
    lost=[r for r in attribution56.generate() if not old[r['seed'],'confirm'] and
          all(old[r['seed'],k]for k in ('physical','ruletime'))]
    check(len(lost)==1,'extra control')
    cases+=lost; roles[lost[0]['seed']]='ablation_loss'
    check(len(cases)==len(roles)==26,'diagnostic tasks')
    pack=plan('scout',cases,pulse76.menu(),'Post hoc diagnostic only. Never use these cases for estimation or training.')
    save(ROOT/'scout_groups.json',roles)
    return pack

def plan(tag,tasks,arms,role,**kw):
    check(len(tasks)==len({t['seed']for t in tasks}) and len(arms)==len(set(arms)),'duplicates')
    return dict(version='P76-1',name=tag,parent=pulse76.FROZEN,tasks=[normalized(t)for t in tasks],
                arms=arms,role=role,**kw)

def population_check():
    older=population.old()+panel54.generate()+attribution56.generate()
    for k in population.LEARN+population.DEVELOP+population.TEST:older+=population.cases(k)
    return older

def fresh(start,rep,grid=None):
    g=read(population.BASE/'index.json')['grid']
    use=sorted(g if grid is None else grid)
    check(len(g)==136 and len(set(use))==len(use) and set(use)<=set(g),'task grid')
    rng=np.random.default_rng([20261230,start])
    tasks=[]
    for _ in range(rep):
        for cell in rng.permutation(use):
            i,j=map(int,re.fullmatch(r'x(-?\d+)y(-?\d+)',cell).groups())
            u,v=rng.uniform(size=2)
            s=str(start+len(tasks))
            tasks.append(normalized(dict(seed=s,task='cv17_fit_'+s+'_0',tile=str(cell),split='fit',
                   target_range_km=round(2187.5+12.5*(i+u),8),target_speed_mps=round(1325+25*(j+v),8))))
    panel54.independent(tasks,population_check())
    return tasks

def register(spec):
    name=spec['name']
    check(re.fullmatch('[a-z][a-z0-9_]+',name),'bad stage')
    save(ROOT/(name+'.json'),spec)
    print(name,len(spec['tasks']),len(spec['arms']),digest(spec))
if __name__=='__main__':
    check(sys.argv[1:] == ['scout'],'use a specified registered phase')
    register(scout())
