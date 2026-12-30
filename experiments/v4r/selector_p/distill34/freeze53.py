"""Three exploratory training diagnostics. No participation in the main selection."""
from bench import *
import evaluate34 as ev
SPEC={'late768':('hold460',16),'prior768':('rule460',16),'late864':('hold460',18)}

def assemble(name):
    src,t=SPEC[name]
    a=ev.artifact('physical')
    b=ev.artifact(src)
    check(a['entry']=='schedule39' and b['entry']=='defer39','wrong family')
    check(b['policy']['mode']=='defer' and b['policy']['early']==[],'early path')
    check(b['binding']==a['binding'] and all(a['training'].get(k)==v for k,v in b['training'].items()),'unmatched fit data')
    p=dict(priority=a['policy'],extra=b['policy']['controller'],start=t)
    parent=dict(role='supplementary research only; cannot be evaluated on the locked audit',
             earlier=digest(a),additional=digest(b),study=sha((D/'LATE53_ZH.md').read_bytes()),
             generation=sha(Path(__file__).read_bytes()))
    return p,sorted(set(a['modules'])|set(b['modules'])|{'late39'}),a['training'],parent

def check_pair():
    import ablation50
    a,b=ev.artifact('late768'),ev.artifact('prior768')
    check(a['policy']['priority']==b['policy']['priority'] and a['policy']['start']==b['policy']['start']==16,'priority')
    ablation50.verify_model('hold460')
    u,v=a['policy']['extra'],b['policy']['extra']
    check(u['algorithm']=='increment' and v['algorithm']=='rule' and u['spec']==v['spec'] and
          u['scope']==v['scope']=='wide' and not v['heads'],'unpaired learner')
    z=ev.artifact('late864')
    check(z['policy']==dict(a['policy'],start=18),'delay')

if __name__=='__main__':
    for key in SPEC:
        p,modules,inputs,desc=assemble(key)
        b=ev.freeze(key,p,'late39',modules,inputs,desc)
        print(key,b['policy_sha'])
    check_pair()
