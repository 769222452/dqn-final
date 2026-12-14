"""Isolated test fixtures. Never stored in training output."""
from fit import *
import unittest
from tempfile import TemporaryDirectory
from copy import deepcopy

def fixture(seed=17):
    rng=np.random.default_rng(seed)
    samples=[];groups=[];targets=[];states=[]
    for n in range(12):
        u=np.tile(pc.U0,(3,1))
        u[:,0:3]+=rng.normal(size=(3,3))*.01
        x=rng.normal(size=(3,30));x[:,-6:]=np.vstack([pc.U0,u[:2]])
        x[:,[15,22]]=0.
        samples.append((f'r0_ld_{88600+n}_F',x,u))
        groups.append(f'ld_{88600+n}')
        targets.append(u.copy());states.append(np.array(['ACCEPTED_IMPROVEMENT']*3))
    hist=[dict(seeds=[88600,88611])]
    m=pc.fit_policy(samples,teacher_model(),certifier_q_margin=Q,seed=17,hidden=48,cfg=dict(pc.TRAIN,steps=4,eval_every=2),
        fit_identity=dict(geometry_lock=LOCK,plan_data=hist,id=content_hash(hist),repeated_scenarios=True),
        training_targets=targets,label_statuses=states,scenario_groups=groups)
    return pc.verify_policy(read_from_bytes(encode(m)),cfg=CFG)
def read_from_bytes(b):return json.loads(b.decode('utf-8'))
class TestFixed(unittest.TestCase):
    def test_cohorts(self):
        a=cases('train');b=cases('dev')
        self.assertFalse({c['scenario_id'] for c in a}&{c['scenario_id'] for c in b})
        self.assertRaises(ValueError,cases,'test')
        self.assertRaises(ValueError,audit.validate_manifest,a+[a[4]],[PC])
        self.assertEqual(len(a),len(b))
    def test_zero_and_negative(self):
        self.assertRaises(ValueError,locked_plan,[1]*6)
        self.assertRaises(ValueError,locked_plan,[np.nan]*3+[0]*3)
        self.assertTrue((locked_plan(pc.U0)[3:]==0).all())
    def test_selection(self):
        hist=[dict(development_hits=100,development_mean_G=g,generation=i) for i,g in enumerate([.3,.4,.4,.2],1)]
        self.assertEqual(choose(hist)['generation'],2)
        u=[dict(development_hit_rate=.3,internal_validation_error=.5,normalized_policy_difference=0.) for _ in range(8)]
        self.assertEqual(decision(u[:7])['status'],'INSUFFICIENT_EVIDENCE')
        self.assertEqual(decision(u)['status'],'EMPIRICALLY_STABLE')
    def test_student_deploy(self):
        m=fixture()
        self.assertEqual(len(m['holdout_scenarios']),3)
        m2=deepcopy(m);m2['seed']=23
        self.assertRaises(ValueError,pc.verify_policy,m2,cfg=CFG)
        self.assertRaises(SystemExit,paired._refuse_fit_overlap,[{'scenario':{'seed':88600}}],{'policy':m})
        if os.getenv('V4R_LOCAL_SIM')!='1':return
        c=paired.cases_for(89002,89002)[0]
        env=FixedFlight(c)
        obj=Student(env,m)
        for i in range(5):
            env.step(obj.action(env))
            self.assertEqual(env.n_switches,0)
            self.assertEqual(env.w_cur,0.)
            self.assertTrue((obj.u[3:]==0).all())
        self.assertEqual(obj.cycles,2)
        self.assertEqual(len(env.log),20)
        self.assertEqual(env.t,60.)
        self.assertRaises(ValueError,Student,env,m2)
    def test_storage(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'record.json'
            save(p,{'x':1});save(p,{'x':1})
            self.assertRaises(ValueError,save,p,{'x':2})
            self.assertRaises(ValueError,save,p,{'x':float('inf')})
            self.assertEqual(read(p),{'x':1})
if __name__=='__main__':unittest.main(verbosity=2)
