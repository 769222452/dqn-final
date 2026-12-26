"""Exercise the real fit/serialization and rollback paths on synthetic visits."""
from copy import deepcopy
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import curriculum_source as source, coverage_design as grid, learn, space
from . import return_learning as rl, return_lineage
from .contract import c, pc, digest
from .test_learn import EXPERIMENT, history, visit

NEW='b'*64


def fixture(i, split, actor, generation, teacher=True):
    x=visit(i,split,teacher,parent=actor,generation=generation)
    x.update(cell='fast1',tile=grid.CELLS['fast1']['tiles'][0])
    if not teacher:
        x['student']['row'].update(hit=False,G=-.5,dD_km=10.,
                                   range_km=x['case']['target']['range_km']+10.,
                                   failure_category='COMPLETED_MISS')
    return x


def bundle(events,actor,miss,r):
    d=miss['student']
    examples=[]
    for j,k in [(0,3),(1,0)]:
        base=d['plans'][j][1]
        u=list(base)
        u[k]+=.04
        examples.append(dict(case_id=miss['case']['case_id'],index=j,obs=d['labels'][j][0],
                             prev=None if j==0 else d['plans'][j-1][1],base=base,action=u,
                             advantage=.5))
    batch=dict(actor=actor['sha256'],experiment=NEW,round=r,examples=examples,
               examples_sha256=digest(examples),summary=dict(trainable=2),
               evidence=digest([r,examples]))
    if rl.return_batch.OPEN:
        batch['memory']=dict(rows=[],added=[],before=digest([]),after=digest([]))
        batch['summary']['memory']=dict(before=digest([]),after=digest([]),
                                        sha256=digest(batch['memory']),trainable=0)
    return dict(batch=batch,actor=actor,decisions=events.copy())


@skipUnless(space.CENTER_ONLY, 'requires center profile')
class ReturnTraining(TestCase):
    def setUp(self):
        spec=deepcopy(learn.SPEC)
        spec['dagger']['steps']=spec['bc']['steps']=3
        spec['optimizer'].update(eval_every=1,batch=16)
        def use(obj,k,v):
            m=patch.object(obj,k,v)
            m.start()
            self.addCleanup(m.stop)
        use(learn,'SPEC',spec)
        data=history()
        for p in data:p['cell']='r00v00'
        bc=learn.fit(data,None,0,EXPERIMENT)[0]
        for i in range(1,12):
            for j,s in enumerate(('fit','hold')):
                data.append(dict(visit(6+i*2+j,s,parent=bc,generation=i),cell='r00v00'))
        self.root=learn.fit(data,bc,11,EXPERIMENT)[0]
        use(source,'MODEL',self.root['sha256'])
        use(source,'SEQ_ID',EXPERIMENT)
        self.data=data

    def test_rejected_iterates_do_not_erase_valid_samples(self):
        ledger=self.root
        events=[]
        for r in range(1,5):
            g=11+r
            parents=return_lineage.parents(events,ledger['sha256'],self.root['sha256'])
            actor=self.root if r==4 else ledger
            miss=fixture(100+r,'fit',actor,g,False)
            self.data.extend([miss,fixture(200+r,'fit',actor,g),fixture(300+r,'hold',actor,g)])
            hybrid=bundle(events,actor,miss,r)
            model,d=learn.fit(self.data,ledger,g,NEW,import_center=(EXPERIMENT,source.MODEL) if r==1 else None,
                              hybrid=hybrid,region_area=grid.AREA)
            rl.audit(ledger,NEW,g,hybrid,model,d,self.data)
            self.assertEqual([v['used'] for v in d['visits']],[0,25,25])
            for head in learn.HEADS:
                update=d['return_updates'][head]
                self.assertEqual(update['n'],1)
                self.assertTrue(update['changed'])
                self.assertEqual(update['fit_probes']['states'],2 if head=='plan' else 48)
                self.assertEqual(d[head]['initialized_from'],digest(actor[head+'_head']))
                self.assertEqual(update['after_sha256'],digest(model[head+'_head']))
            self.assertEqual(d['collectors'][str(g)],actor['sha256'])
            meta=model['fit_identity']
            self.assertEqual(meta['plan_data'][:-1],ledger['fit_identity']['plan_data'])
            self.assertEqual(len(meta['return_learning']['receipts']),r)
            self.assertEqual(meta['return_learning']['lineage']['rollback'],r==4)
            if r==4:
                self.assertNotEqual(ledger['sha256'],actor['sha256'])
                with self.assertRaises(ValueError):
                    rl.binding(ledger,NEW,g,dict(hybrid,actor=ledger))
                wrong=deepcopy(self.data)
                wrong[-6]['student']['labels'][0][0][4]+=.1
                with self.assertRaisesRegex(ValueError,'training history changed'):
                    learn.fit(wrong,ledger,g,NEW,hybrid=hybrid,region_area=grid.AREA)
                changed=deepcopy(d)
                changed['imitation_heads']['plan'][-1][1]+=.1
                with self.assertRaises(ValueError):rl.audit(ledger,NEW,g,hybrid,model,changed,self.data)
                changed=deepcopy(self.data)
                changed[-1]['student']['labels'][0][0][4]+=.1
                with self.assertRaises(ValueError):rl.audit(ledger,NEW,g,hybrid,model,d,changed)
            events.append(dict(generation=r,lineage=parents,candidate=model['sha256'],
                               champion_before=source.MODEL,champion_after=source.MODEL,
                               gate=dict(accepted=False,reasons=['REJECT']),
                               returns=dict(evidence=hybrid['batch']['evidence'],
                                            summary=hybrid['batch']['summary'])))
            ledger=model

    @skipUnless(rl.return_batch.OPEN, 'requires OPEN')
    def test_retention_fit_replay_and_tampered_unblended_weights(self):
        fit=fixture(40,'fit',self.root,12,False)
        hit=fixture(41,'fit',self.root,12)
        hit['student']=visit(41,'fit',False,parent=self.root,generation=12)['student']
        self.data.extend([fit,hit,fixture(42,'hold',self.root,12)])
        hybrid=bundle([],self.root,fit,1)
        model,d=learn.fit(self.data,self.root,12,NEW,import_center=(EXPERIMENT,source.MODEL),
                          hybrid=hybrid,region_area=grid.AREA)
        self.assertEqual(d['retention']['cases'],1)
        rl.audit(self.root,NEW,12,hybrid,model,d,self.data)
        for key in ('raw_imitation_heads','imitation_heads'):
            altered=deepcopy(d)
            altered[key]['plan'][-1][0]+=.01
            with self.assertRaises(ValueError):
                rl.audit(self.root,NEW,12,hybrid,model,altered,self.data)

    def test_do_not_accept_holdout_or_stale_pairs(self):
        fit=fixture(40,'fit',self.root,12,False)
        hold=fixture(41,'hold',self.root,12)
        batch=bundle([],self.root,fit,1)['batch']
        for key,value in [('case_id',hold['case']['case_id']),('case_id','unknown'),
                          ('advantage',0),('advantage',float('nan')),('base',[0]*6)]:
            bad=deepcopy(batch)
            bad['examples'][0][key]=value
            with self.assertRaises(ValueError):rl.validate_visits([fit,hold],12,bad)
        with self.assertRaises(ValueError):rl.validate_visits([fit,hold],13,batch)

    def test_zero_signal_equals_same_dagger_checkpoint(self):
        fit=fixture(40,'fit',self.root,12,False)
        self.data.extend([fit,fixture(41,'hold',self.root,12)])
        hybrid=bundle([],self.root,fit,1)
        hybrid['batch'].update(examples=[],examples_sha256=digest([]))
        hybrid['batch']['summary']['trainable']=0
        opts=dict(import_center=(EXPERIMENT,source.MODEL),region_area=grid.AREA)
        before,_=learn.fit(self.data,self.root,12,NEW,**opts)
        model,d=learn.fit(self.data,self.root,12,NEW,hybrid=hybrid,**opts)
        for h in learn.HEADS:
            self.assertFalse(d['return_updates'][h]['changed'])
            self.assertEqual(model[h+'_head'],before[h+'_head'])
        self.assertNotEqual(model['sha256'],before['sha256'])
        pc.verify_policy(model,cfg=c.CFG)
