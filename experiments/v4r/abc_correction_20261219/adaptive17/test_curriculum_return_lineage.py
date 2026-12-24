"""Synthetic admission / replay tests. No simulator or test data are used."""
import csv
import io
from copy import deepcopy
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import contract as t, coverage_design as plan, coverage_report as report
from . import curriculum_source as source, return_lineage as lineage, space


def metrics(n, hits=0):
    return dict(n=n, hits=hits, mean_G=hits/n, failed=0, physical=0)


def synthetic(accept=(), hybrid=True):
    """Generate complete ledgers with the same learning budget but no frontier expansion."""
    d=plan.depths()
    prior=plan.PRIOR.copy()
    latest=champion=source.MODEL
    history=[]
    for r in range(1,plan.ROUNDS+1):
        fit=plan.allocate(d,r,'fit',prior)
        n=sum(plan.allocate(d,r,'admit',prior).values())
        weights=lineage.parents(history,latest,champion)
        actor=weights['collector'] if hybrid else latest
        gate=dict(accepted=r in accept, reasons=[] if r in accept else ['NO_RETURN_GAIN'],
                  rescued=int(r in accept), lost=0, parent_metrics=metrics(n),
                  candidate_metrics=metrics(n,int(r in accept)))
        tiles={k:{} for k in plan.TILES}
        for k,v in fit.items():
            prior[k]+=v
            for i,z in enumerate(plan.CELLS[k]['tiles']):
                tiles[z]={'fit':v//plan.AREA[k]+int(i<v%plan.AREA[k])}
        stats={k:metrics(v) for k,v in fit.items()}
        core=metrics(sum(fit[k] for k in plan.CENTER))
        nxt,blocks=plan.expansion(d,r,core,stats)
        latest=t.digest(['candidate',r])
        event=dict(generation=r, fit_generation=plan.ORIGIN+r, depths=d, next_depths=nxt,
                   collector=actor, candidate=latest, champion_before=champion,
                   progression_model=champion, gate=gate, collector_metrics=metrics(plan.FIT+plan.HOLD),
                   new_flights=2*(plan.FIT+plan.HOLD+n)+plan.FIT*int(actor!=champion),
                   tiles=tiles, fit_metrics=stats, fit_totals=prior.copy(), core_fit=core,
                   blockers=blocks, coverage=[dict(region=k,fit=v,total_fit=prior[k]) for k,v in fit.items()])
        if hybrid:
            event.update(lineage=weights,returns=dict(flights=79,evidence=t.digest(['returns',r]),
                         summary=dict(references=16,branches=63,skipped=1,positive=6,negative=2,zero=55,
                                      trainable=7,rescued=3,lost=1),
                         updates=dict(plan={},correction={})))
            event['new_flights']+=79
        if gate['accepted']:
            champion=latest
        event['champion_after']=champion
        history.append(event)
        d=nxt
    frozen=dict(accepted=list(accept),models=dict(champion=champion),depths=d,applied=champion,
                teacher_sha=t.c.teacher_model()['sha256'],history_sha=t.digest(history))
    if hybrid:
        frozen['hybrid']=True
        from . import return_learning
        frozen['return_protocol']=t.digest(return_learning.SPEC)
    return history,frozen


@skipUnless(space.CENTER_ONLY,'requires center profile')
class ReturnLineageTests(TestCase):
    def test_receipts_and_protocol(self):
        history,frozen=synthetic()
        with self.assertRaises(ValueError):
            report.validate_history(history,dict(frozen,return_protocol='1'*64))
        history[1]['returns']['evidence']=history[0]['returns']['evidence']
        self.invalid(history,frozen)

    def test_rollback_uses_retained_weights_and_all_data(self):
        history,frozen=synthetic()
        rounds,_=report.validate_history(history,frozen)
        self.assertEqual([h['generation'] for h in history if h['lineage']['rollback']],[4,7,10])
        self.assertEqual([h['lineage']['rejected_before'] for h in history[:7]],[0,1,2,3,1,2,3])
        for r in (4,7,10):
            row=history[r-1]
            self.assertEqual(row['lineage']['ledger_parent'],history[r-2]['candidate'])
            self.assertEqual(row['lineage']['weights_from'],source.MODEL)
            self.assertEqual(row['collector'],source.MODEL)
            self.assertEqual(sum(row['fit_totals'].values()),sum(plan.PRIOR.values())+r*plan.FIT)
            self.assertEqual(rounds[r-2]['flights']-rounds[r-1]['flights'],plan.FIT)
        lines=[]
        table=report._return_report(history,lines)
        rows=list(csv.DictReader(io.StringIO(table.decode())))
        self.assertEqual(len(rows),plan.ROUNDS)
        self.assertEqual(rows[3]['rollback'],'True')
        self.assertEqual(rows[3]['evidence'],history[3]['returns']['evidence'])

    def test_acceptance_resets_streak_and_resume_from_accepted_model(self):
        history,frozen=synthetic((3,7))
        report.validate_history(history,frozen)
        self.assertEqual([h['generation'] for h in history if h['lineage']['rollback']],[7,11])
        for i in (3,7):
            self.assertEqual(history[i]['lineage']['rejected_before'],0)
            self.assertEqual(history[i+3]['collector'],history[i-1]['candidate'])
        for i in range(1,plan.ROUNDS):
            previous=history[i-1]
            resumed=lineage.parents(history[:i],previous['candidate'],previous['champion_after'])
            self.assertEqual(history[i]['lineage'],resumed)
        with self.assertRaises(ValueError):
            lineage.parents(history[:3],history[1]['candidate'],history[2]['candidate'])
        with self.assertRaises(ValueError):
            lineage.parents([{'gate':{'accepted':False,'reasons':[]}}],source.MODEL,source.MODEL)

    def test_validator_detects_forged_reset_independently(self):
        history,frozen=synthetic()
        for key,value in [('ledger_parent',source.MODEL),('weights_from',history[2]['candidate']),
                          ('rollback',1),('rejected_before',2)]:
            with self.subTest(key=key):
                bad=deepcopy(history)
                bad[3]['lineage'][key]=value
                self.invalid(bad,frozen)
        wrong=history[2]['candidate']
        history[3]['lineage'].update(collector=wrong,weights_from=wrong,rollback=False)
        history[3].update(collector=wrong,new_flights=history[3]['new_flights']+plan.FIT)
        with patch.object(lineage,'parents',return_value=history[3]['lineage']):
            self.invalid(history,frozen)

    def test_reject_mixed_modes_or_incomplete_receipts(self):
        history,frozen=synthetic()
        old,original=synthetic(hybrid=False)
        report.validate_history(old,original)
        self.invalid(old,dict(original,hybrid=True))
        self.invalid(history,dict(frozen,hybrid=False))
        self.invalid(history,dict(frozen,hybrid=1))
        for key in ('returns','lineage'):
            bad=deepcopy(history)
            del bad[4][key]
            self.invalid(bad,frozen)
        for key,value in [('flights',80),('evidence','broken'),('updates',{'plan':{}})]:
            bad=deepcopy(history)
            bad[4]['returns'][key]=value
            self.invalid(bad,frozen)
        history[3]['new_flights']+=plan.FIT
        self.invalid(history,frozen)

    def test_return_denominator_counts_zero_advantages_and_skips(self):
        record=dict(flights=16,evidence=t.digest('empty'),updates={'plan':{},'correction':{}},
                    summary=dict(references=16,branches=0,skipped=64,positive=0,negative=0,
                                 zero=0,trainable=0,rescued=0,lost=0))
        self.assertEqual(report._return_count(record),16)
        record['summary'].update(branches=64,skipped=0,zero=64)
        record['flights']=80
        self.assertEqual(report._return_count(record),80)
        for k,val in [('positive',1),('references',15),('branches',65),('zero',-1),
                      ('skipped',False),('negative',-1),('trainable',1)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                report._return_count(dict(record,summary={**record['summary'],k:val}))

    def test_return_updates_match_eligible_pairs_and_weight_changes(self):
        history,_=synthetic()
        event=history[0]
        rec=event['returns']
        rec['summary'].update(eligible_by_head={'plan':7},
                              selected={'both_miss':12,'student_hit':2,'teacher_only':2},
                              statuses={'used':7,'unchanged':1,'zero':55,'unsafe_winner':1},
                              branch_categories={'COMPLETED_HIT':17,'COMPLETED_MISS':46})
        for head in ('plan','correction'):
            changed=head=='plan'
            rec['updates'][head]=dict(head=head,n=7 if changed else 0,changed=changed,
                                      before_sha256='a'*64,after_sha256=('b' if changed else 'a')*64)
        self.assertEqual(report._return_count(rec),79)
        lines=[]
        report._return_report([event],lines)
        self.assertIn('初始计划头实际接受回报更新 1 轮',''.join(lines))
        for k,value in [('n',2),('changed',False),('after_sha256','a'*64),('head','unknown')]:
            bad=deepcopy(rec)
            bad['updates']['plan'][k]=value
            with self.subTest(k=k), self.assertRaises(ValueError):
                report._return_count(bad)
        rec['summary']['lost']=3
        with self.assertRaises(ValueError):
            report._return_count(rec)

    def invalid(self,history,frozen):
        # Rehash the edited list to exercise semantic checks, not just the outer checksum.
        with self.assertRaises(ValueError):
            report.validate_history(history,dict(frozen,history_sha=t.digest(history)))
