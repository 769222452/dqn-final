"""Binding and replay of the autonomous update. No evaluation labels enter it."""
import re
import os
from . import coverage_design as grid, curriculum_source as source
if os.environ.get("ADAPTIVE17_OPEN") == "1":
    from . import open_design as grid
from . import return_lineage, return_batch, return_actor, return_memory
from .contract import c, check, digest, np, pc
from target_rl.joint_plan import nearest_index

SPEC = dict(schema='adaptive17/hybrid/open/5' if return_batch.OPEN else 'adaptive17/hybrid/1',
            selection=return_batch.SPEC,
            lineage=return_lineage.SPEC, update=return_actor.SPEC,
            order=['collect','paired_return','dagger_hold_selection','actor_update','paired_admission'],
            max_flights=grid.MAX_FLIGHTS+grid.ROUNDS*return_batch.MAX_EXTRA)
if return_batch.OPEN:
    from . import return_guard, return_panel, return_rescue
    SPEC.update(rescue_retests=return_memory.SPEC,
                retention=return_guard.SPEC, screen=return_panel.SPEC,
                paired_rescue=return_rescue.SPEC,
                max_flights=SPEC['max_flights']+
                (3*return_panel.N+return_rescue.SPEC['max_flights'])*grid.ROUNDS)
    SPEC['order'].insert(-1,'paired_fit_rescue')
    SPEC['order'].insert(-1,'paired_imitation_screen')


def binding(parent, experiment, g, hybrid):
    """The data parent advances on rejection. The weights may roll back."""
    batch, actor, decisions = (hybrid[k] for k in ('batch','actor','decisions'))
    r = g-grid.ORIGIN
    check(1<=r<=grid.ROUNDS and len(decisions)==r-1 and
          batch['experiment']==experiment and batch['round']==r, 'wrong return experiment')
    retained = latest = source.MODEL
    receipts = []
    for i,d in enumerate(decisions,1):
        check(d['generation']==i and d['champion_before']==retained and
              d['lineage']==return_lineage.parents(decisions[:i-1],latest,retained),
              'return history drift')
        latest = d['candidate']
        if d['gate']['accepted']:
            retained = latest
        check(d['champion_after']==retained,'return admission lineage')
        receipts.append(d['returns']['evidence'])
    old = parent['fit_identity']
    check(parent['sha256']==latest and old['generation']==g-1
          and (r==1 or old['experiment']==experiment)
          and old.get('return_learning',{}).get('receipts',[])==receipts,
          'wrong return data parent')
    lineage = return_lineage.parents(decisions,latest,retained)
    check(actor['sha256']==lineage['weights_from']==batch['actor']==lineage['collector'],
          'wrong return collector')
    pc.verify_policy(actor,cfg=c.CFG)
    check(all(actor[k]==parent[k] for k in ('schema','seed','drag_model','certifier_q_margin',
          'obs_mean','obs_std','delta','bounds','phases','cycle_s')),'incompatible weight parent')
    m=batch['summary'].get('memory')
    check((m is not None)==return_batch.OPEN and ('memory' in batch)==return_batch.OPEN,
          'wrong retest protocol')
    if m is not None:
        prev=decisions[-1]['returns']['summary']['memory']['after'] if decisions else digest([])
        check(digest(batch['memory'])==m['sha256']
              and prev==m['before']==batch['memory']['before']
              and m['after']==batch['memory']['after'], 'broken memory lineage')
    check(re.fullmatch('[0-9a-f]{64}',batch['evidence']) and batch['evidence'] not in receipts
          and digest(batch['examples'])==batch['examples_sha256']
          and len(batch['examples'])==batch['summary']['trainable']+(m['trainable'] if m else 0),
          'wrong advantage evidence')
    return dict(protocol=digest(SPEC),lineage=lineage,receipts=receipts+[batch['evidence']],
                examples=batch['examples_sha256'],summary=digest(batch['summary']))


def validate_visits(history, generation, batch):
    """Bind fresh visits and current-actor retests separately; both must be fit-only."""
    visits = {x['case']['case_id']:x for x in history
              if x['generation']==generation and x['split']=='fit' and x['case']['split']=='fit'}
    examples=batch['examples']
    if 'memory' in batch:
        prior={x['case']['case_id']:x for x in history
               if grid.ORIGIN<x['generation']<generation and x['split']=='fit'}
        return_memory.validate_sources(prior,batch,generation,current=visits)
        examples=examples[:batch['summary']['trainable']]
    for ex in examples:
        p = visits.get(ex['case_id'])
        j = ex['index']
        check(p is not None and type(j) is int and 0<=j<len(p['student']['plans']),
              'advantage outside current fit')
        d = p['student']
        check(d['row']['controller']['policy_sha256']==batch['actor'] and
              ex['obs']==d['labels'][j][0] and ex['base']==d['plans'][j][1] and
              ex['prev']==(d['plans'][j-1][1] if j else None) and
              0<abs(ex['advantage'])<=5,'stale advantage state or reward')


def protection(history, generation, batch):
    if return_batch.OPEN:
        return return_guard.materialize(history, generation, batch)
    return None


def improve(head, weights, mu, sd, batch, *, protection=None, joint=None):
    pairs = [e for e in batch['examples'] if (e['index']==0)==(head=='plan')]
    check((protection is None)==(joint is None), 'incomplete retention context')
    w,trace=return_actor.improve(head,weights,mu,sd,pairs,retention=protection,joint=joint)
    if joint is not None:
        joint.commit(head,w)
    return w,trace


def effect(head, before, after, mu, sd, history, generation):
    """Immediate requests at fixed fit observations, not closed-loop trajectories."""
    probes = [label[0] for p in history if p['generation']==generation and p['split']=='fit'
              for j,label in enumerate(p['student']['labels']) if (j==0)==(head=='plan')]
    counts=dict(states=len(probes),active_w_bin_changes=0,active_q_ratio_changes=0)
    if not probes or before==after:
        return counts
    obs=np.asarray(probes,float)
    lo,hi=pc.bounds(c.CFG)
    from .arm import FIXED
    if FIXED:
        hi=hi.copy()
        hi[3:]=0.
    levels=c.CFG['actions']['morph_levels']
    def retained(weights):
        z=pc.forward([np.asarray(w,float) for w in weights],(obs-mu)/sd)[0]
        if head=='plan':
            return pc.squash(z,lo,hi)
        return np.clip(obs[:,-6:]+pc.squash(z,-pc.DELTA,pc.DELTA),lo,hi)
    for x,a,b in zip(obs,retained(before),retained(after),strict=True):
        phase=pc.phase(x[3]*1200.,pc.SPEC['phases'])
        counts['active_w_bin_changes']+=int(nearest_index(levels,a[3+phase])!=
                                              nearest_index(levels,b[3+phase]))
        q=[pc.cap_q_ratio(u,3,1.+.1*x[6],c.Q)[phase] for u in (a,b)]
        counts['active_q_ratio_changes']+=int(abs(q[0]-q[1])>1e-12)
    return counts


def audit(parent, experiment, g, hybrid, candidate, diag, history):
    """Replay the cheap weight update even when resuming from a sealed fit."""
    check(candidate['fit_identity']['return_learning']==binding(parent,experiment,g,hybrid),
          'changed return metadata')
    current=sorted((p for p in history if p['generation']==g),key=lambda p:p['case']['case_id'])
    records=[digest([p['case'],p['split'],p['cell'],hybrid['actor']['sha256'],
                     p['teacher']['row']['hit'],p['student']['row']['hit'],
                     p['student']['plans'],p['student']['labels']]) for p in current]
    check(digest(records)==candidate['fit_identity']['plan_data'][-1],'changed latest training data')
    retention=protection(current,g,hybrid['batch'])
    joint=None
    if retention is not None:
        baseline, proof=return_guard.blend(hybrid['actor'],diag['raw_imitation_heads'],retention)
        check(baseline==diag['imitation_heads'] and proof==diag['retention'] and
              digest(proof)==candidate['fit_identity']['retention'], 'imitation retention mismatch')
        joint=return_guard.Joint(retention,hybrid['actor'],baseline)
    for head in ('plan','correction'):
        before = diag['imitation_heads'][head]
        mu,sd = pc.feature_scale(candidate,initial=head=='plan')
        new,info = improve(head,before,mu,sd,hybrid['batch'],protection=retention,joint=joint)
        info['fit_probes']=effect(head,before,new,mu,sd,current,g)
        check(candidate[head+'_diagnostics']==diag[head] and
              diag[head]['initialized_from']==digest(hybrid['actor'][head+'_head'])
              and candidate[head+'_head']==new and candidate['return_updates'][head]==info
              and diag['return_updates'][head]==info,
              'return weight replay or initialization mismatch')
