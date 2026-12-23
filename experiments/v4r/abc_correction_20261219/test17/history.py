"""Recompute the pre-experiment diagnosis from the historical 39777844 records.

Run from the study root with python -B -m test17.history. Only official 'zero'
and 'route' receipts are read. No simulator or controller is executed.
"""
import csv
import io
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from gates17.confirm_check import CO, D, CONF
from gates17.audit import read, load, digest, file_sha256, check, compare

OUT = Path(os.environ['TEST17_ROOT']) / 'review'
ARMS = ('zero', 'route')
FOCUS = (45596057, 45596098, 45596189)
SELECTED = {i for k in FOCUS for i in (k, k ^ 1)}


def emit(name, data):
    path = OUT / name
    if path.exists():
        check(path.read_bytes() == data, 'existing file differs: ' + name)
        return
    with path.open('xb') as out:
        out.write(data)


def table(name, rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    emit(name, buf.getvalue().encode('utf-8-sig'))


def at(d, t):
    if not t:
        return d['gate']['lift'][-1]
    step = d['steps'][t // 3 - 1]
    check(step[:2] == [t-3, t], 'step alignment')
    return step[2:6]


def projection(d, t, cfg):
    """ChainFlight.desired_cl from logged pre-step observations at 48 s intervals."""
    h, v, gamma, s = at(d, t)
    if t == 1200:
        return {}
    tm, x, _ = d['trace'][t // 48]
    ex = d['execution'][t // 3]
    req = d['requests'][t // 12]
    check(tm == ex['t'] == req['t'] == t, 'clock mismatch')
    check(abs(x[0]*10000+40000-h)<1e-7 and abs(x[1]*800+2400-v)<1e-7 and abs(x[2]*.1-gamma)<1e-9,
          'inconsistent observation')
    lim = cfg['mission']['limits']
    p = cfg['protection']
    vehicle = cfg['vehicle']
    qmax = lim['dynamic_pressure_pa_max']
    q = (.9+.1*x[7])*qmax
    khat = 1+.05*x[8]
    kl = min(max(khat,.7),1.3) if p['use_lift_estimate'] else 1.
    atm = cfg['atmosphere']
    r = atm['R_earth']+h
    g = atm['g0']*(atm['R_earth']/r)**2
    level = vehicle['mass_kg']*(g-v*v/r)/(q*vehicle['reference_area_m2'])/kl
    demanded = ex['cl_target']-cfg['execution']['kg']*gamma
    guard = level*(1+p['kp']*(q/(p['q_ratio']*qmax)-1))-p['kg']*gamma
    source = 'pressure' if guard>demanded else 'request'
    floor = p['floor_buffer_m']
    edge = lim['altitude_m'][0]+floor
    if floor>0 and h<edge:
        floor_cl = level*(1+p['floor_gain']*(edge-h)/floor)-p['kg']*gamma
        if floor_cl>max(demanded,guard):
            source = 'altitude'
        guard = max(floor_cl,guard)
    low, high = cfg['actions']['cl_clip']
    desired = min(max(guard,demanded,low),high)
    return dict(q_kPa=q/1e3, lift_hat=khat, drag_hat=1+.05*x[9], rho_ratio=1+.1*x[6],
                forecast_age=x[17], forecast_ok=x[18], predicted_dD_km=100*x[13], predicted_dV_mps=100*x[14],
                requested_w=req['requested_w'], target_cl=ex['cl_target'], uncompensated_cl=demanded,
                lower_guard_cl=guard, sampled_guard=int(source!='request'), sampled_source=source,
                desired_cl=desired, certified_cl=ex['certified_cl'], source=ex['source'], target=ex['target'])


def read_record(k, arm, receipt, summary):
    f = D/'flights'/arm/f'{k}.json.gz'
    z = load(f)
    d = z['data']
    r = d['row']
    check(z['key']==CONF and z['arm']==arm and z['case']==CO[k] and z['digest']==digest(d) and
          receipt['sha256']==file_sha256(f) and receipt['seed']==r['seed']==k, 'identity')
    check(summary['storage']==arm and int(summary['hit'])==r['hit']==receipt['hit'] and
          float(summary['dd'])==r['dD_km']==receipt['dd'] and float(summary['dv'])==r['dV_mps']==receipt['dv'],
          'contradictory result')
    check(r['t_end']==1200 and r['failed'] is False and not r['physical_violation'] and
          len(d['execution'])==len(d['steps'])==400 and len(d['trace'])==25 and len(d['requests'])==100,
          'historical denominator changed')
    final = at(d,1200)
    check(abs((final[3]-at(d,0)[3])/1000-r['target_range_km']-r['dD_km'])<1e-7 and
          abs(final[1]-r['target_speed_mps']-r['dV_mps'])<1e-7 and
          r['hit']==(abs(r['dD_km'])<=5 and abs(r['dV_mps'])<=25),'incorrect endpoint')
    return d


def panel(k, arm, d, samples, meta):
    r=d['row']
    sc=CO[k]['scenario']
    onsets=[s['t'] for s in d['requests'] if s['requested_w']>0]
    q=[s for s in samples if s['sampled_guard']]
    e=d['execution'][32:268]
    return dict(k=k, peer=k^1, arm=arm, focus=int(k in FOCUS), matched_control=int(k in SELECTED- set(FOCUS)),
                range_goal_km=r['target_range_km'],speed_goal_mps=r['target_speed_mps'],
                dh_m=sc['dh'],dv0_mps=sc['dv'],truth_lift=sc['k_lift'],truth_drag=sc['k_drag'],
                hit=int(r['hit']),category=r['failure_category'],reward=r['G'],
                dD_km=r['dD_km'],dV_mps=r['dV_mps'],min_margin=r['min_margin'],
                first_nonzero_s=onsets[0] if onsets else '',first804_zero_only=int(not onsets or onsets[0]>=804),
                guard_fraction_400=r['protect_fraction'],first_sampled_guard_s=q[0]['t'] if q else '',
                n_guard_of_25=len(q),n_pressure_of_25=sum(s['sampled_source']=='pressure' for s in samples),
                n_altitude_of_25=sum(s['sampled_source']=='altitude' for s in samples),
                lift_hat_48=samples[1]['lift_hat'],q_mean_192_to_1152_kPa=mean(s['q_kPa']for s in samples[4:]),
                target_cl_mean_96_to_804=mean(u['cl_target'] for u in e),
                cert_cl_mean_96_to_804=mean(u['certified_cl'] for u in e),
                invalid_predictions=r['n_invalid_predictions'],switches=r['n_switches'],
                first_changed_state_from_zero=meta['first_state'],first_changed_shape_from_zero=meta['first_shape'],
                first_changed_request_from_zero=meta['first_request'])


def delta(d, other, t):
    x, y = at(d,t), at(other,t)
    s = (x[3]-at(d,0)[3])/1000
    s0 = (y[3]-at(other,0)[3])/1000
    return dict(h_m=x[0],V_mps=x[1],gamma_rad=x[2],S_km=s,
                relative_h_m=x[0]-y[0],relative_V_mps=x[1]-y[1],relative_S_km=s-s0)


def pairs(records, cfg):
    rows=[];curves=[]
    for k in FOCUS:
        j=k^1
        for arm in ARMS:
            a,b = records[k,arm],records[j,arm]
            check(not a['row']['hit'] and b['row']['hit'] and all(
                a['row'][f]==b['row'][f] for f in ('target_range_km','target_speed_mps')), 'pair')
            for t in range(0,1201,3):
                curves.append(dict(k=k,peer=j,arm=arm,t=t,**delta(a,b,t)))
            for u,d,other in ((k,a,b),(j,b,a)):
                r=d['row']
                for t in range(0,1201,48):
                    q=projection(d,t,cfg)
                    if t<1200:
                        q.update(forecast_minus_real_dD_km=q['predicted_dD_km']-r['dD_km'],
                                 forecast_minus_real_dV_mps=q['predicted_dV_mps']-r['dV_mps'])
                    rows.append(dict(k=u,peer=u^1,arm=arm,t=t,hit=int(r['hit']),
                            target_D_km=r['target_range_km'],target_V_mps=r['target_speed_mps'],
                            end_dD_km=r['dD_km'],end_dV_mps=r['dV_mps'],**delta(d,other,t),**q))
    return rows,curves


def distribute(q):
    n=len(q)
    def counts(subset):
        return dict(n=len(subset),miss=sum(not x['hit'] for x in subset))
    return dict(n=n,hits=sum(x['hit'] for x in q),misses=[x['k']for x in q if not x['hit']],
            guard_above_80pct=counts([x for x in q if x['guard_fraction_400']>.8]),
            lift_hat_48_below_088=counts([x for x in q if x['lift_hat_48']<.88]),
            lift_hat_48_below_088_dv_below_minus70=counts([x for x in q if x['lift_hat_48']<.88 and x['dv0_mps']< -70]),
            first804_only_zero=counts([x for x in q if x['first804_zero_only']]),
            highest_guard=[(x['k'],x['guard_fraction_400'])for x in sorted(q,key=lambda x:-x['guard_fraction_400'])[:5]])


def figure(curves):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt,font_manager
    from matplotlib.lines import Line2D
    fp=Path(os.environ.get('TEST17_FONT','C:/Windows/Fonts/msyh.ttc'))
    font_manager.fontManager.addfont(str(fp))
    colors=('#104B78','#B25A24')
    style={'font.family':font_manager.FontProperties(fname=str(fp)).get_name(),'font.size':11,
           'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
           'axes.unicode_minus':False,'axes.edgecolor':'#9DAFBC','text.color':'#193348',
           'axes.labelcolor':'#193348','xtick.color':'#375365','ytick.color':'#375365'}
    with mpl.rc_context(style):
        fig,axes=plt.subplots(2,3,figsize=(12.3,6.3),sharex=True,sharey='row')
        for j,k in enumerate(FOCUS):
            for i,f in enumerate(['relative_S_km','relative_V_mps']):
                ax=axes[i,j]
                ax.set_axisbelow(True)
                ax.grid(color='#E5EBF0',linewidth=.65)
                ax.axhline(0,c='#8498AA',lw=.92)
                for idx,arm in enumerate(ARMS):
                    a=[x for x in curves if x['k']==k and x['arm']==arm]
                    ax.plot([x['t']for x in a],[x[f] for x in a],color=colors[idx],
                            ls='-' if idx==0 else (0,(4,3)),lw=2.15 if idx==0 else 1.85)
                if i==0:
                    ax.set_title(f'{k%1000:03} − {(k^1)%1000:03}',pad=10,fontweight='bold')
                else:ax.set_xlabel('时间 / s')
                ax.set_xticks([0,300,600,900,1200])
                ax.set_xlim(0,1200)
        axes[0,0].set_ylabel('累计航程差 / km')
        axes[1,0].set_ylabel('速度差 / (m/s)')
        fig.legend(handles=[Line2D([0],[0],c=colors[0],lw=2.15,label='零档选形（zero）'),
                         Line2D([0],[0],c=colors[1],lw=1.85,ls=(0,(4,3)),label='分支策略（route）')],
                    ncol=2,loc='upper center',bbox_to_anchor=(.54,1),handlelength=3,frameon=False)
        fig.subplots_adjust(left=.095,right=.97,top=.84,bottom=.105,wspace=.12,hspace=.15)
        for ext in ['png','pdf']:
            data=io.BytesIO()
            meta={'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
            fig.savefig(data,format=ext,dpi=170,metadata=meta,bbox_inches='tight',pad_inches=.14)
            emit('history.'+ext,data.getvalue())
        plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=load(D/'protocol.json')
    stage=load(D/'receipts/confirm.json')
    check(digest(protocol)==stage['protocol']==CONF and digest(list(CO.values()))==protocol['cases'] and
          len(CO)==240 and load(D/'complete.json')['job']=='39777844', 'source')
    cfg=protocol['prior']['history']['identity']['config']
    rec={(r['seed'],m):r for m in ARMS for r in stage['records'][m]}
    flat={(int(r['k']),r['arm']):r for r in read('confirm_cases.csv') if r['arm']in ARMS}
    check(set(rec)==set(flat)=={(k,m)for k in CO for m in ARMS},'inventory')
    audit=[];records={}
    for k in CO:
        data={m:read_record(k,m,rec[k,m],flat[k,m])for m in ARMS}
        for m,d in data.items():
            samples=[dict(t=t,**projection(d,t,cfg))for t in range(0,1200,48)]
            audit.append(panel(k,m,d,samples,compare(data['zero'],d)))
            if k in SELECTED:records[k,m]=d
    groups={m:distribute([x for x in audit if x['arm']==m])for m in ARMS}
    check(sorted(set(groups['zero']['misses']) & set(groups['route']['misses']))==list(FOCUS),'common misses')
    details,curves=pairs(records,cfg)
    result=dict(source_job='39777844', protocol=CONF,
        interpretation='Descriptive historical diagnostic only. The two cases share the target, not the initial state or disturbance. All differences are row minus peer. Reported forecast differences use the realized terminal values, not a same-policy prediction error. The true lift and drag coefficients are offline covariates only.',
        definition='guard_fraction_400 is the logged protect_fraction, distinct from the 25 sampled pre-step checks. The final 1200 s row has no new controller output. Time in history_deltas is measured at each state, including initial state. First-change times indicate the start of a 3 s step. Thresholds in the distribution are retrospective diagnostics.',
        n=240,arms=groups,focus=list(FOCUS),focus_pairs=[x for x in audit if x['k']in SELECTED])
    table('history_panel.csv',audit);table('history_pairs.csv',details);table('history_deltas.csv',curves)
    emit('history.json',(json.dumps(result,indent=2,allow_nan=False,ensure_ascii=False)+'\n').encode())
    figure(curves)
    print('VERIFIED',len(audit),len(details),len(curves),groups)

if __name__=='__main__':main()
