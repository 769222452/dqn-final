"""Refit only from the training receipts. Verify the existing freeze without changing it."""
from .analysis import *
def main():
    key=digest(load(ROOT/'protocol.json'))
    model=restore(ROOT/'frozen.json',key)
    data={}
    for stage in ['baseline','actions']:
        rec=load(ROOT/'receipts'/(stage+'.json'))
        check(rec['protocol']==key and rec['tag']==stage,'changed receipt')
        for m,v in rec['records'].items():
            check(m not in data and [r['seed']for r in v]==ids('fit'),'outside fit or duplicate')
            data[m]={r['seed']:r for r in v}
    x={k:get('base',k)['trace'] for k in ids('fit')}
    policy,report=fit(data,x)
    check(report==load(ROOT/'selection.json'),'different model selection')
    agree=sum(predict(policy,x[k])==predict(model['rule'],x[k]) for k in ids('fit'))
    check(agree==120,'selected interventions changed')
    for t,h in policy['heads'].items():
        saved=model['rule']['heads'][t]
        check(h['names']==saved['names'],'eligible windows changed')
        for k in ('mu','sd','coef','bias','pool','gain'):
            check(np.allclose(h[k],saved[k],rtol=1.e-9,atol=1.e-9),f'numerical disagreement {t} {k}')
    check(model['rule']['setting']==policy['setting'],'hyperparameters changed')
    observed=dict(choices=agree,cv_settings=len(report['cv']),cv_choices=sum(len(r['picked'])for r in report['cv']),
                  model=model['sha256'],selection=digest(report),test_access=False)
    save(R/'refit_verification.json',observed)
    print(observed)
if __name__=='__main__':main()
