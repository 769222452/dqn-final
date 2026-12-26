from bench import *
T=Path(os.environ['RET'])/'trial'
def schedule():
    points=panel.diagnostic(grid.depths(),1,12,suite=12)
    save(ROOT/'panel.json',points)
    jobs={}
    for r in (2,3,17):
        j,a=prior(r)
        h=c.read(OLD/'combined/jobs.json')['schedule'][f'r{r:02d}_fresh_0']['actor']
        model=c.read(OLD/f'combined/models/{h}.json')
        assert flights.publish_model(model)==h
        d,base=heads(r)
        for head,w in d['imitation_heads'].items():
            assert rl.improve(head,w,*pc.feature_scale(base,initial=head=='plan'),dict(examples=a['examples']))[0]==model[head+'_head']
        names={'A':h,'K':flights.publish_model(c.read(T/'models'/(j['actor']+'.json')))}
        assert names['K']==j['actor']
        for arm,fn in [('E','final'),('G','guard')]:
            text=c.read(T/(fn+'.json'))[f'r{r:02d}_{arm}_m0']['h']
            assert flights.publish_model(c.read(T/f'models/{text}.json'))==text
            names[arm]=text
        for arm in ('A','K','E'):
            cases={'m'+str(i):u['case'] for i,u in enumerate(data(r)['rows'])} if arm=='A' else {}
            if arm!='K':cases.update({'s'+str(i):v['case'] for i,v in enumerate([x for x in j['selected'] if x['student_hit']])})
            jobs.update({f'r{r:02d}_{arm}_{n}':dict(case=v,h=names[arm]) for n,v in cases.items()})
        if r<17:
            for i,x in enumerate(points):
                for arm in ('K','A','E'):
                    jobs[f'r{r:02d}_{arm}_p{i:02d}']=dict(case=x['case'],h=names[arm])
    return dict(sorted(jobs.items(),key=lambda item:'_p' in item[0]))
if __name__=='__main__':
    init_worker()
    jobs=schedule()
    print(len(jobs),flush=True)
    run('probe',jobs,6)
