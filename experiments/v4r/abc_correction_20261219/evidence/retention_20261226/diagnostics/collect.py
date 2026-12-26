from retest import *
def main():
    init_worker()
    jobs={}
    for r in (2,3,17):
        j,a=prior(r)
        h=j['actor']
        assert flights.publish_model(c.read(A/'models'/(h+'.json')))==h
        for i,s in enumerate(j['selected']):
            if s['student_hit'] or s['teacher_hit']:
                jobs[f'fit_{r}_{i}']=dict(case=s['case'],r=r,teacher=s['teacher_hit'],student=s['student_hit'],h=h)
    save(ROOT/'fit.json',jobs)
    key=digest(jobs)
    with ProcessPoolExecutor(4,mp_context=get_context('spawn'),initializer=init_worker) as pool:
        futures={pool.submit(flights.work,key,k,v['case'],v['h'],c.LABEL,True):k for k,v in jobs.items()
                 if not (ROOT/'fit'/(k+'.gz')).exists()}
        for f in b.as_completed(futures):
            k=futures[f]
            buf,d,pid=f.result()
            assert jobs[k]['student']==d['row']['hit']
            c.atom(ROOT/'fit'/(k+'.gz'),buf)
            print(k,d['row']['hit'],flush=True)
if __name__=='__main__':main()
