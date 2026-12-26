from probe import *
from time import sleep
def main():
    init_worker()
    jobs=c.read(ROOT/'paired_jobs.json')
    assert len(jobs)==82
    more={k:v for k,v in jobs.items() if '_p' in k};assert len(more)==48 and not set(more).intersection(c.read(ROOT/'extra0.json'))
    allrows=c.read(ROOT/'probe.json')
    # r2 F is identical to r2 A, but repeat it to check across process and policy identities.
    assert all(j['case']==allrows[k.replace('_F_', '_K_').replace('_G_', '_K_')]['case'] for k,j in more.items())
    while not (ROOT/'probe_rows.json').is_file() and len(list((ROOT/'raw').glob('r*_?_p*.gz')))<70:
        sleep(8)
    run("second",more,6)
if __name__=='__main__':main()
