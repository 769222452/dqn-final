"""Additional independent checkpoint comparisons at final-phase decisions."""
from bench import *
import restart_test
from population import cases

def main():
    rows=cases('historical')
    jobs=[(rows[r],i)for r,i in [(5,17),(6,19),(15,21),(67,24),(141,22)]]
    plan=dict(binding=buildid(),files={k:sha((D/k).read_bytes()) for k in ('student34.py','restart_test.py','late_check.py')},jobs=jobs)
    pool_run('restart_late',plan,restart_test.test_case,jobs,len(jobs))
    print([(r['key'],r['active'],r['effect']['physical_s']) for r in verified('restart_late',True)[1].values()])
if __name__=='__main__':main()
