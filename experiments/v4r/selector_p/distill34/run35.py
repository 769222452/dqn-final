"""Execute a complete exploratory menu on a registered training partition."""
from bench import check
import population, energy35, sweep35
import argparse

def run(group,n=5):
    check(group in population.LEARN,'not a training cohort')
    cases=population.cases(group)
    programs={x['seed']:list(energy35.DEFAULT) for x in cases}
    sweep35.run('energy_'+group,group,cases,'energy35',programs,energy35.material(),n)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=population.LEARN)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args()
    run(a.group,a.workers)
