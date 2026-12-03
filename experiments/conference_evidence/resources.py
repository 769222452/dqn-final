"""Observe resources and existing timing/job evidence; never submits a job or benchmark."""
import argparse
import os
from pathlib import Path
import subprocess

from evidence import HERE, evidence, read_json, write
from report_resources import current_resources, archived_timing


def observe(job_state=None):
    result=current_resources()
    if os.name=='nt':
        r=subprocess.run(['powershell','-NoProfile','-Command',
                          'Get-CimInstance Win32_Processor | Select-Object NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress'],
                          capture_output=True,text=True,timeout=20)
        result['cpu_topology_observation']=r.stdout.strip() if r.returncode==0 else 'UNAVAILABLE'
        result['topology_scope']='CIM host topology; not guaranteed allocation, physical isolation or cross-group affinity'
    else:
        topology=set()
        for cpu in Path('/sys/devices/system/cpu').glob('cpu[0-9]*'):
            try:topology.add(((cpu/'topology/physical_package_id').read_text().strip(),(cpu/'topology/core_id').read_text().strip()))
            except OSError:pass
        result['host_visible_physical_core_pairs']=len(topology) or None
        result['topology_scope']='Host-visible topology; affinity and quota must also be checked'
    result['job_state']={'status':'NOT_SUPPLIED','reason':'No cloud connection or scheduler action in this task'}
    if job_state:
        p=Path(job_state).resolve()
        result['job_state']={'status':'SNAPSHOT_READ_ONLY','sha256':__import__('common').sha(p),'value':read_json(p),
                             'note':'As-of time comes from supplied snapshot; not claimed live'}
    result['planned_96_cpu_budget']={'measured_throughput':None,'expected_makespan_hours':None,
                                     'reason':'No comparable 96-core measurement; do not divide historical timings by 96',
                                     'unpriced_work':['asset migration','surrogate qualification','missing control flights','RL retraining','final independent evaluation'],
                                     'new_jobs_started':0}
    return result,archived_timing()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--job-state',type=Path)
    a=p.parse_args();r,t=observe(a.job_state);write(a.out,'RESOURCE_OBSERVATION.json',r);write(a.out,'BUDGET_COVERAGE.json',t)
