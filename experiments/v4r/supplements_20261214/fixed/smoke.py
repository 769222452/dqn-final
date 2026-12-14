"""Isolated diagnostics, no samples are returned to training."""
from locked import *
import argparse
from target_rl.v4r.flights import pc_flight
def main():
    a=argparse.ArgumentParser();a.add_argument('role',choices=['identity','pc','teacher','student'])
    role=a.parse_args().role
    m=identity()
    print('PREFLIGHT_OK',m['id'],m['cohorts'],m['commit'],flush=True)
    if role=='identity':return
    case=paired.cases_for(89001,89001)[0]
    method=PC if role=='pc' else LABEL
    r=fly(case,method)
    row=validate_record(r,case,method,None)
    print('CHECK',role,row['reason'],row['t_end'],row['controller'],row['n_switches'],row['G'],row['wall_s'],flush=True)
    if method==PC:
        orig=pc_flight(case,False,CFG)['result']
        for k in ('hit','G','reason','n_switches','t_end','V_end','range_km','channels','physical_violation'):
            check(orig[k]==row[k],'original PC mismatch '+k)
        print('PC_ORIGINAL_EQUAL',flush=True)
    else:
        print('STATUS_COUNTS',Counter(x[3] for x in r['labels']),flush=True)
    for key in ('steps','plans'):
        bad=deepcopy(r)
        if key=='steps':bad[key][0][9]+=1
        else:bad[key][0][1][4]=.2
        try:validate_record(bad,case,method,None)
        except ValueError:pass
        else:raise AssertionError('did not detect tampering')
    print('LOCK_NEGATIVE_CHECKS_PASS',flush=True)
if __name__=='__main__':main()
