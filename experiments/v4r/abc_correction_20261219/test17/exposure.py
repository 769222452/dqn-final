"""Account explicitly for who was exposed to each rule in the two paired cohorts."""
from .stats import *
def main():
    ref=index('reference')['ref'];table_rows=[]
    for tag,panel in [('prior',CO),('replication',NEW)]:
        groups=index(tag)
        energy=groups[tag+'energy']
        for k in panel:
            d=get('ref',k);start=d['audit']['start'][2]
            x=d['audit']['trace'][1][1]
            check(d['audit']['trace'][1][0]==48,'clock')
            v0=start[1];kl=1+.05*x[8]
            sd=C[k]['target']['range_km'];vd=C[k]['target']['speed_mps']
            check((k in energy)==ref[k]['weak']==(v0<2360 and kl<=.91 and sd>=2250),'trigger')
            v=energy.get(k,ref[k])
            row=dict(panel=tag,seed=k,D=sd,V=vd,initial_speed=v0,lift_hat_48=kl,trigger=int(k in energy),
                     ref_guard=ref[k]['guard'],ref_hit=int(ref[k]['hit']),ref_dd=ref[k]['dd'],ref_dv=ref[k]['dv'],
                     new_hit=int(v['hit']),new_dd=v['dd'],new_dv=v['dv'],ref_sw=ref[k]['switches'],new_sw=v['switches'])
            for name in ARMS:row[name]=int(groups[tag+name][k]['hit'])
            table_rows.append(row)
            if tag=='replication' and (k in energy or not ref[k]['hit']):
                print(k,'trigger',k in energy,*[round(row[q],2)for q in ('ref_dd','ref_dv','new_dd','new_dv','ref_sw','new_sw')])
    table('exposure.csv',table_rows)
if __name__=='__main__':main()