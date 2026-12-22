from inner import *
if __name__=='__main__':
    for a in ['D','C','B','A']:
        print(a,'begin',time.ctime(),flush=True)
        z=fly(a,'v8',0)
        r=z['row']
        print(a,r['failure_category'],r['wall_s'],len(z['trace']),r['n_switches'],r['dD_km'],r['dV_mps'],flush=True)
        f=OUT/('smoke_'+a+'.json.gz')
        if not f.exists():f.write_bytes(gzip.compress(pack(z),mtime=0))
