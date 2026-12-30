"""Matched sensitivity to the older selector, limited to the 12 historically long training tasks."""
from pilot import B,D,sha,enc,read,unpack,check,MATCH,path
from audit import signed,table,info
def run():
    root=MATCH/'reward30/rw30_1e63013ed1b084/cloud/result'
    seal=read(root/'complete.json')
    ident=read(root/'identity.json')
    check(seal['id']==ident['id']==sha(enc(ident['binding']))=='020dc1e17c44c4443ae3d122afe34353b28b9a52dd949115b3e397856af6091a','old identity')
    check(ident['binding']['design']==sha(enc(read(B/'design.json'))),'old design')
    rows=[]
    for item in read(D/'protocol.json')['tasks']:
        if item['source']!='old_long':continue
        x=item['x'];s=x['seed']
        for tag in ('I','Q1','Q12'):
            key='records/'+s+'/'+tag+'.gz'
            check(sha((root/key).read_bytes())==seal['files'][key],key)
            a=unpack(root/key);p=unpack(path(s,tag))
            check(a['stamp']['case']==p['stamp']['case'] and a['stamp']['uid']==ident['id'],'task')
            r,z=info(a['data']['row']),info(p['data']['row'])
            if tag=='I':
                r0,z0=r,z
                check(r['group']=='long','old cohort')
            rows.append(dict(seed=s,tile=x['tile'],tag=tag,old_group=r['group'],new_group=z['group'],
                old_d=r['d'],new_d=z['d'],old_v=r['v'],new_v=z['v'],old_hit=r['hit'],new_hit=z['hit'],
                old_delta=r['g']-r0['g'],new_delta=z['g']-z0['g'],old_gain=r['hit']-r0['hit'],new_gain=z['hit']-z0['hit'],
                same_first48=a['data']['execution'][:16]==p['data']['execution'][:16],
                sign_changed=signed(r['g']-r0['g'])!=signed(z['g']-z0['g'])))
    check(len(rows)==36,'overlap')
    table('earlier12.csv',rows)
if __name__=='__main__':run()
