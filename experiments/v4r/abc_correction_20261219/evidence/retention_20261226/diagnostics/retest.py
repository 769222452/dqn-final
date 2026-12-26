"""Fixed source audit: discoveries in r1 then r2, retest in r2, r3 and r17."""
import os,sys,gzip,json
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from adaptive17 import return_batch as b,return_memory as m, return_learning as rl,flights
from adaptive17.contract import ROOT,c,save,check,digest,pc,file_sha256
from adaptive17.curriculum import init_worker
A=Path(os.environ['AUD'])
def prior(r):
    sub='returns/r%02d'%r
    j=c.read(A/sub/'jobs.json')
    a=c.read(A/sub/'advantages.json')
    rec=c.read(A.parent/'frozen'/sub/'receipt.json')
    assert digest(a)==rec['batch'] and rec['key']==j['key']==digest({k:v for k,v in j.items() if k!='key'})
    return j,a
