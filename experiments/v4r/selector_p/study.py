"""Pure helpers required by the frozen, portable selector. No simulator overrides."""
import math,hashlib,json
import numpy as np
def canonical(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def guard(ok,msg):
    if not ok:raise ValueError(msg)
