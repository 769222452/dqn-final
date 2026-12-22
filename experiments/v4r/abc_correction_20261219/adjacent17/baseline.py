"""Fill only missing v15 validation flights. Existing collections stop at actor v14."""
from .common import *

def one(k):
    check(k in keys("hold"), "Holdout only")
    case=CASES[k]
    path=OUT/"hold_v15"/f"{k}.json.gz"
    m=model(15)
    if path.exists():
        d=unpack(path)
    else:
        c.clear()
        d=ca.fly(case,c.NET,m,True)
        d.update(case=case,source=META["id"])
    check(d["case"]==case and d["source"]==META["id"],"Mismatched case")
    ca.validate_record(d,case,c.NET,m["sha256"],True)
    evidence(d["row"],case)
    if not path.exists():
        save(path,d)
    r=d["row"]
    return r["failure_category"],round(r["G"],5)

if __name__=="__main__":
    pool(keys("hold"),one)
