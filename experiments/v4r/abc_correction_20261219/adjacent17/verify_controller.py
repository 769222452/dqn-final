"""Closed-loop reload check. Use an internal validation task chosen solely by intervention status."""
from .rollout import *
from .controller import AdjacentStudent
from .advantage import frozen

def verify():
    decision=read(OUT/"decision.json")
    hold=read(OUT/"hold_result.json")
    dev=read(OUT/"dev_result.json")
    check(decision["promote"] == (hold["admit"] and dev["admit"]) and
          decision["frozen"]==hold["frozen"]==dev["frozen"]==frozen()[0],"unbound verdict")
    for k in keys("hold"):
        candidate=unpack(OUT/"hold_policy"/f"{k}.json.gz")
        if candidate["event"] and (candidate["event"]["decision"]["apply"] or hold["applied"]==0):
            break
    check(candidate["event"] is not None,"no eligible validation record")
    parent=unpack(OUT/"hold_v15"/f"{k}.json.gz")
    replay=[]
    for diagnostic in (True,False):
        tic=time.perf_counter()
        c.clear()
        env=ca.Flight(CASES[k],True)
        control=AdjacentStudent(env,diagnostic=diagnostic)
        check(control.enabled==(diagnostic or decision["promote"]),"incorrect default")
        plans=[]
        while not env.done:
            env.step(step(control,env,plans))
        got=finish(env,control,plans,CASES[k],"control_replay",tic)
        if control.enabled:
            event=candidate["event"]
            check(all(event[field]==val for field,val in control.trigger.items()),"trigger did not reproduce")
        else:
            check(control.trigger is None,"rejected model used")
        expected=candidate["flight"] if control.enabled else parent
        equivalence(expected,got)
        check(expected["plans"]==got["plans"],"plan drift")
        replay.append(dict(diagnostic=diagnostic,frozen=control.selector_sha256,k=k,
                      used_candidate=control.enabled,hit=got["row"]["hit"],G=got["row"]["G"],
                      requests=len(got["requests"]),execution_steps=len(got["execution"]),
                      equivalent=True))
    save(OUT/"controller_replay.json",replay)
    print(replay)
if __name__=="__main__":verify()
