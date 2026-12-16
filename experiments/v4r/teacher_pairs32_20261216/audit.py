"""Fail-closed review of paired outcomes on the frozen v9 training ledger."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import gzip
import tarfile

from .analysis import compare, summarize, validate_endpoint
from .protocol import (PANEL_FILE, POLICY, DESIGN, dump, sha, check, task_names, read)


def unpack(archive, dest, expected):
    check(sha(archive.read_bytes()) == expected, "incorrect downloaded SHA256")
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as bundle:
        for item in bundle:
            if item.isdir():
                continue
            name = item.name
            check(item.isfile() and len(name) < 128 and all(
                ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-" for ch in name)
                and item.size < 12_000_000 and not name.startswith("/") and ".." not in name,
                "unsafe member")
            p = dest / name
            check(p.resolve().is_relative_to(dest.resolve()), "path escape")
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as f:
                f.write(bundle.extractfile(item).read())


def unzip(file, expected=None):
    b = file.read_bytes()
    if expected is not None:
        check(sha(b) == expected, f"incorrect sha256 for {file}")
    return json.loads(gzip.decompress(b))


def history(path):
    meta = read(path/"complete.json")
    data = path/"historical128.csv"
    check(sha(data.read_bytes()) == meta["artifacts"][data.name], "changed group")
    with data.open(encoding="utf-8-sig", newline="") as file:
        ids = {r["case"] for r in csv.DictReader(file)}
    check(len(ids)==128,"wrong denominator")
    return ids


def verify_trace(leg, t):
    row = leg["row"]
    validate_endpoint(row)
    execution = leg["execution"]
    check(leg["requests"] and execution and leg["plans"], "missing physical observations")
    check(len(leg["requests"])==len(leg["states"])==(len(execution)+3)//4
          and len(leg["plans"])==(len(execution)+15)//16, "incomplete trace")
    for i, e in enumerate(execution):
        check(e["t"] == t+3*i and (e["end"] == e["t"]+3 if e["committed"] else
              (i==len(execution)-1 and e["end"]==e["t"])), "irregular execution")
        check(e["committed"] == (e["certified_index"] is not None), "invalid execution receipt")
    for i, (request,state) in enumerate(zip(leg["requests"],leg["states"])):
        plan=leg["plans"][i//4]
        check(request["t"]==t+i*12 and request["retained"]==plan[1] and
              plan[0]==t+48*(i//4) and state[0]==execution[min(i*4+3,len(execution)-1)]["end"],
              "inconsistent request or transition")
    last = leg["states"][-1]
    check(last[0] == row["t_end"] and last[1] == row["h_end"] and last[2] == row["V_end"]
          and last[-2] == row["n_switches"] and last[-1] == row["reason"], "bad endpoint trace")


def evaluate(root, ref_path, prior, *, interim=False):
    m=read(root/"manifest.json")
    exp=m["id"]
    check(exp==sha(dump({k:v for k,v in m.items() if k!="id"})) and m["design"]==DESIGN,
          "changed manifest")
    panel=read(prior/"audit_panel.json",PANEL_FILE)
    check(m["panel"]==panel and len(panel["rows"])==32 and sha(dump(m["config"]))==DESIGN["config"],
          "wrong panel or config")
    hard = history(prior)
    ref = unzip(ref_path, "bb56e46904168b2c7eb9188ffa9f77585544ddbf36245b9354b886f6391ec7e2")
    check(set(ref) == set(m["inputs"]) == {x["case"] for x in panel["rows"]}, "mixed cohort")
    index = {}
    if not interim:
        final=read(root/"index.json")
        index={(row["key"],row["role"]):row for row in final["rows"]}
        expected={(k,role) for k,it in ref.items() for role in task_names(it["j"])}
        check(len(index)==len(final["rows"]) and set(index)==expected and
              final["id"]==exp and set(final["captures"])==set(ref), "incomplete ledger")
    rows=[]
    for member in panel["rows"]:
        k=member["case"]
        folder=root/k
        if interim and not folder.exists():
            continue
        h=sha((folder/"capture.json").read_bytes())
        cap=read(folder/"capture.json",h)
        old=ref[k]
        j=old["j"]
        check(old["source"]==cap["original_sha"]==m["inputs"][k] and j==cap["index"]
              and cap["experiment"]==exp and cap["case"]==k and cap["reference"]==old["terminal"],
              "incorrect source")
        if not interim:
            check(final["captures"][k]==dict(sha256=h,index=j), "bad capture hash")
        for slot, pos in (("initial",0),("correction",j)):
            item=dict(case=k,scenario=member["scenario"],group=member["group"],
                      stratum=member["stratum"],hard=k in hard,slot=slot,valid=False,
                      status="NO_QUALIFIED_CHANGE",t=None)
            rows.append(item)
            if pos is None:
                continue
            cp=cap["checkpoints"][slot]
            info=old["positions"][str(pos)]
            check(all(cp[a]==info[a] for a in ("label","target","raw","student","prior","obs_hash"))
                  and cp["j"]==pos and cp["t"]==48*pos,"label mismatch")
            state=unzip(folder/(slot+".json.gz"),cp["state_sha"])
            check(cp["snapshot"]==sha(dump(dict(snapshot=state["flight"])))==state["snapshot_hash"]
                  and state["id"]==sha(dump({k0:v for k0,v in state.items() if k0!="id"}))==cp["state_id"]
                  and state["experiment_id"]==exp and state["policy_sha256"]==POLICY
                  and state["config_sha256"]==DESIGN["config"] and
                  state["controller"]["u"]==cp["prior"] and state["controller"]["cycles"]==pos
                  and state["flight"]["attributes"]["t"]==cp["t"],"changed snapshot")
            item.update(t=cp["t"],clipped=cp["target"]!=cp["raw"],state=state["id"])
            legs={}
            for arm in (["student","teacher","keep"] if pos else ["student","teacher"]):
                role=slot+"_"+arm
                receipt=index.get((k,role))
                leg=unzip(folder/(role+".json.gz"),receipt["sha256"] if receipt else None)
                expected_plan=cp[dict(student="student",teacher="target",keep="prior")[arm]]
                check(leg["experiment"]==exp and leg["policy"]==POLICY and leg["capture_sha"]==h
                      and leg["role"]==role and leg["case"]==k and leg["state_id"]==cp["state_id"]
                      and leg["snapshot"]==cp["snapshot"] and leg["plans"][0][1]==expected_plan,
                      "bad leg or intervention")
                verify_trace(leg,cp["t"])
                if receipt:
                    check(receipt["G"]==leg["row"]["G"] and receipt["hit"]==leg["row"]["hit"]
                          and receipt["outcome"]==leg["row"]["failure_category"]
                          and receipt["differences"]==leg["differences"] and receipt["capture"]==h
                          and receipt["state"]==state["id"], "result does not match ledger")
                legs[arm]=leg
                item[arm]={key:leg["row"][key] for key in (
                    "failure_category","G","hit","dD_km","dV_mps","min_margin","t_end","wall_s",
                    "n_switches","range_km","V_end","reason")}
            base=legs["student"]
            differences=set(base["differences"])
            for name in ("plans","requests","execution","states"):
                if sha(dump(base[name]))!=info[name]:
                    differences.add(name)
            for name in ("G","hit","dD_km","dV_mps","min_margin","t_end","n_switches",
                         "reason","failure_category","range_km","V_end","h_end"):
                if base["row"][name]!=old["terminal"][name]:
                    differences.add(name)
            if differences:
                item.update(status="BASELINE_DRIFT",differences=sorted(differences))
                continue
            item.update(valid=True,status="MATCHED",teacher_vs_student=compare(base,legs["teacher"]))
            if pos:
                item.update(keep_vs_student=compare(base,legs["keep"]),
                            teacher_vs_keep=compare(legs["keep"],legs["teacher"]))
    check(interim or len(rows)==64,"lost slots")
    return dict(id=exp,interim=interim,panel_count=32,sampled_cases=len(rows)//2,
                status_counts=dict(Counter(r["status"] for r in rows)), summary=summarize(rows), rows=rows)


def write(out, result):
    out.mkdir(parents=True,exist_ok=False)
    (out/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,
                                              allow_nan=False),encoding="utf8")
    table=[]
    for r in result["rows"]:
        entry={}
        for name,value in r.items():
            if type(value) is dict:
                for k,v in value.items():
                    entry[name+"_"+k]=v
            else:
                entry[name]=value
        table.append(entry)
    fields=list(dict.fromkeys(k for r in table for k in r))
    with (out/"results.csv").open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(table)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","ref","prior","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--interim",action="store_true")
    args=p.parse_args()
    r=evaluate(args.root,args.ref,args.prior,interim=args.interim)
    write(args.out,r)
    print(r["status_counts"])
