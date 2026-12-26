"""Post-student integration tests. No calls to flight dynamics."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

from . import space, contract as t
from . import refine, refine_design as rd, refine_store as store
from .test_evidence import fixture_row
from .test_refine_timing import panel
from .test_refine_actor import refusal


@skipUnless(space.CENTER_ONLY,"center profile")
class Pipeline(TestCase):
    def test_only_explicit_and_verified_training_stage_can_skip_evaluation(self):
        from . import training_checkpoint as cp
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            t.save(path/"frozen.json",{})
            with self.assertRaisesRegex(ValueError,"wrong frozen"):
                cp.training_record(path,"a"*64,"0"*64)
            t.save(path/"complete.json",{})
            with self.assertRaisesRegex(ValueError,"training-only"):
                cp.training_record(path,"a"*64,t.file_sha256(path/"frozen.json"))

    def test_training_packet_missing_wrong_job_or_corrupt(self):
        from . import training_checkpoint as cp
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            folder=path/"packets/g00_collect"
            folder.mkdir(parents=True)
            points=[dict(id=i) for i in range(48)]
            spec=dict(schema="adaptive17/jobs1",experiment="e",tag="g00_collect",models={"teacher":None},
                      collect=True,teacher="t",points=points)
            key=t.digest(spec)
            t.save(folder/"jobs.json",dict(spec,key=key))
            args=(path,"e","g00_collect",spec["models"],points,"t",True)
            with self.assertRaises(FileNotFoundError):
                cp._packet(*args)
            block=cp.flights.pack(folder,0,{f"teacher.{i}.json.gz":b"x" for i in range(48)})
            r=dict(n=48,key=key,blocks=[block])
            t.save(folder/"receipt.json",r)
            self.assertEqual(cp._packet(*args),r)
            with self.assertRaisesRegex(ValueError,"job changed"):
                cp._packet(*args[:-2],"wrong",True)
            (folder/block).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                cp._packet(*args)

    @classmethod
    def setUpClass(cls):
        from . import learn
        from .test_learn import history,EXPERIMENT
        spec=deepcopy(learn.SPEC)
        spec["bc"]["steps"]=4
        spec["optimizer"].update(eval_every=2,batch=32)
        with patch.object(learn,"SPEC",spec):
            cls.p=learn.fit(history(),None,0,EXPERIMENT)[0]
        cls.points=rd.cohorts()

    def test_policy_and_parent_binding(self):
        key="a"*64
        p=self.p
        self.assertEqual(rd.offset(p,[0.]*6,key),p)
        q=rd.offset(p,[.1]*6,key)
        self.assertNotEqual(p["sha256"],q["sha256"])
        self.assertEqual(p["plan_head"],q["plan_head"])
        self.assertEqual(p["correction_head"][:-1],q["correction_head"][:-1])
        for u in ([1]*7,[3]*6,[float('nan')]*6):
            with self.assertRaises(ValueError):rd.offset(p,u,key)
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"selected.json"
            b=store.bundle(q,rd.forced("a00"),key)
            t.save(f,b)
            self.assertEqual(store.restore(f,key,b["sha256"]),(q,rd.forced("a00")))
            with self.assertRaises(ValueError):store.restore(f,"b"*64,b["sha256"])
            b["rule"]["name"]="a01"
            f.write_bytes(t.c.encode(b))
            with self.assertRaises(ValueError):store.restore(f,key,b["sha256"])

    def test_parent_is_frozen_selected_student_not_last_trial(self):
        from . import learn
        info=t.ca.json_value(dict(design=t.SPEC,fit=learn.SPEC,teacher_sha=t.c.teacher_model()["sha256"],
                                  runtime=dict(config=t.c.CFG,source=dict(commit=t.c.LEGACY_PIN))))
        uid=t.digest(info)
        info["id"]=uid
        p=deepcopy(self.p)
        p["fit_identity"]["experiment"]=uid
        p.pop("sha256")
        picked=p["sha256"]=t.digest(p)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            t.save(root/"identity.json",info)
            hist=[]
            for g in range(13):
                h=dict(experiment=uid,generation=g,parent=picked if g else None,model=picked,
                       candidate="9"*64 if g else picked,stage="DAgger" if g else "BC",accepted=g==0)
                hist.append(h)
                t.save(root/f"decisions/g{g:02d}.json",h)
            t.save(root/"history.json",hist)
            t.save(root/"frozen.json",dict(key=uid,decisions=t.digest(hist),models={"dagger":picked},applied=picked))
            t.save(root/"dagger_frozen.json",dict(key=uid,gate_history=t.digest(hist),model=picked,reason="ROUND_LIMIT"))
            t.save(root/"models"/(picked+".json"),p)
            t.save(root/"complete.json",dict(experiment=uid,files=refine.run.hashes(root)))
            self.assertEqual(rd.verified_student(root,uid)[0],p)
            with self.assertRaises(ValueError):rd.verified_student(root,"0"*64)
            (root/"models"/(picked+".json")).write_bytes(b"{}")
            with self.assertRaises(ValueError):rd.verified_student(root,uid)

    def test_actual_ledger_resume_mismatch_and_incomplete_verification(self):
        key="c"*64
        with TemporaryDirectory() as tmp, patch.object(store,"ROOT",Path(tmp)), \
             patch.object(t.ca,"fly",side_effect=refusal) as fly, \
             ThreadPoolExecutor(max_workers=1) as pool,redirect_stdout(StringIO()):
            points=self.points["timing"][:1]
            args=("one",points,{"student":(self.p,rd.BASE)})
            first=store.Ledger(key,pool).batch(*args)
            self.assertEqual(first,store.Ledger(key,pool,True).batch(*args))
            self.assertEqual(first,store.Ledger(key,pool).batch(*args))
            with self.assertRaises(ValueError):store.Ledger("x"*64,pool).batch(*args)
            self.assertEqual(fly.call_count,1)
            f=next((Path(tmp)/"flights").rglob("*.gz"))
            f.unlink()
            with self.assertRaises(ValueError):store.Ledger(key,pool,True).batch(*args)
            with self.assertRaises(ValueError):store.Ledger(key,pool).batch(*args)
            self.assertEqual(fly.call_count,1)
            store._model.cache_clear()

    def test_all_stages_freeze_before_evaluation_and_strict_rollback(self):
        """Exercise the complete fixed schedule on deterministic tuples, without dynamic flight calls."""
        from early17.learning import ACTIONS
        traces=panel()[1]
        points=self.points
        for item in points["timing"]:
            k=item["case"]["scenario"]["seed"]
            for _,obs,_ in traces[k]:
                obs[11:13]=[item["range_km"]/1000.,item["speed_mps"]/1000.]
        class Synthetic(store.Ledger):
            def batch(self,tag,pts,models):
                if tag=="evaluation":
                    assert (refine.ROOT/"selected.json").exists()
                sets={}
                self.blocks[tag]={}
                for m,(p,rule) in models.items():
                    rows=sets[m]=[]
                    self.blocks[tag][m]={}
                    for x in pts:
                        name=rule.get("name","a00" if rule["mode"]=="learned" else "base")
                        hit=name=="a00" or m.endswith("1p")
                        row=fixture_row(x,m,dict(models={m:p["sha256"]}),hit=hit)
                        start,duration=ACTIONS.get(name,(None,None))
                        rows.append(dict(row,start_s=start,duration_s=duration))
                        self.blocks[tag][m][row["seed"]]=row
                self.total+=len(pts)*len(models)
                return sets

            def flight(self,tag,role,k):
                return dict(row=self.blocks[tag][role][k],trace=traces[k],
                            plans=[],requests=[],execution=[],steps=[],certified_cl_values=[])

        with TemporaryDirectory() as tmp,patch.object(refine,"ROOT",Path(tmp)),redirect_stdout(StringIO()):
            led=Synthetic("a"*64,None)
            log=refine.execute(led,self.p,points)
            self.assertEqual(log["flights"],9027)
            self.assertEqual(log["selection"],"adaptive")
            self.assertEqual(log["scores"]["evaluation"]["adaptive"]["n"],672)
            self.assertEqual(t.c.read(Path(tmp)/"timing/selection.json")["constant"],"a00")
            self.assertEqual(log,refine.execute(Synthetic(led.key,None,True),self.p,points))
            a=led.blocks["admit"]
            admit={m:list(b.values()) for m,b in a.items()}
            admit["adaptive"]=admit["student_full"]
            self.assertEqual(rd.decide(points["admit"],admit)["selected"],"student_full")
            with self.assertRaises(ValueError):rd.decide(points["evaluation"],admit)
