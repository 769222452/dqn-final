"""Exercise screen publication, admission, resume and read-only replay without dynamics."""
from concurrent.futures import Future
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import contract as t, curriculum, flights, open_design, return_checkpoint, sequential, space
from .test_curriculum_design import sample_roles
from .test_runner import record


def checkpoints():
    parent = t.templates()["v15"]
    proposal = deepcopy(parent)
    del proposal["sha256"]
    proposal["fit_identity"]["return_learning"] = dict(receipts=[t.digest("training")])
    before, updates = {}, {}
    for head in ("plan", "correction"):
        params = proposal[head+"_head"]
        params[-1][0] += .005
        before[head] = deepcopy(params)
        params[-1][0] += .01
        updates[head] = dict(before_sha256=t.digest(before[head]), after_sha256=t.digest(params))
    proposal["return_updates"] = updates
    proposal["sha256"] = t.digest(proposal)
    diag = dict(policy=proposal["sha256"], identity=proposal["fit_identity"],
                imitation_heads=before, return_updates=updates, retention={}, visits=[])
    return parent, proposal, diag


class SyntheticPool:
    def __init__(self, choice):
        self.choice = choice
        self.jobs = []

    def submit(self, worker, key, name, case, sha, mode, collect):
        assert worker == flights.work and not collect and mode == t.c.NET
        self.jobs.append((case["split"], name, sha))
        hit = case["split"] != "screen" or not name.endswith(".0.json.gz") or name.startswith(self.choice+".")
        p = dict(case=case, **case["target"])
        row = dict(record(p, hit, sha), wall_s=0.)
        data = dict(row=row)
        sealed = dict(key=key, name=name, case=case, actor=sha, mode=mode,
                      body_hash=t.digest(data), data=data)
        task = Future()
        task.set_result((gzip.compress(t.c.encode(sealed), mtime=0), data, 0))
        return task


@skipUnless(curriculum.OPEN and space.CENTER_ONLY, "requires open profile")
class ScreenCheckpoints(TestCase):
    def test_imitation_keeps_ledger_and_rejects_altered_heads(self):
        parent, proposal, diag = checkpoints()
        baseline = return_checkpoint.imitation(proposal, diag)
        carry = return_checkpoint.carry(baseline, parent)
        self.assertNotIn("return_updates", baseline)
        self.assertNotIn("return_updates", carry)
        self.assertEqual(carry["collector_weights_from"], parent["sha256"])
        self.assertEqual(carry["fit_identity"], proposal["fit_identity"])
        self.assertEqual(baseline["fit_identity"], proposal["fit_identity"])
        self.assertNotEqual(baseline["sha256"], proposal["sha256"])
        for head in ("plan", "correction"):
            self.assertEqual(carry[head+"_head"], parent[head+"_head"])
            self.assertNotEqual(baseline[head+"_head"], parent[head+"_head"])
            self.assertEqual(baseline[head+"_head"], diag["imitation_heads"][head])
            self.assertNotEqual(baseline[head+"_head"], proposal[head+"_head"])
            bad = deepcopy(diag)
            bad["imitation_heads"][head][-1][0] += .1
            with self.assertRaises(ValueError):
                return_checkpoint.imitation(proposal, bad)

    def test_screened_parent_and_archive(self):
        parent, proposal, diag = checkpoints()
        baseline = return_checkpoint.imitation(proposal, diag)
        carry = return_checkpoint.carry(baseline, parent)
        for choice, expected in (("collector",carry), ("imitation",baseline), ("proposal",proposal)):
            with self.subTest(choice=choice), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)
                t.save(root/"fits/r01.json", dict(diagnostics=diag))
                pool = SyntheticPool(choice)
                with patch.object(curriculum, "ROOT", root), patch.object(flights, "ROOT", root), \
                     patch.object(sequential, "ROOT", root), patch.object(flights, "check_flight"), \
                     patch.object(curriculum.coverage_report, "summarize", return_value=[]):
                    def advance(verify):
                        flights.model.cache_clear()
                        study = curriculum.Curriculum.__new__(curriculum.Curriculum)
                        study.expanded = study.hybrid = True
                        study.verify, study.pool, study.total = verify, pool, 0
                        study.key, study.registry, study.history = t.digest("run"), set(), []
                        study.scheme, study.depths = open_design, open_design.depths()
                        study.latest = study.champion = parent
                        fit = open_design.sample(study.depths, 1, "fit", prior=open_design.PRIOR)
                        roles = sample_roles(fit, actor=parent["sha256"])
                        snap = open_design.observe(study.depths, 1, fit, roles, [], parent["sha256"])
                        study.collect = lambda r: (snap, {})
                        study.explore = lambda r: None
                        study.improvement = dict(batch=dict(flights=0, evidence=t.digest("training"), summary={}))
                        study.fit = lambda r: proposal
                        study.advance(1)
                        self.assertEqual(study.total, 36 + 2*open_design.admit_n(1))
                        self.assertEqual(study.latest, expected)
                        self.assertEqual(study.champion, parent)
                        event = study.history[0]
                        screen = return_checkpoint.validate(event, 1)
                        self.assertEqual(screen["choice"], choice)
                        self.assertEqual(screen["passed"], choice=="proposal")
                        self.assertEqual(event["gate"]["reasons"], ["NO_RETURN_GAIN"])
                        lineage = curriculum.return_lineage.parents(study.history, expected["sha256"], parent["sha256"])
                        self.assertEqual(lineage["weights_from"], expected["sha256"])
                        return event

                    event = advance(False)
                    self.assertEqual({sha for _,name,sha in pool.jobs if name.startswith("candidate.")},
                                     {expected["sha256"]})
                    self.assertEqual([s for s,_,_ in pool.jobs[:36]], ["screen"]*36)
                    if choice=="collector":
                        self.assertEqual(advance(False), event)
                    self.assertEqual(advance(True), event)
                    self.assertEqual(len(pool.jobs), 36 + 2*open_design.admit_n(1))
                    # Each file is mandatory, including the two vetoed proposals.
                    for model in ((proposal, baseline, parent, carry) if choice=="collector" else ()):
                        path = root/"models"/(model["sha256"]+".json")
                        self.assertEqual(t.c.read(path), model)
                        original = path.read_bytes()
                        path.write_bytes(t.c.encode(baseline if model==parent else parent))
                        with self.assertRaises(ValueError):
                            advance(True)
                        path.write_bytes(original)
        flights.model.cache_clear()
