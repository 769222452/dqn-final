"""Only temporary files are used, including for the six-root review."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import resume_review_20261212 as review, verify_and_seal as v
    from .test_verify_and_seal import fixture, write, EXPERIMENT
else:
    import resume_review_20261212 as review
    import verify_and_seal as v
    from test_verify_and_seal import fixture, write, EXPERIMENT


def put(path, obj):
    write(path, json.dumps(obj, sort_keys=True) + "\n")


def review_fixture(root):
    roots = {key: root/name for key, name in review.ROOT_NAMES.items()}
    p, rank, trans, old = (roots[k] for k in ("p1", "p2", "transition", "initial_transition"))
    write(roots["review"]/"RESULTS_ZH.md", "# test report")
    write(roots["initial_seal"]/"seal_status.jsonl", '{"stage":"HALTED"}\n')
    put(p/"operations.jsonl", dict(stage="COMPLETE"))
    put(p/"postprocess.jsonl", dict(stage="HALTED"))
    parent_policy = dict(content_sha256="fixture-policy")
    ids = [f"case{i}" for i in range(24)]
    times = [48, 384, 576]
    put(p/"manifest.json", dict(id=review.ID, parent_policy=parent_policy, final_test_opened=False,
                               selected=[dict(case=dict(case_id=cid)) for cid in ids], times=times))
    put(p/"summary_test.json", dict(stage="EXPANDED_PAIRS_RECORDED", experiment_id=review.ID,
                                    selected_cases=24, parent_cases=24, completed_screens=72,
                                    reached_states=72, completed_baselines=72,
                                    expected_candidate_suffixes=310, completed_candidate_suffixes=310))
    states = []
    for cid in ids:
        folder = p/"cases"/cid
        put(folder/"parent_reachability.json", {})
        steps = folder/"parent_steps.jsonl.gz"
        write(steps, "mock evidence")
        put(folder/"parent.json", dict(reachability_sha256=v.sha256(folder/"parent_reachability.json"),
                                       evidence_sha256=v.sha256(steps)))
        for t in times:
            states.append(dict(case_id=cid, time_s=t))
            put(p/"replay_audits"/f"{cid}_{t}.json",
                dict(case_id=cid, snapshot_time_s=t, experiment_id=review.ID, status="VALID",
                     terminal_equal=True, errors=[], first_difference=None, compared_suffix_decisions=1,
                     baseline_decisions=1, files=dict(log=dict(path=str(steps), sha256=v.sha256(steps)))))
    files = [dict(path=name, bytes=f.stat().st_size, sha256=v.sha256(f))
             for name, f in v.files_under(p).items() if not name.endswith("jsonl")]
    put(p/"evidence_manifest.json", dict(schema="v4r-recovery-expanded-evidence/1",
        experiment_id=review.ID, files=files, file_count=len(files), total_bytes=sum(f["bytes"] for f in files)))
    inputs = {f["path"]: f["sha256"] for f in files if f["path"] == "manifest.json"
              or (f["path"].startswith("cases/") and not f["path"].endswith("parent_reachability.json"))}
    put(rank/"rank_analysis.json", dict(status="COMPLETE", experiment_id=review.ID, certified_candidates=310,
        unresolved_attempts=[], uncertified_retained=[], per_state=states, input_manifest_sha256=inputs["manifest.json"],
        input_file_sha256=inputs))
    write(rank/"RANK_AUDIT_ZH.md", "# test rank")
    write(rank/"screened_candidates.csv", "id,status")
    for i, dest in enumerate((old, trans)):
        put(dest/"manifest.json", dict(schema=i, id=i, control_code=i, snapshot_time_s=87,
            source=dict(commit="830bbeaf8e63108cddaac6f479669347b47af960" if i else "old"),
            final_test_opened=False, parent_policy=parent_policy))
    write(old/"parent_steps.jsonl.gz", "mock evidence")
    put(old/"parent.json", dict(evidence_sha256=v.sha256(old/"parent_steps.jsonl.gz"), status="HALTED"))
    put(trans/"audit.json", dict(status="VALID", snapshot_time_s=87, experiment_id=1, errors=[],
        first_difference=None, compared_suffix_decisions=371, parent_suffix_decisions=371, baseline_decisions=371,
        files={"manifest.json": dict(path=str(trans/"manifest.json"), sha256=v.sha256(trans/"manifest.json"))}))
    return roots, root/"new-delivery"


class ReceiptTests(unittest.TestCase):
    def test_six_roots_and_primary_report_bound_before_sealing(self):
        with tempfile.TemporaryDirectory() as td:
            roots, out = review_fixture(Path(td))
            before = v.make_inventory(roots)
            with patch.object(review, "HALT_LOG_SHA256", v.sha256(roots["p1"]/"postprocess.jsonl")):
                digest = review.check_and_inventory(roots, out)
            self.assertEqual(before, v.make_inventory(roots))
            for key, name in [("p1", "operations.jsonl"), ("p2", "rank_analysis.json"),
                              ("transition", "audit.json"), ("initial_transition", "parent.json"),
                              ("initial_seal", "seal_status.jsonl"), ("review", "RESULTS_ZH.md")]:
                with self.subTest(key=key):
                    f = roots[key]/name
                    original = f.read_bytes()
                    f.write_bytes(b"X" + original[1:])
                    with self.assertRaisesRegex(ValueError, "changed since verification"):
                        review.seal(roots, out, digest)
                    self.assertFalse((out/v.MANIFEST).exists())
                    f.write_bytes(original)
            sealed = review.seal(roots, out, digest)
            self.assertEqual(before, sealed["files"])
            self.assertEqual(sealed, v.verify_sealed(out, roots, review.ID))

    def test_mutation_during_review_prevents_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            p, r, t, out = fixture(Path(td))
            with self.assertRaisesRegex(ValueError, "during verification"):
                v.prepare(dict(p1=p, p2=r, transition=t), out, EXPERIMENT,
                          lambda: write(r/"RANK_AUDIT_ZH.md", "replaced"))
            self.assertFalse((out/v.RECEIPT).exists())

    def test_receipt_and_whole_file_set_are_required(self):
        with tempfile.TemporaryDirectory() as td:
            p, r, t, out = fixture(Path(td))
            roots = dict(p1=p, p2=r, transition=t)
            digest = v.prepare(roots, out, EXPERIMENT, lambda: {"status": "VERIFIED"})
            report = r/"RANK_AUDIT_ZH.md"
            report.rename(r/"other.md")
            with self.assertRaisesRegex(ValueError, "changed since verification"):
                v.seal_verified(out, roots, EXPERIMENT, digest)
            (r/"other.md").rename(report)
            write(out/v.RECEIPT, "{}")
            with self.assertRaisesRegex(ValueError, "receipt hash"):
                v.seal_verified(out, roots, EXPERIMENT, digest)
            self.assertFalse((out/v.MANIFEST).exists())

    def test_legacy_archive_is_only_rechecked_and_never_repaired(self):
        with tempfile.TemporaryDirectory() as td:
            p, r, t, out = fixture(Path(td))
            roots = dict(p1=p, p2=r, transition=t)
            files = v.make_inventory(roots)
            put(out/v.MANIFEST, dict(schema=v.LEGACY_SCHEMA, experiment_id=EXPERIMENT,
                roots={k: path.name for k, path in roots.items()}, files=files, file_count=len(files),
                total_bytes=sum(f["bytes"] for f in files)))
            with self.assertRaises(FileNotFoundError):
                v.seal(p, r, t, out, EXPERIMENT)
            self.assertFalse((out/v.CHECKSUM).exists())
            (out/v.CHECKSUM).write_bytes(f"{v.sha256(out/v.MANIFEST)}  {v.MANIFEST}\n".encode())
            with patch.object(v, "atomic_write_once", side_effect=AssertionError("unexpected write")):
                self.assertEqual(v.seal(p, r, t, out, EXPERIMENT)["schema"], v.LEGACY_SCHEMA)
            write(out/v.CHECKSUM, "wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                v.verify_sealed(out, roots, EXPERIMENT)


if __name__ == "__main__":
    unittest.main()
