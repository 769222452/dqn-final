"""Semantic checks at archive and diagnostic entry points, with a short synthetic refusal."""
from copy import deepcopy
import gzip
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import zipfile

from . import contract as t, flights, return_replay, return_smoke, trajectory
from .contract import c, ca, np
from .test_evidence import fixture_row
from certified_flight.plant import CompiledPlant
from certified_flight.transition import Transition


class TrajectoryTests(TestCase):
    def setUp(self):
        # Use the actual margin equations without constructing the simulator.
        mission = c.CFG["mission"]
        plant = object.__new__(CompiledPlant)
        plant.mission = SimpleNamespace(data=mission)
        plant.db = SimpleNamespace(M=mission["mach_support"], ids=range(2091))
        sim = SimpleNamespace(start=1262, db=plant.db, cl_actions=[.06], ocp=SimpleNamespace(plant=plant))
        self.enterContext(patch.object(ca, "runtime", return_value=sim))
        self.enterContext(patch.object(trajectory, "initial_cl", return_value=.06))
        policy = t.templates()["v15"]
        self.enterContext(patch.object(flights, "model", return_value=policy))
        case = c.cohort(smoke=True)["fit"][0]
        self.job = case, policy["sha256"], c.NET
        row = fixture_row(dict(case=case), c.NET, dict(models={c.NET: policy["sha256"]}),
                          reason="NOT_CERTIFIED")
        sc = c.scenario("L2", row["seed"], c.CFG)
        field = trajectory.Field(sc, c.CFG)
        h, v, g, s = mission["initial_state"]
        states = [[h+sc.dh-100*i, v+sc.dv-i, g, s+7100.*i] for i in range(4)]
        model = trajectory.Model(c.CFG)
        samples = []
        for x in states:
            _, q = model.rhs(x, .06, .01, field(x[3]))
            samples.append([*x, q["q_dyn"], q["heat_flux"], q["n_load"], q["mach"], .06, .01, 900., 4500.])
        margins = plant.normalized_margins(np.array(samples).T)
        minima = dict(zip(trajectory.MARGIN_NAMES, margins.min(axis=1)))
        peaks = {k:[min(values),max(values)] for k,values in zip(trajectory.SAMPLE_NAMES,zip(*samples))}
        h, v, _, s = states[-1]
        dr, dv = s/1000.-row["target_range_km"], v-row["target_speed_mps"]
        row.update(n_switches=1, t_end=9., h_end=h, V_end=v, range_km=s/1000.,
                   dD=dr, dD_km=dr, dV=dv, dV_mps=dv, min_margin=min(minima.values()))
        row["channels"]["FAST_APPROXIMATE"] = 3
        row["evidence_stats"].update(committed_steps=3, attempted_steps=4, attempted_certificates=4,
                                     certificate_passes=3, minimum_margins=minima, quantity_extrema=peaks)
        u = [.8]*3+[0.]*3
        req = dict(t=0., cycle=1, retained=u, capped=[min(.8, .95*field(0.))]*3+u[3:],
                   morph=True, requested_w=0., continuous_w=0., delta_cl=-.005, action=0)
        req["continuous_cl"] = model.level_cl(states[0],samples[0][4]) * (
            2*samples[0][4]/(80000*req["capped"][0])-1)
        steps, execution = [], []
        for j in range(4):
            done, t0, end = j == 3, 3*j, 3*min(j+1,3)
            reason = row["reason"] if done else None
            source = 1262 if j < 2 else 20
            steps.append([t0, end, *states[min(j+1,3)], .055, 0., source, 20, 1,
                          margins[:, :j+2].min(), reason])
            execution.append(dict(t=t0, end=end, cl_target=.055, requested_w=0., source=source,
                                  target=20, switches=1, reason=reason, committed=not done,
                                  certified_index=None if done else 0, certified_cl=None if done else .06,
                                  channel=None if done else "FAST_APPROXIMATE"))
        self.d = ca.json_value(dict(row=row, start_index=1262, plans=[[0., u]], requests=[req],
                                    execution=execution, steps=steps, certified_cl_values=[.06], labels=[]))

    def test_resealed_locked_target_and_boundary(self):
        tr = Transition(1262,1262)
        self.assertTrue(tr.command(20,0.))
        self.assertTrue(tr.active(7.999))
        self.assertFalse(tr.active(8.))
        self.assertTrue(tr.command(21,9.))
        for edited in (False,True):
            if edited:
                self.d["execution"][1]["target"] = self.d["steps"][1][9] = 21
            entry = dict(key="k", name="n", case=self.job[0], actor=self.job[1], mode=c.NET,
                         body_hash=t.digest(self.d), data=self.d)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("n",gzip.compress(c.encode(entry)))
            for attested in (False,True):
                args = buf.getvalue(), "k", {"n":self.job}, {}, False
                if edited:
                    with self.assertRaisesRegex(ValueError,"geometry transition"):
                        flights.unpack(*args,attested=attested)
                else:
                    flights.unpack(*args,attested=attested)

    def test_request_state_and_extrema(self):
        flights.check_flight(self.d,*self.job)
        for change in (
            lambda d:d["requests"][0].update(continuous_cl=.1),
            lambda d:d["requests"][0]["capped"].__setitem__(slice(3),[.3]*3),
            lambda d:d["steps"][1].__setitem__(4,.2),
            lambda d:d["steps"][1].__setitem__(11,-1.),
            lambda d:d["steps"][1].__setitem__(5,0.),
            lambda d:d["steps"][1].__setitem__(2,0.),
            lambda d:d["steps"][-1].__setitem__(4,-.02),
            lambda d:d["row"]["evidence_stats"]["quantity_extrema"].update(q_pa=[0.,81000.]),
            lambda d:d["row"]["evidence_stats"].pop("quantity_extrema"),
        ):
            changed = deepcopy(self.d)
            change(changed)
            with self.assertRaises(ValueError):
                flights.check_flight(changed,*self.job)

    def test_diagnostic_files_and_resealed_first_request(self):
        with TemporaryDirectory() as root, patch.object(return_smoke,"ROOT",Path(root)):
            for name in ("probe.json.gz","probe_after.json.gz"):
                manifest = {name:return_smoke._store_flight(name,self.d)}
                path = Path(root)/name
                return_replay._flight(path,*self.job,manifest)
                bad = deepcopy(self.d)
                bad["requests"][0]["continuous_cl"] += .001  # unchanged nearest action
                with self.assertRaisesRegex(ValueError,"existing record differs"):
                    return_smoke._store_flight(name,bad)
                # Corrupt only the temporary fixture, bypassing the write-once producer.
                payload = gzip.compress(c.encode(bad), mtime=0)
                path.write_bytes(payload)
                sha = c.sha(payload)
                with self.assertRaisesRegex(ValueError,"diagnostic flight digest"):
                    return_replay._flight(path,*self.job,manifest)
                with self.assertRaisesRegex(ValueError,"continuous lift at 0"):
                    return_replay._flight(path,*self.job,{name:sha})
