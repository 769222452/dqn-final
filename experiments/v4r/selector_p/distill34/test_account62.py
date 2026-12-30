import unittest
from cloud52.account62 import stats,run,group_key
from bench import sha
from pathlib import Path
import tarfile,json,tempfile,io


class CPURecord(unittest.TestCase):
    def test_single_unnamed_panel_accepted_only_for_registered_design(self):
        self.assertEqual(group_key(dict(key='task'),{'extension54':{}}),('extension54','task'))
        for wrong in ({'x':{}},{'extension54':{},'x':{}}):
            with self.assertRaises(ValueError):group_key(dict(key='task'),wrong)

    def test_quantile(self):
        z=stats([{'elapsed':float(i)}for i in range(1,101)])
        self.assertEqual((z['p95_s'],z['p99_s'],z['median_s']),(95.,99.,50.5))
        with self.assertRaises(ValueError):stats([{'elapsed':float('nan')}])

    def test_allocation(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);dest=root/'sample_delivered.tar'
            events=[dict(n=i+1,method='I',group='g',key=str(i),worker=i,elapsed=3.)for i in range(48)]
            log=b''.join(json.dumps(x).encode()+b'\n'for x in events)
            def data(x):return json.dumps(x).encode()
            parts={'result/machine_7.json':data(dict(job='7',cpus=list(range(48)),workers=48)),
                   'result/work_7.jsonl':log,'started-7/exit':b'0\n',
                   'result/complete.json':data(dict(job='7',log=sha(log),seals={'g':{'n':48}},total=48,workers={str(i):1 for i in range(48)},elapsed_s=6.))}
            with tarfile.open(dest,'w') as tar:
                for k,x in parts.items():
                    f=tarfile.TarInfo(k);f.size=len(x);tar.addfile(f,io.BytesIO(x))
            q=dict(package='sample',job='7',allocation='7 COMPLETED 00:00:08 48 384 0:0',tar=sha(dest.read_bytes()))
            x,y=run(root,q)
            self.assertEqual((x['task_wall_fraction'],y[0]['n']),(.5,48))
            self.assertAlmostEqual(x['cpu_hours_allocated'],384/3600)
            for a in ('7 COMPLETED 00:00:08 48 385 0:0','7 FAILED 00:00:08 48 384 0:0'):
                with self.assertRaises(ValueError):run(root,dict(q,allocation=a))
            with self.assertRaises(ValueError):run(root,dict(q,tar='invalid'))


if __name__=='__main__':unittest.main()
