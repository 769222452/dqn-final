"""Detached, logged stage invocation. Does not alter scientific inputs."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('E:/work/target-rl-v4q-20261202')
ops = Path('E:/work/v4q_operations_20261202')
python = Path('E:/work/target-rl-plan-20261201/.venv/Scripts/python.exe')
stage = sys.argv[1]
if stage not in ('plans', 'pc', 'report'):
    raise SystemExit('Unknown stage')
env = dict(os.environ, PYTHONPATH=str(root/'src'),
           TARGET_RL_CONFIG=str(root/'configs/plan_feasibility_20261201.yaml'),
           PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
git = ['git', '-c', f'safe.directory={root.as_posix()}', '-C', str(root)]
status = subprocess.check_output(git+['status', '--porcelain', '--', 'src', 'configs', 'scripts', 'tests',
                                      'experiments/v4q_20261202'], text=True)
if status.strip():
    raise SystemExit('Uncommitted scientific inputs: '+status)
commit = subprocess.check_output(git+['rev-parse', 'HEAD'], text=True).strip()
stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
name = f'{stage}_{stamp}'
command = [str(python), '-u', '-m', 'target_rl.joint_experiment', stage, '--workers', '5']
meta = dict(command=command, pid=os.getpid(), commit=commit, stage=stage,
            start=datetime.datetime.now(datetime.timezone.utc).isoformat())
path = ops/(name+'.json')
path.write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
with (ops/(name+'.log')).open('w', encoding='utf-8') as log:
    result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
meta.update(exit_code=result.returncode, end=datetime.datetime.now(datetime.timezone.utc).isoformat())
path.write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
raise SystemExit(result.returncode)
