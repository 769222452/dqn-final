"""Non-flight unit suites. Invoke with -B in the abc_correction_20261219 directory and LABEL_SRC set."""
import sys,subprocess,json,os,re,ast
from pathlib import Path
D=Path(__file__).resolve().parent
E=dict(os.environ,ADAPTIVE17_ROOT=str(D/'scratch/testsuite'),TARGET_RL_CONFIG=str(Path.cwd()/'inputs/center17.yaml'),PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(D/'mpl'))
E['PYTHONPATH']=os.pathsep.join([str(Path.cwd()),str(Path(E['LABEL_SRC'])/'src'),E['LABEL_SRC']])
for k in ['ADAPTIVE17_OPEN','CF_RUNTIME','TARGET_RL_LIBRARY','AOA_OBJECTIVE','AOA_SURROGATE','AOA_SAFETY_VARIANT','V4R_LOCAL_SIM']: E.pop(k,None)
runs={'wide':['discover','-s','adaptive17','-t','.','-p','test_*.py'],
  'center':['adaptive17.test_center','adaptive17.test_runner.Checks.test_full_schedule_synthetic']+['adaptive17.'+s.stem for s in sorted(Path('adaptive17').glob('test_*.py')) if any(s.name.startswith('test_'+f) for f in ['refine','sequential','curriculum'])],
  'open':['adaptive17.'+s.stem for s in sorted(Path('adaptive17').glob('test_*.py')) if s.name.startswith(('test_open','test_return_backtrack','test_return_modes','test_trajectory','test_curriculum_return'))],
  'map':['rectangle17.test_rectangle']}
out={};names=set()
for k,args in runs.items():
    env=dict(E,ADAPTIVE17_PROFILE='wide' if k=='wide' else 'center')
    if k in ('open','map'):env['ADAPTIVE17_OPEN']='1'
    if '--recount' in sys.argv:
        log=(D/('unit_'+k+'.log')).read_text(encoding='utf8')
        rc=int(not re.search(r'\nOK( \(skipped=\d+\))?\s*$',log))
    else:
        r=subprocess.run([sys.executable,'-B','-m','unittest',*args,'-v'],env=env,capture_output=True,encoding='utf-8',errors='replace')
        log=r.stdout+r.stderr;rc=r.returncode
        (D/('unit_'+k+'.log')).write_text(log,encoding='utf-8')
    passed=set(re.findall(r'^test_[^\n ]+ \(([^\n()]+)\)(?:\n(?!test_)[^\n]*)? \.\.\. ok$',log,re.M))
    if not rc:
        assert len(passed)+log.count('... skipped')==int(re.search(r'Ran (\d+) tests?',log).group(1)),(k,len(passed))
    if k!='map':names.update(passed)
    out[k]=dict(args=args,returncode=rc,passed=len(passed),skips=log.count('... skipped'))
    print(k,rc,len(passed),log[-155:],flush=True)
expected={'adaptive17.'+f.stem+'.'+c.name+'.'+a.name for f in Path('adaptive17').glob('test_*.py') for c in ast.parse(f.read_bytes()).body if isinstance(c,ast.ClassDef) for a in c.body if isinstance(a,ast.FunctionDef) and a.name.startswith('test_')}
out['passed_unique']=len(names);out['not_run']=sorted(expected-names)
print(len(expected),len(names),len(expected-names))
(D/'unit_test_result.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
