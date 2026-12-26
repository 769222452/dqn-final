"""Merge the supplemental OPEN pass with the earlier profile run without double counting."""
from pathlib import Path
import json,re,os,ast
D=Path(os.environ['ADAPTIVE17_ROOT']).parent
out=json.loads((D/'unit_test_result.json').read_bytes())
tests={}
for group in ('wide','center','open','paired','map'):
    text=(D/f'unit_{group}.log').read_text(encoding='utf-8')
    assert re.search(r'\nOK( \(skipped=\d+\))?\s*$',text)
    passed=set(re.findall(r'^test_[^\n ]+ \(([^\n()]+)\)(?:\n(?!test_)[^\n]*)? \.\.\. ok$',text,re.M))
    count=int(re.search(r'Ran (\d+) tests?',text).group(1))
    assert len(passed)+text.count('... skipped')==count
    if group=='paired':
        assert set(out['not_run'])<=passed
        out[group]=dict(args=['adaptive17.test_open_rescue','-v'],returncode=0,passed=len(passed),skips=0)
    else:assert out[group]['returncode']==0 and out[group]['passed']==len(passed)
    for k in passed:tests.setdefault(k,[]).append(group)
expected={'adaptive17.'+f.stem+'.'+c.name+'.'+a.name for f in Path('adaptive17').glob('test_*.py') for c in ast.parse(f.read_bytes()).body if isinstance(c,ast.ClassDef) for a in c.body if isinstance(a,ast.FunctionDef) and a.name.startswith('test_')}
out['not_run']=sorted(expected-set(tests))
assert not out['not_run'] and len(expected)==209 and len(tests)==213
out.update(passed_unique=len(expected),total_unique_with_map=len(tests),tests=tests)
(Path(__file__).resolve().parents[1]/'unit_test_result.json').write_bytes((json.dumps(out,sort_keys=True,indent=2)+'\n').encode())
print(len(expected),len(tests))
