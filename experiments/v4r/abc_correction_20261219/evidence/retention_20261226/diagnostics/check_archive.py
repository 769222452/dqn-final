"""Rebuild the final fits and audit the enclosed flights in a private temporary directory."""
import hashlib
import json
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
E = HERE.parent

def check_all(root):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    expected = json.loads((E/"archive_sha256.json").read_bytes())
    with ZipFile(E/"flights.zip") as z:
        assert len(z.namelist()) == len(expected) and set(z.namelist()) == set(expected)
        for name, sha in expected.items():
            path = (root/name).resolve()
            assert path.is_relative_to(root)
            buf = z.read(name)
            assert hashlib.sha256(buf).hexdigest() == sha
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(buf)
    os.environ.update(ADAPTIVE17_PROFILE="center",ADAPTIVE17_OPEN="1",
                      OLD=str(root/"previous"),AUD=str(root/"control_audit"),
                      ADAPTIVE17_ROOT=str(root/"trial"))
    from bench import init_worker,verify,c,ROOT
    from final import make
    from report import report
    assert ROOT.resolve()==root/"trial"
    init_worker()
    assert make()==c.read(ROOT/"final.json")
    for name in ("base","guard","final"):
        old=c.read(ROOT/(name+"_rows.json"))
        assert old==verify(name)
    report()
    runpy.run_path(str(HERE/"explain.py"),run_name="__main__")
    for folder, ref in [("report",E), ("trace",E/"trace")]:
        for p in (root/folder).glob("*.csv"):
            assert p.read_text("utf-8-sig")==(ref/p.name).read_text("utf-8-sig"),p.name
    assert c.read(root/"report/screen.json")==c.read(E/"screen.json")
    print("verified",len(expected),"members, three refits, 116 new NET flights, 12 fit visits, panel and trace")

if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        check_all(Path(tmp).resolve())
