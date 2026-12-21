"""Entry point. Set LABEL_SRC to the solver checkout before calling."""
from pathlib import Path
import os
import sys

ROOT = Path(os.environ["LABEL_SRC"]).resolve(strict=True)
HERE = Path(__file__).resolve().parent
for key in ("NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CERTIFIED_FLIGHT_REQUIRE_COMPILED"]="1"
config="configs/v4r_decision_restart_s23.yaml"
if os.environ.setdefault("TARGET_RL_CONFIG",config)!=config:
    raise ValueError("different TARGET_RL_CONFIG")
for key in ("CF_RUNTIME","TARGET_RL_LIBRARY","AOA_OBJECTIVE","AOA_SURROGATE",
            "AOA_SAFETY_VARIANT","V4R_LOCAL_SIM"):
    if os.environ.get(key):
        raise ValueError("unexpected environment option: "+key)
    os.environ.pop(key,None)
sys.path[:0]=list(map(str,(HERE,HERE.parent/"abc_correction_20261219",ROOT/"src",ROOT)))
from return_study.pipeline import execute
from return_study.runner import arguments

if __name__=="__main__":
    cli=arguments()
    cli.add_argument("--stage",choices=["collect","fit","evaluate","verify","all"],required=True)
    execute(cli.parse_args())
