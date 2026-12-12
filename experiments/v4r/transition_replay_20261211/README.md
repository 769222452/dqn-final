# Independent active-transition replay

The first control at commit `abe17ff` missed the 87 s checkpoint because the
outer clock advances from 84 to 96 s in one call. Keep its original output
directory, including the `CHECKPOINT_NOT_REACHED` record. Revision 2 observes
the committed inner-step log and resumes the unfinished interval before the
next decision. It uses the same case, time, policy and comparison criteria.

Run from this **clean committed worktree**, after the P1 experiment has
stopped. Use the same pinned scientific Python and environment for every
stage. Each command is a separate process; never combine the parent and
restored suffix in one Python interpreter.

```powershell
$py = 'D:/work/certified-v4r-api-20261202/.venv/Scripts/python.exe'
$env:TARGET_RL_CONFIG = 'configs/v4r_decision_restart_s23.yaml'
$out = 'E:/v4r_transition_replay_20261212_v2'
& $py -B experiments/v4r/transition_replay_20261211/control.py --out $out select --pilot-manifest D:/work/v4r-recovery-pilot-v2-20261211/manifest.json --policy-v12 D:/work/v4r-dagger-results-20261211/evidence/v4r_dagger/20261211/raw/results/seed_17/policy_v12.json
& $py -B experiments/v4r/transition_replay_20261211/control.py --out $out parent
& $py -B experiments/v4r/transition_replay_20261211/control.py --out $out baseline
& $py -B experiments/v4r/transition_replay_20261211/control.py --out $out audit
```

Inspect `audit.json`: only `status=VALID` with no errors supports restart
equivalence. The two raw `*_steps.jsonl.gz` files and `parent.json` retain the
complete transition snapshot and full certified decision evidence. The
experiment has no candidate intervention and does not enter recovery gain or
success-rate statistics. See [PROTOCOL.md](PROTOCOL.md).
