# P2: nominal recovery rank versus certified task return

This is a read-only audit of an existing recovery evidence directory. It never
launches a flight, modifies the frozen v12 policy, creates training labels, or
opens the development/test cohorts. Run it after the expanded P1 trial has
recorded its actual partial or complete denominator:

```text
python -B experiments/v4r/recovery_rank_20261211/analyze.py --input E:/v4r_recovery_expanded_20261211 --output E:/v4r_recovery_rank_audit_20261211
```

Use a separate output directory. Repeating the command with identical inputs
is allowed; differing existing reports are never overwritten. The analyzer
checks the content hashes and experiment/snapshot/policy identities of the
manifest, screens and certified pairs, and checks each certified JSON terminal
against its raw gzip evidence. Its output includes:

- `rank_analysis.json`: coverage, F/M and distinct-case counts, rank inversions,
  action divergence, source-file SHA-256 values, and a `PARTIAL`/`COMPLETE` flag.
- `screened_candidates.csv`: all nominally tested directions, including failed
  predictions, retained but untested candidates, and unresolved attempts.
- `RANK_AUDIT_ZH.md`: a short Chinese summary of the observed denominator.

Ranks are assigned by the frozen nominal `(terminal_score, name)` ordering
within one exact snapshot. A candidate's true advantage is its certified
complete-task reward minus the certified no-intervention suffix reward from
that **same snapshot**. Pairwise ordering is compared only within a snapshot;
scores from different tasks/states are not pooled into a correlation. Equal
returns and equal nominal scores are separate tie categories. The reported
rank-0 regret is exhaustive only after every retained candidate at that state
has been certified; otherwise it is a lower bound over observed candidates.

The fixed rule is rank 0 at 48 s. The best observed candidate among multiple
times/ranks is a hindsight search diagnostic and is never called a deployable
policy or an 800-case success rate. An unevaluated direction never receives a
zero-advantage label. The gzip trace audit records the first differing actual
certified action and physical state; the reported `x_end` difference time is
the **start** of the 3 s decision whose end state differs.
