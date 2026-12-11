# Certified transition-state restart control

This is a separate engineering validation of exact state restoration. It does
not change the frozen V4R recovery expansion, add a candidate action, train a
policy, or open the development or final-test cohorts.

## Frozen control

- Use the frozen v12 policy and the `ld_80041_F` **training** case from the
  original recovery pilot manifest. The manifest bytes and policy content are
  checked against their fixed SHA-256 values.
- The original pilot's real v12 parent evidence shows that at **t = 87 s** the
  certified plant is three seconds into a natural eight-second morph:
  geometry `2005 → 2014`, start `84 s`, duration `8 s`. This was selected for
  a restart test, not for task return or recovery benefit.
- Run one unchanged parent flight from t=0 to termination. Immediately before
  the t=87 s 3-second decision, save the complete plant snapshot and the v12
  controller's six-parameter plan, next planning time, cycle count and
  inference time. The flight then continues with the same policy to its end.
- In a **fresh process**, restore that complete flight state and controller
  memory. Continue the same v12 policy without an action override to the end.
  The real certified chain, 2091 geometries, P2 model, 8 s morph, 3 s steps,
  true OCP fallback, 1200 s task and all original constraints remain active.
- Keep both raw gzip logs, state and controller records, manifest and SHA-256
  hashes. Evidence creation is exclusive. A partial gzip or changed cached
  result blocks automatic retry and must be inspected.

## Acceptance and interpretation

The read-only audit checks that the saved transition is truly active and that
the restored evidence header equals the complete captured state. It compares
every subsequent 3-second decision's pre-state, selected certified action,
true integrated plant samples, end-state and terminal task outcome. It records
the first discrepancy and marks `INVALID` if any comparison fails.

The t=87 s snapshot is **inside** a 48 s high-level plan. This validates
certified-chain and controller-memory restoration during morphing, but does not
claim that a recovery action can be selected at t=87 s. It is not a recovery
pair or a new policy success observation. The fixed 48/384/576 s P1
checkpoints and P1 scientific denominator remain unchanged.

Run this control only after the P1 expansion stops, to avoid competing for
resources in wall-clock guarded certification branches.
