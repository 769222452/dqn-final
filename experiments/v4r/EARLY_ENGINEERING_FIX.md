# Earlier-window engineering fixture correction — 2026-12-04

Cloud job39291833 (source f6435e9) passed 228 unit tests, actual true-OCP
fallback and fixed/morph full-flight checks, then failed before training.
The PC continuation fixture constructed a synthetic learned stage at 1104 s,
which is absent from the frozen earlier-window schedule. The production
time/support guard correctly rejected it. The legacy-parent continuation
fixture contained the same stale constant and is corrected together.

Both certified continuation fixtures now select the latest two clocks from
the actual frozen configuration: the old profile still uses 1152/1104 s;
the earlier profile uses 1152/1056 s. They retain full-flight versus restored
continuation comparisons, exact terminal values, complete action traces,
JSON controller-state restoration and a nonempty frozen parent. Evidence now
records the selected clocks. A regression verifies both profiles' synthetic
stage construction and that an unconfigured 1104 s stage remains rejected.

No scientific configuration, learning method, deployment guard, acceptance
criterion, reward, dynamics or classical control behavior changes. Run the
actual certified checks again under a new source/output identity. The original
failed attempt and logs are retained, not overwritten or reused as PASS.
No training or independent evaluation occurred in the failed allocation.
