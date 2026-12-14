# V4R study snapshot • 2026-12-14

Use eb80a4c2300c3b4a03027e4e57617ae98ae38067 as the clean execution source. This descendant adds analysis data and two separate experiment folders. The source identity check must run in a clean checkout of the parent, with the separate adapters outside that checkout. Never bypass an identity mismatch.

* morph contains the completed five-seed training histories, all five selected policies, original model selection, paired final evaluation (9,600 rows for six methods), and the seed 17 generation 5 development rows. Seed 41 generation 7 was selected on development. Original done.json references plots retained off GitHub. Cloud per-step traces, unselected weights and raw training visits are not mirrored here.
* fixed_interim is a cut after 19 complete generations of seed 17, including the fixed strong PC development baseline, R0, generation summaries, and the interim leader v04 with its development rows. Training remains in progress at this cut. No fixed test set was opened.
* experiments/v4r/supplements_20261214 contains independent fixed and scan code. The 5,000-run open-loop scan has no final result in this snapshot. It is not an evaluation of a learned policy.
* Site-specific shell paths use V4R_CLUSTER_ROOT. Supply your own scheduler account, deployment and software environment. The shell adapters have new checksums. The original identity records are immutable historical evidence, not portable run identifiers. Use a fresh, separate output tree for a new run.
* SHA256SUMS at the root of this evidence directory covers the added evidence and code from repository root. It omits itself. Files retained as raw bytes were not reserialized.
