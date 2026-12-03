# Publish the formal evidence tree

The files here are operational helpers. They do not change the experiment.
Copy only the desired delivery files into the local repository under
`experiments/conference_evidence/`, then stage those paths explicitly. Keep each
archive shard at or below 15 MiB. The published result manifest from the cloud
finalizer must cover every original case file and its SHA256.

First inspect `git diff --cached --name-status` and `git status --short`. The
prepared manifest rejects any staged deletion or path outside the conference
directory. The source code's local HEAD tree must still match the current remote
branch tree; check the remote head before relying on these example IDs.

```powershell
& 'C:\Program Files\python\python.exe' E:\work\conference-evidence-ops-20261203-v2\github_publish\prepare_publication.py `
  --repo E:\work\conference-300s-2091-evidence `
  --remote-parent b7e7f91a4ef7e2901654e48c8d55ac7396872693 `
  --remote-base-tree b782168a617fb735b4e72897c8d582914ad15e79 `
  --out E:\work\conference-evidence-ops-20261203-v2\github_publish\publication_manifest.json
```

For each entry, read its exact staged Git blob bytes using `git cat-file blob
<sha>` inside `mcp__node_repl`; send its Base64 string directly to the GitHub
connector `create_blob` without printing it. Assert the returned blob SHA equals
the manifest SHA. Create one tree with `base_tree_sha` from the manifest and
`tree_elements` made from each entry's `path`, `mode`, `type`, `sha`. Its SHA must
equal `local_target_tree` before creating a commit. Create the commit with
`remote_parent`, then update the branch using a non-force lease
`expected_sha=remote_parent`. If the lease fails, inspect the branch and rebuild
against its new head; never force it.

Verify the published commit/tree through the GitHub connector. Verify archive
bytes from the immutable commit using the following command; it downloads into
an independent cache and refuses to overwrite existing conflicting files.

```powershell
& 'C:\Program Files\python\python.exe' E:\work\conference-evidence-ops-20261203-v2\github_publish\verify_remote.py `
  --manifest E:\work\conference-evidence-ops-20261203-v2\github_publish\publication_manifest.json `
  --commit <published-40-character-sha> `
  --download-dir E:\work\conference-evidence-ops-20261203-v2\github_publish\remote_verified `
  --archives-only
```

The GitHub REST blob API accepts Base64 content; GitHub rejects ordinary Git
files larger than 100 MiB. The connector's own smaller transport limit is
undocumented. A prior 11.4 MB blob succeeded, and an immutable raw GitHub
11.4 MB download with SHA256 and Git SHA1 checks was tested here. If a 15 MiB
shard is rejected, split it further before staging and regenerate the local
manifest/tree. Do not weaken integrity checks or omit raw evidence.
