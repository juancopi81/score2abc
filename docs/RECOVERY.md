# Private recovery after a songbook release

Close out a [paired release](SONGBOOK.md) after both remote restores pass
and the local master points to the verified snapshot. Keep the build, its
source editions and its release receipt together. An older source edition
can still supply the latest master. A dataset download alone cannot restore
permissions or the working history.

## Make a local inventory

Run from the repository root. Use the actual tag and a fresh folder for
each attempt.

```sh
umask 077
tag=v1.3.1
plan="$PWD/out/maintenance/recovery-$tag"
uv run python scripts/songbook_recovery.py plan out "$tag" "$plan"
```

The command checks the approval, both destinations in the release receipt,
the active master, the paired export and the manifests of all pinned
sources. It writes a private `inventory.json` and a NUL-separated
`files.raw` relative to `out/`. A relative master link is part of the
backup. Preserve the link itself. The inventory and its digest belong
with the operator's private recovery records.

The plan covers the reproducible release. Keep a separate encrypted
history of the original PDFs, desk and listening sessions, research,
earlier editions, private assessments, audio archives, restore tools and
any uncommitted work. Check the source PDF hashes against the private
catalog. Exclude credentials, recovery keys, temporary restores and local
caches. Keep an independent copy of the recovery key off the computer.

## Back up and test

Only transfer private files to an explicitly approved destination. The
following example uses an existing encrypted restic repository. Configure
`RESTIC_REPOSITORY` and `RESTIC_PASSWORD_FILE` privately. Keep the password
file outside all backup roots. The backup command writes to the configured
repository. The inventory and check commands make no uploads.

```sh
(
  cd out || exit 1
  restic backup --tag "$tag" --files-from-raw "$plan/files.raw" \
    "maintenance/recovery-$tag/inventory.json"
)
restic snapshots --tag "$tag"
restic --no-cache check --read-data
```

Record the exact snapshot ID, release digest, code revisions, tool versions
and off-device location. If an encrypted repository is stored as a single
archive, download the archive into a fresh directory, check its recorded
SHA-256, unpack it there and select that repository before running the
restic checks. Test the copy fetched from storage. Local staging can hide a
missing upload.

```sh
scratch=$(mktemp -d) || exit 1
restic --no-cache restore "${snapshot:?set the recorded snapshot ID}" \
  --target "$scratch" --verify
uv run python scripts/songbook_recovery.py check "$scratch" \
  "$plan/inventory.json" --website ../tinta-y-aire
```

If the snapshot was rooted higher up, pass the restored `out/` directory
to `check`. On a replacement computer use the inventory from the verified
snapshot. Restore into empty storage first. Check hashes, private playback,
both website builds and their downloads against the receipt. For history,
compare restored paths, file bytes and link targets against the original
inventory. Rehearse audio recovery with the archive's own instructions.

## Retire only authorized copies

Record which folders are kept locally and how to recover each archived
folder. Protect active source paths, desk links, frozen inputs, approvals
and review pages. Check local changes again before moving anything. Test
the master and website with the selected folders temporarily out of the
way. If a check fails, put them back. Clean up only verified temporary
copies and explicitly authorized offloads. Measure free disk space before
and after, since multiple paths may share blocks on disk.
