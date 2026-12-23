# Revisit an edition

Start from a verified release for current music. The original desk stores
the musician's working history. In the first 95-work edition all seven
approved ABCs match the original desk. Fourteen of the fifteen older desk
drafts differ in written music. The other 73 works have no original desk save.

## Make a separate proposal

```sh
uv run python scripts/collection_edition.py verify out/collection/latest
uv run python main.py edition-desk out/collection/latest out/proposals --only apyl-086-llano
uv run python main.py review out/proposals --open-ui
```

Repeat `--only` for more edition IDs or omit it for the entire library.
Choose a new destination. The copy gets a manifest, exact ABC, source PDF,
page images, alignment, decisions and a record of its edition, hashes and
approval. It starts without a local save. A draft or approval you save there
belongs to that workspace. Its revision numbers start independently.

Use `uv run python scripts/build_collection_review_dashboard.py out/proposals`
for a read-only queue at `out/proposals/queue/index.html`. Optional repeated
`--first SLUG` arguments set priorities. The desk defaults to localhost port
8766. Use the same desk URL when generating the queue.

1. Inspect every row, compare [the readings](EDITORIAL_TRANSCRIPTION_PROTOCOL.md)
   and hear the complete route. Log uncertain notes, source evidence,
   editorial choices and their alternatives.
2. Save the exact working ABC as a draft. Reopen, compare the export and
   confirm playback. Resolve or explicitly accept outstanding questions
   before marking a work reviewed. Only the musician grants approval.
3. Recheck the released hash and the musician's current revision before
   reconciling an accepted proposal. If either changed, stop and show the
   conflicting edits. Carry the approval and predecessor evidence forward
   in a new edition. Publishing is a separate decision.

## Preserve the original desk

`main.py review out` opens the older live desk on this machine. It can save
edits. Use that desk only when intentionally working on its history. Exact
saves are in `out/<slug>/overrides/review.json` and its `history/` sibling.
The original MusicXML reader remains for those records. The site takes
its ABC from the edition.

`scripts/export_reviewed_collection.py backup` preserves an original desk,
histories and linked evidence. Its `verify` and `export` actions operate on
that snapshot. The approved-only preview and the complete private library
have different scopes. Keep both.

Some private review links open earlier batch players. Keep the original
batch directories in place. The portable edition and site omit private desk
history.
