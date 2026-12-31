# Working in score2abc

Use the [README](README.md) to choose the current task. Read the relevant
guide, then check the actual local files. The private library is absent in a
fresh clone. Historical instructions and benchmark configurations describe
their own runs.

## Music

- For a new transcription read [the editorial workflow](docs/EDITORIAL_TRANSCRIPTION_PROTOCOL.md)
  and [notation conventions](docs/FORM_NOTATION.md). Check every manuscript
  row, including lower voices. A matching book can supply the starting
  draft. Verify it against the manuscript and record conflicts.
- Preserve each pass. Listen through the full performed route, with and
  without written chords. Document alternatives and unresolved decisions
  by source location, written bar and visit. If only mechanical checks were
  possible, say so.
- For corrections use [a separate review workspace](docs/REVIEW.md) from
  the verified edition. Never overwrite a saved draft, infer human approval,
  or change approved ABC without explicit authorization. Rumichaca revision
  11 is current. Revision 10 is a frozen comparison.
- Prefer the subscription at standard speed for this collection. Keep API
  work opt-in. Agree on exact PDFs and total budget before a live API batch.
  The [batch and reporting commands](docs/EDITORIAL_TRANSCRIPTION_PROTOCOL.md#execution-and-usage)
  support an offline preview and a local report. Never retry paid stages
  automatically. Record actual usage when available.

## Data and verification

- Start every Tinta y Aire release with [the songbook guide](docs/SONGBOOK.md).
  The local `out/songbook/master` pins verified source editions and holds
  `permissions.csv`. Correct music in a fresh source edition, then pin it
  in a new master snapshot. Record permission decisions in the master.
  `out/collection/latest/library` is for A Puño y Letra only. Resolve it once.
- Build both exports together with `scripts/songbook.py build`. Never edit
  a generated export or a live songbook repo directly. Never use a Hub
  download as the master. Require the same approved build and version for
  both destinations. Use the paired release command in the guide. Stop
  on remote drift. Keep the site pinned until both restores pass.
- At release closeout follow [private recovery](docs/RECOVERY.md). Inventory
  the active master and its pinned source files, including earlier releases.
  Keep approved snapshots separate from temporary restores. Test recovery
  against the website before retiring any authorized local copies.
- Use [score intake](docs/SCORE_INTAKE.md) for incoming piano sources.
  Preserve all sealed editions, earlier review sessions, desk saves, original
  sources, backups and frozen evaluations. A working desk can be older than
  the edition. Keep private data, traces, credentials and generated outputs
  out of Git.
- [Edition checks](docs/COLLECTION_EDITION.md) precede sealing and explicit
  activation. Test website changes with `scripts/check_edition_site.py`
  against the sibling checkout. Keep publication permission separate for
  each asset. No upload or publication without explicit approval.
- [Evaluation](docs/EVALUATION.md) distinguishes source accuracy, agreement
  with an edition and human approval. Preserve the exact inputs, answers,
  hashes and prior outputs. Use new directories for new trials.

## Development

Python 3.11+, four spaces, Black at 100 columns, Ruff and pytest.
Use `uv sync --locked --extra dev` and the checks in the README. Keep tests
offline and use synthetic scores. Ask before adding production dependencies.
Keep changes focused, update guides when behavior changes, and use
Conventional Commits. Include the scope and validation in PR descriptions.
