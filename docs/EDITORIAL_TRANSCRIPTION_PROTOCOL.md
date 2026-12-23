# Transcribe and review a manuscript

Use one complete score as the unit of delivery. Save the manuscript, its
identifier and hash, then work in a new private directory. For individual
PDFs, prepare a CSV with `pdf_file,title,composer,rhythm`. Use a unique,
filesystem-safe PDF stem for each entry. Optional columns are `time_signature`,
`key_hint` and `tempo_hint`. For the original volume see the
[page inventory](../dataset/catalog/README.md).

```sh
uv run python main.py ingest sources metadata.csv out/new-desk --render
uv run python main.py review out/new-desk --open-ui
```

Ingest prepares PDFs, page images and optional staff crops. Check the complete
page for missed rows. The editor can start from a blank header. To revise
released work use [a proposal desk](REVIEW.md) instead.

## Choose the reading method

- **Manuscript alone.** Inspect every row, save a playable first ABC, map
  source rows to written bars and declare the complete playing order.
- **Matching printed edition available.** Verify the title, opening music,
  sections and endings. Use the book as a starting reading and record its
  URL and page numbers. Return to the manuscript for every bar. Inspect
  ornaments, accidentals, chord timing and second voices independently.
  Keep a record of differences, including damaged passages.
- **Independent review.** Save the first pass, then check the whole source.
  For a blind reading supply only the agreed inputs. Consult alternative
  editions or recordings after the independent pass and cite each one.
  Keep each reading separately. Follow the user's instructions on readers.

Use the [collection form convention](FORM_NOTATION.md) for every new score:
boxed musical sections, conventional repeat barlines and numbered endings,
with explicit directions for exceptional returns. Hide technical playback spans
while preserving the adopted performed route.

## Preserve evidence while making a playable proposal

Retain the previous draft and a source reading alongside the proposed edition.
Classify each material decision:

- **Source correction:** visible evidence supports a different note, rhythm,
  rest, chord, accidental, tie, or other mark.
- **Editorial reconstruction:** damaged or missing material is provisionally
  completed using stated evidence such as a repeated phrase or rhythmic pattern.
- **Editorial interpretation:** a performance route or other musical decision
  goes beyond a settled reading of the manuscript.
- **Unresolved:** evidence does not support a sufficiently specific proposal.

Each decision records its manuscript row and measure, previous/source reading,
proposal, evidence, uncertainty or alternatives, and approval status. Model
proposals remain unapproved until the musician accepts them. A valid measure or
plausible sound is supporting context, not proof of what the manuscript contains.

Amalia's correction patterns inform the checking instructions, not automatic
substitutions: inspect faint dots, ledger positions, accidental scope, ties versus
slurs, dynamics versus chord letters, and repeated phrases. Retain independent
lower voices. Do not invent harmony in an unmarked bar or transfer Amalia's
performance order to a different composition. Keep uncertain navigation explicit.

## Listening pass

```sh
uv run python main.py study draft.abc out/study-01
uv run python main.py study draft.abc out/choice-01 --alternative alternative.abc
```

Open `index.html`. Switch tracks to hear the same position. The two readings
must agree on route, opening pulse and visit times. For a different return
or tempo make separate studies. Each folder contains exact and standalone
ABCs, engraving, timed events and two dry WAV files. `review.json` lists
warnings and bars with unusual lengths. Rendering leaves review pending.
For an audio-only check send the listener only anonymous tracks or excerpts.
Map their timestamps back to written bars and visits after they report.

Save a complete playable draft early, with provisional readings where needed.
Apply the collection rules for [chord placement](FORM_NOTATION.md#chord-placement)
and [ambiguous returns](FORM_NOTATION.md#ambiguous-dc-returns). Keep the first
reading available for comparison.

Listen through the full route rendered from the proposed ABC. Use a plain
melody sound to check pitches, rhythm and holds, then add the written chords.
Check every repeat, casilla, jump and final stop. Replay doubtful changes with
the preceding and following bars, comparing plausible alternatives at the same
tempo. When a passage sounds wrong, check the manuscript and the playback
events before editing. A player error can sound like a transcription error.

For each finding, log the written bar and visit, what was heard, the visible
evidence, the adopted reading and any remaining doubt. Keep musical reasoning
separate from source evidence. A listening pass may confirm the draft without
changing a note. State explicitly if only event checks were possible.

## Review and delivery

For new independent reviews, use the versioned
[assisted review v2 instructions](prompts/assisted_review_v2.txt). Compare ambiguous
accidentals with nearby handwriting, and distinguish visible source evidence from
musical context. Harmonic plausibility can guide an uncertain proposal.
Preserve a clear source reading even when the harmony sounds surprising. The
[version record and experiment rules](prompts/README.md) preserve historical
prompts and keep human adjudications outside inference inputs.

The independent reader checks all musical rows, including unflagged passages,
and specifically audits every changed event and proposed reconstruction. Any
disagreement is resolved from source evidence or retained as a human question.
Agreement between model readers is not an accuracy score or human approval.

Before delivery, validate rendering, bounded playback, section/repeat handling,
and all exceptional measure lengths. Verify save/reopen and exact ABC export in
a disposable copy. Preserve all prior source, canonical, experimental, and review
artifacts. Automatic draft replacement applies only to an untouched model
draft whose saved revision and hash still match the snapshot. If Juan has
edited it in the meantime, keep the proposal separate for reconciliation.

For an already reviewed work, keep proposed musical changes separate until
the musician explicitly approves them. Apply only those approved changes to
the checked revision. Record the approver and the actual save actor, preserve
the predecessor and review time, and verify the reopened score and export.
Freeze the new performing reference separately. Keep older benchmark results
paired with the exact editions they used.

For tied chords and independent voices, inspect audible events as well as parsed
note durations. A finite audio stream can still contain an unintended reattack.
Distinguish positive-volume attacks from silent cursor/timing markers. Preserve
old validation reports when a player fix changes their interpretation, and add
new evidence with the player and ABC hashes rather than rewriting the old audit.

The current review desk has one working ABC and free-text review notes. The source
reading and structured decisions remain in the local delivery packet; the notes
identify that packet and summarize proposals. Agent work adds no human review time
and never grants a new musical Reviewed approval. Presentation-only maintenance
may preserve a musician's existing Reviewed state only under the unchanged-music
and unchanged-performance checks in [the form convention](FORM_NOTATION.md#maintaining-reviewed-scores).

## Execution and usage

For this collection use subscription work at standard speed unless a different
plan is agreed. An editor can carry out the steps above directly. The optional
two-pass runner `scripts/run_assisted_transcription.py` supports explicitly
selected subscription and API backends. Inspect `pair --help` for the
source-only plan. The runner checks local runtime identities. Keep existing
audits intact if a new CLI requires a new compatibility check.

For an authorized API batch agree on the PDFs and total dollar ceiling.
A preview is offline. Repeat `--pdf` as needed.

```sh
uv run python scripts/run_transcription_batch.py --pdf "$PDF" --budget-usd "$AGREED_USD" --output "$NEW_BATCH_DIR" --dry-run
```

Only for a live API run remove `--dry-run`. Keep `OPENAI_API_KEY` in the
existing environment. The runner divides the budget, saves both passes and
stops at the first incomplete pair. Use
`uv run python scripts/report_transcription_batch.py "$NEW_BATCH_DIR"`
to read a saved batch locally. A second model pass is labeled `reviewed`
in batch records. Only a musician can approve an edition.

Record token use across author, reader and coordination when available.
Distinguish measured subscription changes, concurrent activity and API
estimates. Leave missing figures unknown. Listening, final visual review,
editorial decisions and [edition checks](COLLECTION_EDITION.md) remain
separate steps.
