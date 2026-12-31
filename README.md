# score2abc

Turn handwritten music into playable ABC, check it against the source and
prepare versioned private collections for [Tinta y Aire](docs/COLLECTION_EDITION.md).
A musician or an assisted reader makes the transcription. Local tools prepare
pages, render the score, play the route, compare readings and verify delivery.

## Start here

| Task | Guide |
| --- | --- |
| Start a collection or transcribe a manuscript | [Transcription and listening](docs/EDITORIAL_TRANSCRIPTION_PROTOCOL.md) |
| Decide how to notate chords, repeats, endings or voices | [Notation](docs/FORM_NOTATION.md) |
| Revisit a draft or preserve an approval | [Review and history](docs/REVIEW.md) |
| Compare readings or evaluate a new model | [Evaluation](docs/EVALUATION.md) |
| Verify or select an A Puño y Letra source edition | [Editions](docs/COLLECTION_EDITION.md) |
| Collect and validate incoming piano scores | [Score intake](docs/SCORE_INTAKE.md) |
| Pin collections, record permissions and release both datasets | [Tinta y Aire songbook](docs/SONGBOOK.md) |

**A Puño y Letra** has a complete private edition of the 95 available works.
Version 1.1.5 contains seven musician approvals and 88 editorial drafts.
The [public selection](docs/COLLECTION_EDITION.md#public-manuscripts-and-transcriptions)
contains 14 playable works. Its catalog also lists 81 works awaiting permission
by name and credit only. Musical approval, AI review and publication permission
are recorded separately.
The older editing desk holds 22 saves. The catalog in
`out/collection/latest/library` is the A Puño y Letra performing edition.
The [songbook](docs/SONGBOOK.md) reads pinned collections and one private
permission sheet to generate separate private and public directories.
The [public Tinta y Aire dataset](https://huggingface.co/datasets/juancopi81/tinta-y-aire/tree/v1.3.1)
has 46 playable works, including five from *Mundo al Día* and 27 from *Hojas Sueltas*.
All 46 have ABC downloads, and 22 include credited scans and bar maps.
The catalog lists another 111 works by name only. The sections table lets
readers find individual movements within a set.
A fresh clone contains the tools and tests. The full library, sources,
drafts and historical sessions stay in the private workspace.

## Local setup

Use Python 3.11 or later, uv, Node.js and abc2svg (tested with 1.22.1).
The `abc2svg` command must resolve to the installation containing
`abc2svg-1.js` and `toaudio-1.js`. Poppler supplies the PDF utilities.
Full release assembly also uses an environment with PyArrow.
The editorial commands below run offline without model credentials.

```sh
uv sync --locked --extra dev
uv run python main.py --help
uv run python main.py study draft.abc out/first-listen
uv run python main.py compare draft.abc revision.abc
```

Open `out/first-listen/index.html`. Check the engraving, listen to the
melody alone and with the written chords, and log decisions. To hear a
second reading at the same tempo, add `--alternative other.abc` and use
a fresh output directory. Study files are unapproved.

## Working with an existing edition

```sh
uv run python scripts/collection_edition.py verify out/collection/latest
uv run python main.py edition-desk out/collection/latest out/new-review
uv run python main.py review out/new-review --open-ui
uv run python scripts/check_edition_site.py out/collection/latest ../tinta-y-aire
```

The desk command creates a separate workspace. The site check builds in
a temporary folder and verifies ABCJS playback and both localized downloads.
Neither action updates the release or the website.

## Development

Run `uv run ruff check .`, `uv run black --check .` and `uv run pytest -q -rs`.
A missing renderer skips musical integration tests. The private site check is
separate. The [roadmap](docs/ROADMAP.md) records what remains.

The earlier automatic recognition pipeline, including `main.py run`, has
retired. The [research archive](docs/EVALUATION.md#research-archive)
preserves the code, fixtures and reports at the pre-cleanup checkpoint.
