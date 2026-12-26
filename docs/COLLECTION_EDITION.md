# Collection editions

For multi-collection builds use the [songbook master](SONGBOOK.md). For work on
A Puño y Letra use `out/collection/latest/library/catalog.json`. Resolve
the symlink once at build start and record the edition name and catalog SHA-256.
For a reproducible build pin the concrete directory. The first private 1.1
release is `a_puno_y_letra_1_1`. Release `a_puno_y_letra_1_1_1` updates its
composer identities and reference labels while retaining schema 1.1. Release
`a_puno_y_letra_1_1_2` revises five drafts and one source credit, preserving
schema 1.1 and all seven approved ABCs. Release `a_puno_y_letra_1_1_3`
updates one draft and two display names and records per-asset permission for
14 entries. Release `a_puno_y_letra_1_1_4` corrects a title, records an
alternative title and documents the review of the 14 pieces. Its music and
musician approvals match 1.1.3. Release `a_puno_y_letra_1_1_5` revises one
draft and one attribution, preserves all seven approvals and adds permission
for short catalog listings. The complete library remains private. Earlier
releases and the live review desk remain independent.

## Catalog 1.1

A library supplies four tables. A site may load several libraries. Join on IDs,
keep stable IDs through revisions and reject conflicting identities. Retain
uncertain matches separately until there is evidence to merge them.

| Table | Identity and use |
| --- | --- |
| `collections` | `collection_id` identifies a source collection, such as `a-puno-y-letra`. |
| `people` | `person_id`, display name, aliases and identity status. Some entries represent unresolved credits. |
| `compositions` | `work_id` identifies a composition. Distinct source readings may share it. |
| `works` | Each `edition_id` identifies one transcription of a work in a collection. Its `credits[]` associates people, names, roles, certainty and sources. A credit may have no identified person. |

Use `edition_id` for pages, disambiguate colliding titles and preserve the
original collection's `id` for display. Build filters by collection, `genre`
and credited composer IDs from records in the selected export. Count distinct
works or editions explicitly. An alternative attribution has its own role.
The legacy `author`, `slug` and `notes` are adapters. Prefer `composer`,
`composer_certainty`, `credits`, `book_url`, `book_pages` and `links`.
Country code `CO` applies to the collection. `work_country` can be unknown.

### Titles and review in release 1.1.4

Display `title`. Index its `alternative_titles` list for search. The list is
available on works and compositions and in the tabular views. Older releases
may omit it. Use the file paths in the catalog directly. In particular,
entry 98 is *Villavicencio*. It retains *Fiesta en Villavo* as an alternative
title and in filenames for compatibility. Its revised ABC heading changes
the hash and shifts text offsets, so use the hash for the requested release.
Its `credits[].source` is `published_index`. The manuscript credit is clipped.

The optional fields below describe an editorial pass. A null or missing
field does not rule out other reviews. In 1.1.4, the 14 public entries carry
the documented 1.1.3 pass. The other 81 entries have null review fields.

| Field | Meaning |
| --- | --- |
| `review_release` | Release on which the recorded review took place |
| `visual_reviewer`, `listening_reviewer` | Who performed each check, `ai` or `human` |
| `listening_scope` | `full_route_with_and_without_written_chords` or `excerpts` |
| `approved`, `revision` | Separate musician approval and its desk revision |

An AI review never grants musician approval. Preserve the release and scope
only for the material reviewed. After a musical change, record the new
review or leave those fields null until the review is complete.

### Composer identities and reference labels in release 1.1.1

The catalog can group several source credits under one person. Display
`composer` on the page and `people[].name` in the composer filter. Join on
`credits[].person_id`. Preserve `credits[].name` as the transcription credit
and `source_credit` as the original inventory entry. Both may differ from
the display name. Use `aliases` for search. Optional `people[].previous_ids`
lists retired IDs that resolve directly to that person. Each retired ID is
unique and cannot be an active ID. A subset carries only its relevant people.
The private library's `Credits.md` records the evidence for these decisions.

For each extra reference in `links`, prefer `reader_label.es` or
`reader_label.en`. For older data lacking that field, use a generic localized
caption. In 1.1 the legacy string `label` contains research commentary.
In 1.1.1 it contains the short English title. The original commentary stays
in the private `Notes` files under `references`. Keep `book_url` separate.
The CSV and Parquet tables include the extra links, credited names, composer
aliases and former IDs. Nested cells in the CSV use JSON.

### Music and files

Every entry has a positive `edition_revision`, starting at 1 with this schema.
Only musician-approved entries have a desk `revision`. Preserve `approved`
and the exact original ABC and hash. A change to the parser or a release number
does not create a musician approval. Keep older releases and desk history.

- `key` is the opening ABC key declaration. `key_signatures` records changes.
  `tonal_center` and `tonal_note` are optional editorial readings. `metre`
  and `metres` describe the opening and subsequent time signatures.
- `tempo.bpm` is the effective opening quarter-note pulse. Its `source` is
  `manuscript`, `editorial` or `playback_default`. Read `marks` for changes,
  textual indications and beat units. The legacy `bpm` mirrors the opening.
- `route` lists one-based written bars in playback order, repeats included.
  `partial_bars` lists short bars. `bar_exceptions` identifies pickups and repeat
  fragments. `partial_joins` links complementary fragments along the route.
  Show metre warnings from `meter_errors` only.
- `chord_symbols` records visible harmony labels separately from
  `has_simultaneous_pitches`. Preserve all written voices.
- `abc` is exact editorial text. `download` is the portable ABC with private
  source notes removed and form and tempo retained. `canonical` contains
  written events in ticks, `events` contains timed performance in seconds.
  Text offsets use JavaScript UTF-16 units and refer to the exact `abc` file.
  Never reuse offsets after adding headers. The subset writer recalculates them.
- `scan`, `images`, `score`, `audio`, `alignment` and `editorial` point to
  sources, page images, engraving, synthesized performance, bar correspondences
  and decisions. `hashes` maps library-relative filenames to SHA-256.
  Private `review` links can lead to historical sessions outside the library.
  The portable index suppresses those links.

The full library also has a CSV and a Parquet table with one row per edition.
Keep source images paired by edition and page. Group training and evaluation
splits by work and check shared sources. Coverage mappings and editorial
readings have different evidentiary status from hand-labelled source notes.

## Build a private edition

Keep a private input directory with a catalog specification and the prepared
source assets. The full 1.1.4 `library/catalog.json` is a working example.
Keep the original index, review sessions, musical arrangements and release
notes in their original directories. They are historical materials. The
generic builder makes a compact private listening index. It never changes
the edition that supplied the input.

Supply the following in your JSON specification.

- Use `schema_version` `1.1`, a release version, an `edition` matching the
  new directory name, a `predecessor` naming the active directory (null for
  a first release), and the four catalog tables. People have names and
  alias lists. Choose stable IDs for each collection, person, composition
  and transcription.
- Each work supplies `id`, `slug`, `collection_id`, `work_id`, `edition_id`,
  `edition_revision`, `title`, `composer`, `composer_certainty`, `credits`,
  `genre`, `country`, `country_scope`, `approved`, `revision` and `tempo.source`.
  Preserve credit names, roles and sources. For a new draft set `approved`
  to false and `revision` to null. Approved works require the exact existing
  `abc_sha256` and a verified approval record.
- Provide distinct library-relative paths for `abc`, `scan`, `images`
  (a list of page PNGs), `score`, `audio`, `notes`, `alignment` and `editorial`.
  The notes file records the intended `route`. The alignment file records
  `edition_id` and ordered `bars` with `written_bar` numbers. The editorial
  file records `edition_id` and `decisions`. Declare each short or split
  bar in `bar_exceptions` with its `bar` number and the reason. Preserve
  the actual sources and explain all unusual lengths before sealing.
- Paths for derived files are optional. If `hashes` is supplied it must
  match every output work asset. A pre-existing `route` must match the
  parsed route. New works default to pending publication for all assets.
  Record changes to permissions only from explicit evidence.

Use a Python environment with the project dependencies and the existing
PyArrow package for this packaging step. The other commands do not import
PyArrow. Node, abc2svg and a Tinta y Aire checkout are needed here.

```sh
python3.11 scripts/collection_edition.py build "$NEW" "$SPEC" ../tinta-y-aire
```

The build stages in a fresh directory. It parses every exact ABC into
written and timed events, checks its standalone download, copies declared
assets and creates JSON, CSV and Parquet projections. It runs the site's
ABCJS reader, checks noteheads, voice, onset, duration, route and performed
pitches, builds into a temporary directory and reparses both localized
downloads. Its website report also covers composer joins and bilingual
source labels. The current reader supports one staff with overlays. The
written position of a part label survives a grace delay. For a marked trill,
the checker verifies alternating pitches, continuous timing and the return to
the principal pitch before comparing that attack with the sustained note in
the reference. Grace attacks still count individually.
Playback checks do not certify original source accuracy, accompaniment,
sound quality or musical approval.

Inspect the result, including the source mapping, approved files, actual
audio and scores. Check any external review links from their final location.
`checks/final.json` records automated results. Use `seal` only after the
editorial and delivery checks pass. `verify` checks the stored inventory.
`activate` verifies again and atomically switches `latest` if its predecessor
is still current. Activation is always a separate, deliberate step.

```sh
uv run python scripts/collection_edition.py seal "$NEW"
uv run python scripts/collection_edition.py verify "$NEW"
uv run python scripts/check_edition_site.py "$NEW" ../tinta-y-aire
uv run python scripts/collection_edition.py activate "$NEW"
```

To recheck the current edition use `verify` and `check_edition_site.py`
with `out/collection/latest`. The site command rebuilds in a temporary
folder and compares the current reader against the sealed playback report.
It leaves the site's `made/` folder alone.

## Select assets for a separate local export

The full release contains private material. For an export use a JSON object
mapping exact edition IDs to the requested assets. Allowed keys are `abc`,
`score`, `scan`, `images`, `audio`, `canonical`, `events`, `alignment` and
`editorial`. The `abc` choice supplies the tested standalone ABC and a minimal
site adapter. Original notes, working directories and unselected people and
files stay out of the selection. This example is a local test selection.

```json
{"apyl-086-llano": ["abc", "events"]}
```

```sh
uv run python scripts/collection_edition.py subset out/collection/latest selection.json /tmp/new-private-selection --private-preview
```

Choose a new output directory. Without `--private-preview`, the script requires
`publication.metadata` and every requested asset to be explicitly `cleared`
in the verified catalog. In 1.1 all are pending. Record future clearance in
a successor release. For a site or a dataset host, build only from a selected
export and verify the exported file list. These commands never upload files.

## Prepare and check a private Hugging Face dataset

Use a sealed edition with `library/Credits.md`, the same PyArrow environment
as the edition builder and a new directory outside the release. These commands
run locally. The repository ID fills in the examples on the dataset card.

```sh
python3.11 scripts/export_private_dataset.py "$EDITION" "$NEW_DIR" ../tinta-y-aire \
  --repo-id "$OWNER/$DATASET" > "$LOCAL_RECEIPT"
```

The export contains only `catalog.json`, `metadata.parquet`, `README.md`,
`Credits.md`, `ABC/`, `Downloads/`, `Events/`, `Alignments/` and `Images/`.
The catalog has `scope: private_dataset` and its own hash. It keeps the
sealed catalog's hash in `source_catalog_sha256`. Exact ABCs retain their
comments. For a correction, keep the original `edition_id`, `release_version`,
`abc_sha256` and written bar numbers. Review it in a [separate desk](REVIEW.md).

Keep receipts outside the upload folder. With explicit upload approval, check
the destination is private before transferring the files listed in the receipt.
Tag the verified commit with `v` followed by the release version. Always keep
that repository private. Use a fresh repository for any future cleared release.

Download the tag to an empty folder. Put the client's cache and Hub-managed
`.gitattributes` outside the clean copy. Check the file list and hashes against
the original receipt and use the folder containing `catalog.json` as the site input.

```sh
python3.11 scripts/export_private_dataset.py "$EDITION" "$CLEAN_DIR" ../tinta-y-aire \
  --repo-id "$OWNER/$DATASET" --verify-only > "$DOWNLOAD_RECEIPT"
cmp "$LOCAL_RECEIPT" "$DOWNLOAD_RECEIPT"
```

Both commands verify the sealed source, test the site's playback against its
report and rebuild both languages in a temporary folder. Keep the same website
checkout and exporter for receipt comparison. The Parquet split is `collection`.

## Public manuscripts and transcriptions

The [A Puño y Letra v1.1.5 dataset](https://huggingface.co/datasets/juancopi81/a-puno-y-letra/tree/v1.1.5)
contains 14 playable works. Five have musician approval and nine have AI
review only. Its catalog lists 81 more works awaiting permission. See the
[license by component](https://huggingface.co/datasets/juancopi81/a-puno-y-letra/blob/v1.1.5/LICENSE.md)
for the scope of CC BY 4.0.

Use a separate repository with a clean history. Keep the full private repository
private. The public site takes the directory containing the selected
`catalog.json`. Never point a public build at `latest/library`. Publication
permission and musician review are independent.

Supply a selection as above with exactly `["abc", "images", "alignment"]` for
each ID. The exporter verifies the sealed edition and all four permissions
including metadata. Prepare a reviewed dataset card and license in a separate
directory. Document the rights for each component, including images embedded
in Parquet. Use the same PyArrow environment for both checks.

Generate both exports from the same sealed private edition. With
`--include-pending`, the public exporter lists an unselected edition only
when its private `publication.listing` is explicitly `cleared`. All asset
permissions remain independent. Omitting the flag reproduces the previous
export format. A newly selected work is excluded from the waiting list.

The top-level `pending_works` list in `catalog.json` contains only `id`,
`edition_id`, `work_id`, `collection_id`, `title`, `alternative_titles`, `genre`,
`composer`, `composer_certainty` and `credits`. Credit fields are `person_id`,
`name`, `role`, `certainty` and a categorical `source`. The accompanying
`people` table includes each referenced person with only `person_id`, `name`
and `aliases`. An indistinct unnamed credit can remain unresolved. Only
`works` supplies music, files, maps, compositions and rows in the four
Parquet views. Review the resulting ID sets and credit values before upload.

```sh
python3.11 scripts/export_public_dataset.py "$EDITION" "$SELECTION" "$CARD_DIR" \
  "$NEW_DIR" ../tinta-y-aire --include-pending > "$LOCAL_RECEIPT"
python3.11 scripts/export_public_dataset.py "$EDITION" "$SELECTION" "$CARD_DIR" \
  "$CLEAN_DIR" ../tinta-y-aire --include-pending --verify-only > "$DOWNLOAD_RECEIPT"
cmp "$LOCAL_RECEIPT" "$DOWNLOAD_RECEIPT"
```

Both commands run offline. The second checks a clean copy of the tagged
download. Keep client caches, Hub-managed `.gitattributes` and receipts outside
the copy. The exporter checks the website's scan copies and line references,
then reparses both language downloads against the full edition. The receipt's
`downloadTerms` records the website's current sharing setting. Review the
site's public wording and download headers separately before deployment.

| Hub configuration | Parquet path | Each row represents |
| --- | --- | --- |
| `metadata` | `metadata.parquet` | One transcription with identifiers and file paths |
| `transcriptions` | `data/transcriptions.parquet` | One transcription including ABC text |
| `images` | `data/images.parquet` | One manuscript page with PNG bytes |
| `paired` (default) | `data/paired.parquet` | One page with the whole transcription and bar map |

Each configuration has one `collection` split. Keep versions and views of a
work together when creating evaluation splits. For individual files select
`ABC/*.abc`, `Images/*.png` or `Alignments/*.json`. The public ABC is the
clean download. The public catalog binds its offsets and `abc_sha256` to
those bytes. Private releases since 1.1.3 keep the correspondence to editorial
hashes in `checks/crosswalk.json`. Use the release version and edition ID to
resolve a public correction before [opening a proposal](REVIEW.md).

Before changing visibility with explicit approval, inspect the exact files
and history, verify the tag in a fresh directory and load every configuration.
Afterwards check anonymous selective downloads and the private repo's visibility.
