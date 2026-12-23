# Private collection editions

Use `out/collection/latest/library/catalog.json` for local development. Resolve
the symlink once at build start and record the edition name and catalog SHA-256.
For a reproducible build pin the concrete directory. The first private 1.1
release is `a_puno_y_letra_1_1`. Release `a_puno_y_letra_1_1_1` updates its
composer identities and reference labels while retaining schema 1.1. Earlier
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

## Build and verify locally

Stage a **new** sibling directory. Generate both event views from the same
unchanged ABC with `normalize_abc(text, include_performance=True)` and detach
`performance` before storing the written view. Use the returned performance
for synthesis. This path updates existing overlay voices before pitch
assignment in abc2svg 1.22.1. Old frozen batch scripts can contain a different
parser path. Recheck affected comparisons and keep prior evidence intact.
Use `score2abc.edition.check_download` to reparse and compare portable ABCs.

The 1.1 private directory keeps its release-specific source mappings, identity
registry, rendering recipes, website comparison and archive checks under
`tools/`. These depend on the local source batches. Treat them as records of
that build. Leave sealed directories intact.

For a staged release set `NEW` to the new directory. The independent check
requires the Tinta y Aire checkout and its ABCJS reader. It supports a single
staff with overlays. It checks written voice, pitch, onset and duration,
route and performed melody pitches with multiplicity per visit. The check
does not compare synthesizer timbres, articulation or accompaniment.

```sh
node scripts/check_edition_playback.mjs "$NEW/library" ../tinta-y-aire > "$NEW/checks/playback.json"
```

Run the release's source, approval, archive, audio, browser and site checks.
Only after success write `checks/final.json` with `status` set to `pass`,
`catalog_sha256` and the integer count `works`. Record supporting evidence.
Set catalog `predecessor` to the previous directory name. The following local
commands seal once, verify the file inventory and switch a relative symlink
atomically. Only the last command changes the current edition.

```sh
uv run python scripts/collection_edition.py seal "$NEW"
uv run python scripts/collection_edition.py verify "$NEW"
uv run python scripts/collection_edition.py activate "$NEW"
```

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
