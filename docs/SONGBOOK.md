# Tinta y Aire songbook

One private master pins completed collection editions and holds the decisions
about what may be shared. A build writes two independent directories. Only
the files under `public/` are candidates for public distribution. Keep the
master, the build root, the full export, review pages, checks, repository
history and approval records private.

The master is local. A change to the music starts in a new source edition.
Pin that edition and reconcile the permission rows before building. A change
to a grant starts in the master. Never edit either generated dataset, patch
the live songbook repositories or promote a Hub snapshot to the master.
The old [A Puño y Letra archive](https://huggingface.co/datasets/juancopi81/a-puno-y-letra)
keeps its original v1.1.5 tag for citations. New editions belong here.

The [public songbook](https://huggingface.co/datasets/juancopi81/tinta-y-aire/tree/v1.3.1)
started at v1.0.0 with the 14 playable works and 81 listings of A Puño y Letra
v1.1.5. Songbook v1.0.1 corrected the license heading and suggested credit.
Version 1.1.0 added three lead sheets from printed piano scores in *Mundo al Día*
with credited images and bar maps. Version 1.2.0 added *Teresita* and
*Olaya Herrera* with ABC and metadata only.

Version 1.3.0 added 27 lead sheets from *Hojas Sueltas*. Version 1.3.1
lists 111 further works by name in `catalog.json` alone. These include 81
from *A Puño y Letra*, 17 from *Mundo al Día* and 13 from *Hojas Sueltas*.
The default `transcriptions` view covers all 46 playable works. The `images`
and `paired` views each have 34 pages from 22 works. The `sections` view
indexes 36 sections across five sets, including 16 movements.

The songbook and source collection versions serve different purposes.
`release_version` identifies the songbook. Each work's `source_release` pins
its collection edition. Existing collection tags and links remain valid.

## Sets and movements

Keep the complete performing order and a single ABC in the edition row.
A numbered dance in a set can have its own address without becoming a new
composition or a separate approval. Assign a distinct work ID only when
there is evidence of an independent work. Keep the IDs of existing sections
when the labels, order or boundaries change.

For a mapped set, `works[].sections` partitions the entire route into
contiguous ranges of visits. `first_visit` and `last_visit` are inclusive,
starting at one. To play a section, use
`route.slice(first_visit - 1, last_visit)` in JavaScript. Seek and stop on
those visits in the full player timeline so tempo, key and repeats survive.
`source_bars` is a sorted list of distinct physical bars for comparison.
For example, a section visiting 4, 5, 4, 6 has three distinct source bars
and four visits. A written return can refer to the same physical bar.

The optional `sections` view in `data/sections.parquet` joins to
`transcriptions` by `edition_id` within the same version. Use `section_id`
for links and `label.es` or `label.en` for display. Count only rows with
`kind == "movement"` as movements. Other kinds are `introduction`, `return`,
`coda` and `ending`. Mark an incomplete part with `completeness` equal to
`fragment` or `gap`. Omit the view when no visible edition has sections.
Grouping training and evaluation examples by work keeps linked sections,
repeated pages and the complete edition together.

## Piano readings from separate sources

A collection with `collection_type: editorial` can bring together independent
prints and manuscripts. Keep the institution, byline and record with each
work. A handwritten piano score uses `source_kind: manuscript`,
`source_instrumentation: piano` and `arrangement: editorial_lead_sheet`.
For multiple display pages, the alignment has an ordered `display_pages`
list instead of the earlier single `display_page`. Retain each page's source
hash. Identify a system by both its page and its number within that page.

In the JSON catalog, `editorial_notes` distinguishes source readings from
reduction choices. The optional `comparisons` list records a representative
difference per source bar. `reduction_losses` distinguishes the selected
line from a study alternative. `source_gaps` records missing material.
Keep full study notes and two-hand MusicXML private. Only reader-facing
bilingual annotations belong in the exportable fields.

Some piano studies use `chord_timing: written_at_graces`. The chord begins
on the beat while a grace group delays its principal attack. Check the
written offset, the recorded displacement and the principal pitch before
reproducing that clock. Compare the full result to the pinned events,
including the end of the preceding chord. Leave melody timing intact.

## Paired releases

The public v1.0.1 credit correction left the private upload at v1.0.0.
Both builds used the same master and permissions. Preserve those tags.
From v1.1.0, build both folders once and use one new songbook
version for both repositories. Verification checks the version, source
edition and musician approval on both sides. The cleaned public ABC can
have a different file hash from the annotated private ABC.

For each candidate, compare with the last public tag, check the source
credits and review every new asset permission. A date can trigger a rights
review. It does not grant permission. Keep evidence in the private sheet.
After authorization for both uploads, verify the private tag and access
controls first. Restore the public tag signed out. Record both commits and
catalog hashes against the same build digest. If either step fails, leave
the website on the last tested release. Never move a published tag.

The site takes a single public version in `public.json`. After a successful
restore, change that pin, regenerate the lock with `npm run build:public`
and run `npm test` on the site branch. Check the playable and listings counts
against the catalog. Keep the private dataset out of this build. A new work
in a supported collection needs no per-piece page or routing edits. Check
bilingual attribution, reuse terms and bar mapping when introducing a new
source type or collection. Website deployment is a separate decision.

## Using the master

Run from the project root with the [local tools](../README.md#local-setup).
Building also uses PyArrow. The commands run locally and leave both
`out/collection/latest` and the website checkout alone.

```sh
MASTER=out/songbook/master
uv run python scripts/songbook.py plan "$MASTER"
```

A fresh checkout has no private materials. To initialize a **new** master,
supply one or more verified source roots. Resolve the collection symlink
once and use the portable piano edition with its manifest and pairs.

```sh
uv run python scripts/songbook.py init "$MASTER" out/collection/latest "$PIANO_EDITION"
```

The resulting `master.json` records relative paths, versions and hashes.
The source editions stay in place. For a different source release use a
fresh master directory. Reconcile rights with the prior sheet by stable
ID and the actual affected files. Check prior withdrawals explicitly.
Initialization reads the source permissions and never edits an existing sheet.

Schema 3 masters list every nonplayable edition by name unless its
`listing` is `withheld`. Before moving a previous master to schema 3, review
every pending listing and mark any exceptions in the new sheet. Keep the
original snapshot for verification. Schemas 1 and 2 retain their original
rule requiring an explicit `cleared` listing.

Schema 2 and 3 masters keep `printed_credits` in `master.json`, keyed by the
permanent `work_id`. For a piano study, the songbook derives its single
lead-sheet ID as `<work_id>-lead`. Keep that work ID even if the title
or attribution is revised. Earlier schema 1 masters still resolve their
original study IDs. During migration, retain a private crosswalk from
each previous ID to its new one, with the work ID and original ABC hash.
Use that crosswalk when an older correction references a study ID.

For a printed name, enter `{"text": "F. Example", "status": "present"}`
using the visible spelling and initials. Omit introductory words such
as “Por”. For a damaged credit store only the legible fragment with
`partial`. Unsigned prints use `absent` with null text. Unchecked entries
default to `unreviewed`. The catalog and tables expose `printed_credit`
and `printed_credit_status` alongside the normalized `composer`. Keep
composer identity and degree of certainty independent of the byline.

Edit **only** `permissions.csv` for a clearance change. Preserve UTF-8, the
header and each identity. Give each field one of `pending`, `withheld` or
`cleared`. Record the basis for any new permission in the private
`decision` column. A new grant without a decision stops the build.
Blank or unknown values, duplicate records and missing works also stop it.
Record separate evidence, dates and open questions in `composition_basis`,
`piano_setting_basis` and `scan_basis`. These private columns cannot grant
permission. Only the explicit asset fields drive the export. Never distribute
the sheet, master, or crosswalk in either dataset.

| Decision | Public result |
| --- | --- |
| Both `metadata` and `abc` cleared | Playable edition with clean ABC and catalog metadata. |
| Playable with `images`, `alignment` or `audio` cleared | Include only the individually cleared extras. Audio means the verified MP3. |
| No playable edition and `listing` pending or cleared | Only identifiers, titles, genre and contributor credits in `pending_works`. |
| No playable edition and `listing` withheld | No entry. A person shared with another visible work can still appear. |

The private catalog records the effective names-only permission as
`listing: cleared` for default listings. The CSV keeps the original decision.
This default grants no permission for full metadata, research notes, files
or table rows. Review names, aliases and credits before publishing. A playable
edition appears only in `works`.

For example, to release a transcription without reproducing the page, clear
`metadata` and `abc` and withhold `images`. Decide separately about the map.
To withdraw a playable edition and its name, withhold both `abc` and `listing`.
A new build affects future releases only. It cannot take back existing downloads
or old repository history. Musician approval has no effect on these permissions.

## Build, inspect and sign off

Use a new directory named after the songbook version on each pass. Supply a
local copy of the previous public selection for a comparison. The example
assumes the same arrangement of local folders as the first release.

```sh
NEXT=out/songbook/1.3.2
uv run --with pyarrow python scripts/songbook.py build "$MASTER" "$NEXT" \
  --website ../tinta-y-aire --baseline out/songbook/1.3.1/public \
  --card-dir "$PUBLIC_DOCS"
uv run python scripts/songbook.py verify "$MASTER" "$NEXT"
```

Omit `--baseline` for a first comparison without a reference. With no
`--card-dir`, the build produces a local preview with sign-off disabled.
For a release provide a reviewed `README.md` and `LICENSE.md`. Check version,
file links, download views, review wording and the license for every component.
The songbook license heading and suggested credit should identify the new
songbook tag. Credit the underlying collection separately.

- Open `REVIEW.html` locally to filter by title, composer, collection and
  visibility. Review the exact public files, the names-only list and
  `build.json` for changes in visibility, assets, metadata and approvals.
- The checks cover source integrity, private playback, public selection,
  both language downloads and printed-source handling. Inspect warnings in
  `checks/private.json`. Printed attribution, editorial chord credit, mapping
  or collection terms issues on the public side block sign-off.
- The build captures both inputs in `checks/`. Rechecking the current master
  catches drift in the pinned editions, the CSV or the delivered files.
  Use the full digest the publisher has reviewed for the decision below.

```sh
uv run --with pyarrow python scripts/songbook.py approve "$MASTER" "$NEXT" --digest "$REVIEWED_DIGEST"
uv run --with pyarrow python scripts/songbook.py verify "$MASTER" "$NEXT" --require-approval --rebuild
```

The approval records an explicit publisher decision for these exact bytes.
It is a local receipt. It grants no rights, changes no musical approvals and
performs no network operation. Verification reconciles public metadata, people,
listings, permission fields and clean ABC against the private export and master.
Approval and `verify --rebuild` independently regenerate all files in a temporary
directory using the reviewed public card and license. Use the same renderer
and PyArrow version throughout a release. A different writer can change
Parquet bytes. Investigate mismatches before approving any replacement.

## Publish a pair

Use the local receipt of the last verified release. Keep these receipts
outside Git. Pin the private dataset ID in the ignored local file
`out/songbook/hub.json` under the JSON key `private`. Use its full
`owner/dataset` name. This file contains no credentials. The tool requires
the local destination to match the last verified receipt and checks access
on the Hub. The optional Hub client uses your existing Hugging Face login.
For the current release you can check both heads and tags without writing
anything to the Hub.

```sh
PRIOR=out/songbook/release-v1.3.1/verified.json
uv run --with huggingface_hub python scripts/songbook.py verify "$MASTER" out/songbook/1.3.1 \
  --require-approval --live-receipt "$PRIOR"
```

For a new candidate, use the paired command. The default checks the prior
receipt, public comparison, local approval, exact reproducibility, destinations,
remote heads, old tags, visibility and new tag availability. It performs no upload.

```sh
uv run --with huggingface_hub --with pyarrow python scripts/songbook.py publish "$MASTER" "$NEXT" \
  --website ../tinta-y-aire --previous "$PRIOR" --digest "$REVIEWED_DIGEST"
```

Only after explicit approval for **both** uploads, repeat that command with
`--execute`. It sends changed files from the reviewed inventories to the
fixed private and public repositories in that order. It refuses deletions,
uses the expected parent commit, never moves a tag and verifies that anonymous
access to the private dataset fails. Each tag is restored in fresh storage,
checked file by file and tested with the website. Public reads are signed out.

Each restore uses a separate, empty download cache beside its destination.
On filesystems that support hard links the verified files share space with
the temporary cache until it closes. Otherwise the tool copies the files
and needs room for a second copy of that dataset during verification.

Two remote commits cannot be atomic. The command saves a commit receipt for
each side in `release-v<version>/`. After an interruption, inspect the receipts
and rerun the read-only check before resuming the same approved build. If
either head moved without its receipt, stop and reconcile the discrepancy.
Do not reset a branch, adopt remote edits or invent a receipt. A credential
holder can still edit the Hub directly. Limit write access accordingly.
Only a verified pair earns `verified.json`. Check the hosted views and
update the site pin separately after that. This command never deploys.

## Data and site integration

Join collections, compositions, editions and people by `collection_id`,
`work_id`, `edition_id` and `person_id`. A local number or title can repeat.
Sort or filter on genre and composer without duplicating a score. Filenames
include the edition ID. Read the paths in `catalog.json`.

The full study export contains source images, bar maps, ABC, canonical and
performed events and, for piano sources, a separate `piano` MusicXML path.
Original PDFs, recordings and research notes stay in the source editions.
`edition_revision` tracks editorial changes. `revision` records a musician's
review when present. Printed reductions retain their own chord provenance
and source bar counts. A lead sheet can return to an earlier written bar.
A printed page uses `systems[].area` and explicit one-based `bars[].system`
links. Do not derive the highlighted system from the ABC bar number.
For a printed reduction, credit the publication, issue and source repository
in the page and localized ABC. Explain which melody and chord symbols the
editors derived. Anonymous works have separate catalog identities and no
named composer filter. The site excludes per-bar reduction choices from
its count of transcription disputes. Group page crops from the same source
together when splitting data for evaluation.

Each export has metadata and transcription views per playable edition.
Images and paired views have one row per included page, so their counts can
differ. Empty views are omitted. The transcription view is the default when
any playable score lacks images. Listings appear only in the catalog.
