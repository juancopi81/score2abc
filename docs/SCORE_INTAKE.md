# Private piano score intake

Use a dedicated local inbox for complete, authorized PDFs. Keep it and all
output under an ignored experiment directory. Preserve the supplied PDFs
unchanged. The intake prepares a queue for visual inspection. It makes no
musical decisions and grants no publication or image rights.

## Run offline

From the repository root, point `SHORTLIST` at a reviewed CSV and `RUN` at a
new private folder or a previous intake for that shortlist. Install Poppler
for `pdfinfo` and `pdftoppm`. Pillow is already a project dependency.

```sh
mkdir -p "$RUN/inbox"
uv run python scripts/score_intake.py "$SHORTLIST" "$RUN/inbox" "$RUN"
```

Open `index.html` to filter the checklist. Browser ticks are reminders.
`queue.json` describes actual files. Keep PDF files directly inside the
inbox. A complete scan can retain its original filename. The proposed name
or a two-digit rank such as `01.pdf` also works. The tool uses catalogue
numbers, the local macOS download origin when available, names and aliases.
It retains originals by SHA-256 in `objects/`, renders every page at preview
size, keeps a cover thumbnail, reports duplicates and saves each distinct
queue under `runs/`. It refreshes only the current queue and checklist.

The CSV fields are `rank,batch,title,alias,composer,genre,imprint,source_date,library,record,pages,url,catalogue_rights,proposed_file,check`.
Use a unique positive rank and a unique record per library. Leave unknown
page counts blank. Extra columns remain private. Keep ranks stable.

| Status | What to do |
| --- | --- |
| `needs_file` | Check unmatched files under `issues` before asking for another copy. |
| `page_check` | Inspect covers, unnumbered leaves, continuations and endings. Document why the count differs. |
| `conflict` | Resolve conflicting identities or multiple editions. Never merge on title alone. |
| `inspect` | Confirm title, composer, edition, completeness and every system on the actual pages. |

For a cryptic filename, inspect the scan and pass `--matches "$RUN/matches.json"`
on each refresh. Key this private JSON by the exact PDF hash. Each value
contains the rank as a string, the catalogue URL in `url` and the observed
evidence in `evidence`. Conflicting catalogue numbers still require review.
Retain each source hash and verified reading separately from the intake.

## Limited direct retrieval

The default is offline. A library listing or a free-access label alone never
authorizes automatic retrieval. The current Bogotá catalogue, its National
Library target and IMSLP require manual retrieval for this selection. Use
ordinary catalogue pages. Never automate restricted links, cookies, waits,
sign-ins or redirected downloads.

For another provider, only after verifying an eligible historical public-domain
edition and explicit permission for automated retrieval, an operator may supply
`--fetch-approved FILE`. Use a trusted local JSON object keyed by rank. Each
entry names the exact `catalogue` URL, `record`, `edition` matching the imprint,
`year`, `public_domain_evidence`, `automated_access_basis` and a direct same-host
HTTPS `pdf` URL. Never put tokens in these URLs. Only whole years more than 95
years back qualify with year-only dates. The tool checks provider rules,
rejects redirects and validates the PDF before saving it. It preserves the
reviewed retrieval evidence in `receipts/`. A rejection leaves the item for
human review. Validate actual edition identity and applicable rights again
before any release.

When the studies are complete, follow the [songbook guide](SONGBOOK.md).
Keep work, edition, historic publication and holding institution distinct.
A new editorial collection needs bilingual site terms and source-specific
attribution. Never substitute an issue number or a publication date for an
undated manuscript.
