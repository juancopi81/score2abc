---
pretty_name: "$title · $version"
language:
- es
- en
tags:
- music
- sheet-music
- abc-notation
- optical-music-recognition
configs:
- config_name: default
  data_files:
  - split: collection
    path: metadata.parquet
---

# $title · $version

**Edición privada para estudio y revisión.** Hay $works transcripciones y $pages páginas
manuscritas. Para tocar una obra, abre su archivo ABC en `Downloads/`. Para cotejarla con
el manuscrito, busca su número en `Images/` y consulta la correspondencia de compases en
`Alignments/`. Un músico ha aprobado $approved transcripciones. Las otras $drafts siguen en
borrador. No redistribuyas estos materiales.

**Private study edition.** This collection pairs handwritten music with performing
transcriptions prepared in score2abc for Tinta y Aire. A musician has approved
$approved of the $works transcriptions. The other $drafts are editorial drafts.
Keep the repository and its history private. Approval concerns the music.
It grants no permission to publish or redistribute any asset.$listing_note

## Choose what to download

The table contains one row per transcription. The single split named
`collection` represents the complete edition. Sign in locally with an account
that has access. Use the release tag for a reproducible selection.

```python
from datasets import load_dataset

rows = load_dataset(
    "$repo_id", revision="v$version", split="collection", token=True
)
print(rows[0]["title"], rows[0]["download"], rows[0]["images"])
```

For playable ABCs only, use the following selection.

```python
from huggingface_hub import snapshot_download

folder = snapshot_download(
    repo_id="$repo_id",
    repo_type="dataset",
    revision="v$version",
    allow_patterns=["catalog.json", "Downloads/*.abc"],
    token=True,
)
```

Use `["metadata.parquet", "Images/*.png", "ABC/*.abc", "Alignments/*.json"]`
for manuscript pairs. Omit `allow_patterns` to get the complete dataset.
For Tinta y Aire, the dataset root is the folder containing `catalog.json`.

## Reading the files

| File or directory | Contents |
| --- | --- |
| `catalog.json` | Schema $schema with collections, people, compositions, transcriptions and SHA-256 hashes of the included work files |
| `metadata.parquet` | Searchable metadata and relative paths, including the list of manuscript pages for each transcription |
| `Downloads/` | Playable ABCs with form and tempo retained and private source commentary removed |
| `ABC/` | Exact editorial ABCs, including original comments and credit wording |
| `Images/` | $pages scanned page images in PNG format, including damaged or faint passages |
| `Alignments/` | Written bars mapped to manuscript pages and systems where available |
| `Events/` | Written events in `canonical.json` and timed performances in `events.json` |
| [Credits.md](Credits.md) | Evidence for composer names, alternate spellings and attribution choices |

Join by `edition_id` and follow the paths in the table. Catalogue numbers can have
gaps. A composition can have multiple readings. Group them by `work_id` and check
shared sources if you create training and evaluation splits.

Written bars and performed visits count from one. Repeats can visit a bar
several times. Written time uses 384 ticks per quarter note. Performed time uses
seconds. Text offsets refer to the exact `ABC/` files in UTF-16 code units.
Use a player that supports part order, inline tempo changes and voice overlays.

## Scope and limitations

The manuscript images preserve the source damage. Tempo, returns, harmonies and
missing passages may require editorial judgment. Bar mappings do not supply pixel
coordinates or human labels for individual notes. Country describes the collection.
Consult the catalog for current composer certainty and approval status.

The dataset omits manuscript PDFs, engraved scores, audio, review links, private
decision records, working notes and archives. Decision counts summarize the local
edition. Comments in exact ABC files can refer to its offline evidence.
`source_catalog_sha256` identifies the original sealed catalog. The private
export has its own catalog hash because it lists only the assets included here.
