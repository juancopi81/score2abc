"""Materialize private and rights-filtered songbooks from verified local editions."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from PIL import Image

from score2abc.edition import (
    EDITION_FIELDS,
    align_grace_chords,
    asset,
    check_download,
    digest,
    music_fields,
    read_json,
    write_json,
)
from score2abc.songbook import Collection, visibility
from score2abc.study import parse_music
from scripts.export_public_dataset import (
    CREDIT_FIELDS,
    FIELDS,
    include_listings,
    inventory,
    write_tables,
)
from scripts.export_public_dataset import (
    SONGBOOK_CONFIGS as CONFIGS,
)

# New internal edition fields never become public by default.
METADATA = (
    *FIELDS,
    *EDITION_FIELDS,
    *"""slug credits author book_pages book_page tempo metres route counts key_signatures
    partial_bars meter_errors bar_exceptions partial_joins instrumentation work_country
    has_simultaneous_pitches tonal_note source_credit source_kind chord_origin arrangement
    source_title issue source_date source_page source_record source_repository printed_chords
    printed_credit printed_credit_status written_source_bars source_instrumentation
    sections editorial_notes source_gaps reduction_losses completeness chord_timing""".split(),
)


def _pick(row, fields):
    return {k: row[k] for k in fields if k in row}


def _merge(index, key, record):
    if index.setdefault(key, record) != record:
        raise ValueError(f"Conflicting shared identity {key}")


def _catalog(sources, policies, version, public):
    collections, people, compositions = [], {}, {}
    for source in sources:
        visible = [
            r
            for r in source.data["works"]
            if not public or visibility(policies[r["edition_id"]]) != "private"
        ]
        if not visible:
            continue
        meta = source.data["collections"][0]
        collections.append(
            _pick(meta, ("collection_id", "title", "country", "source_credit", "collection_type"))
        )
        needed = set()
        for row in visible:
            for credit in row["credits"]:
                if set(credit) != CREDIT_FIELDS:
                    raise ValueError("Unexpected contributor fields")
                if credit["person_id"]:
                    needed.add(credit["person_id"])
            if public and visibility(policies[row["edition_id"]]) != "playable":
                continue
            comp = _pick(row, ("work_id", "title", "alternative_titles"))
            _merge(compositions, row["work_id"], comp)
        seen = set()
        for person in source.data["people"]:
            key = person["person_id"]
            if key in seen:
                raise ValueError(f"Duplicate person {key} in {source.id}")
            seen.add(key)
            if key in needed:
                _merge(people, key, _pick(person, ("person_id", "name", "aliases")))
                needed.remove(key)
        if needed:
            raise ValueError(f"Missing people in {source.id}")
    if not public:
        for source in sources:
            for person in source.data["people"]:
                current = people.get(person["person_id"])
                if current and person.get("previous_ids"):
                    current["previous_ids"] = sorted(
                        set(current.get("previous_ids", [])) | set(person["previous_ids"])
                    )
    return dict(
        schema_version="1.1",
        release_version=version,
        songbook_version=version,
        edition=f"tinta-y-aire-{version}",
        scope="cleared_selection" if public else "private_dataset",
        collections=collections,
        people=list(people.values()),
        compositions=list(compositions.values()),
        works=[],
    )


def _copy(root: Path, name: str, sha: str, target: Path):
    src = asset(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as f, target.open("xb") as g:
        shutil.copyfileobj(f, g)
    if digest(target) != sha:
        raise ValueError(f"Changed input {name}")


def _private_work(source: Collection, r: dict, policy: dict, root: Path):
    lib = source.root / "library"
    key = r["edition_id"]
    out = _pick(r, METADATA)
    out.update(
        publication={**r["publication"], **policy},
        source_release=source.data["release_version"],
        source_sha256=r["source_sha256"],
        links=r["links"],
        hashes={},
    )
    out.setdefault("alternative_titles", [])
    out.setdefault("country_scope", "collection")
    out.setdefault("source_kind", "manuscript")
    out.setdefault("source_title", source.data["collections"][0]["title"])
    if r.get("author"):
        out.setdefault("source_credit", r["author"])
    out.setdefault("written_source_bars", r["written"])
    out.setdefault("arrangement", "transcription")
    out.setdefault("chord_origin", "written" if r["chord_symbols"] == "present" else "unmarked")

    def copy(name, destination):
        _copy(lib, name, r["hashes"][name], root / destination)
        out["hashes"][destination] = r["hashes"][name]
        return destination

    out["abc"] = copy(r["abc"], f"ABC/{key}.abc")
    out["abc_sha256"] = out["hashes"][out["abc"]]
    out["alignment"] = copy(r["alignment"], f"Alignments/{key}.json")
    out["images"] = [copy(name, f"Images/{key}-{i}.png") for i, name in enumerate(r["images"], 1)]
    out["events"] = copy(r["events"], f"Events/{key}/events.json")
    if source.pairs:
        out.update(publication_authorized=False, musical_source=r["musical_source"])
        out["publication"].pop("recording", None)
        files = source.pairs[r["work_id"]]["files"]
        piano = files["piano"]
        out["piano"] = f"Piano/{key}.musicxml"
        _copy(source.root, piano["path"], piano["sha256"], root / out["piano"])
        out["hashes"][out["piano"]] = piano["sha256"]
        text = (root / out["abc"]).read_text("utf-8")
        canon, perf = parse_music(text)
        saved = read_json(root / out["events"])
        if perf["chords"] != saved["chords"] and r.get("source_instrumentation") == "piano":
            align_grace_chords(canon, perf)
            out["chord_timing"] = "written_at_graces"
        if perf != saved or canon["route"] != r["route"]:
            raise ValueError(f"Changed piano reduction playback {key}")
        out["canonical"] = f"Events/{key}/canonical.json"
        write_json(root / out["canonical"], canon)
        out["hashes"][out["canonical"]] = digest(root / out["canonical"])
        fields = music_fields(text, canon, perf, r["tempo"]["source"])
        fields["tempo"] = {**r["tempo"], **fields["tempo"]}
        out.update(fields)
        out["download"] = out["abc"]
        out.update(approval_source=r["approval_source"], approval_reduction=r["approval_reduction"])
    else:
        out["canonical"] = copy(r["canonical"], f"Events/{key}/canonical.json")
        out["download"] = copy(r["download"], f"Downloads/{key}.abc")
    return out


def _public_work(source, original, row, private, root):
    key = row["edition_id"]
    policy = row["publication"]
    out = _pick(row, (*METADATA, "source_release"))
    out["links"] = [_pick(link, ("url", "reader_label")) for link in row["links"]]
    out["publication"] = {"metadata": "cleared", "abc": "cleared"}
    canonical = read_json(private / row["canonical"])
    perf = read_json(private / row["events"])
    text = check_download(
        (private / row["abc"]).read_bytes().decode(),
        canonical,
        perf,
        chord_timing=row.get("chord_timing"),
    )
    if not source.pairs and text.encode() != (private / row["download"]).read_bytes():
        raise ValueError(f"Unverified standalone download {key}")
    # Public offsets refer to the stripped ABC, not the editorial file.
    parsed, played = parse_music(text)
    if row.get("chord_timing") == "written_at_graces":
        align_grace_chords(parsed, played)
    fields = music_fields(text, parsed, played, row["tempo"]["source"])
    fields["tempo"] = {**row["tempo"], **fields["tempo"]}
    out.update(fields)
    out["abc"] = row["abc"]
    dest = root / out["abc"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(text.encode())
    out["abc_sha256"] = digest(dest)
    out["hashes"] = {out["abc"]: out["abc_sha256"]}
    for kind in ("images", "alignment", "audio"):
        if policy[kind] != "cleared":
            continue
        out["publication"][kind] = "cleared"
        if kind == "audio":
            if source.pairs:
                track = source.pairs[row["work_id"]]["files"]["site"]
                folder, name, sha = source.root, track["path"], track["sha256"]
            else:
                folder, name = source.root / "library", original[kind]
                sha = original["hashes"][name]
            if not name.endswith(".mp3"):
                raise ValueError("Expected a verified MP3 recording")
            out[kind] = f"Recordings/{key}.mp3"
            _copy(folder, name, sha, root / out[kind])
            out["hashes"][out[kind]] = sha
            continue
        out[kind] = row[kind]
        for name in row[kind] if kind == "images" else [row[kind]]:
            _copy(private, name, row["hashes"][name], root / name)
            out["hashes"][name] = row["hashes"][name]
            if kind == "images":
                with Image.open(root / name) as im:
                    if im.format != "PNG" or set(im.info) - {"dpi"}:
                        raise ValueError(f"Inspect image metadata for {name}")
                    im.verify()
    return out


def _preview_docs(folder, data, public, counts):
    configs = [
        f"- config_name: {name}\n  data_files:\n  - split: collection\n    path: {CONFIGS[name]}"
        for name in counts
    ]
    if configs:
        default = "paired" if all(w.get("images") for w in data["works"]) else "transcriptions"
        i = list(counts).index(default)
        configs[i] = configs[i].replace("  data_files:", "  default: true\n  data_files:")
    header = "---\nconfigs:\n" + "\n".join(configs) + "\n---\n\n" if configs else ""
    title = f"Tinta y Aire · {data['release_version']}"
    intro = (
        "Local public candidate awaiting publisher review." if public else "Private study edition."
    )
    lines = [header + "# " + title, intro, f"{len(data['works'])} playable editions."]
    if public:
        lines.append(
            f"{len(data['pending_works'])} listings await permission in "
            "`pending_works`. Only names, credits and identifiers are included for them."
        )
        (folder / "LICENSE.md").write_text(
            "# Local candidate\n\nThis build grants no new rights. Review the applicable terms "
            "for each collection, transcription and source image before distribution.\n",
            encoding="utf-8",
        )
    else:
        lines.append(
            "Piano MusicXML readings and editorial lead sheets are distinct. "
            "Keep this folder and its history private."
        )
        lines.append(
            "The two exports share a songbook version and master. "
            "Only the separate public selection is distributed for reuse. "
            "The per-asset `publication` fields govern that selection. "
            "A piano pair's `publication_authorized` flag refers to the full study, "
            "including its MusicXML. Each `source_release` identifies the original edition."
        )
    lines.extend(
        [
            "Use `collection_id`, `work_id` and `edition_id` to join the catalog and tables. "
            "The number `id` is local to a collection. Approval is separate from AI review.",
            "## Download options",
        ]
    )
    lines.extend(f"- `{k}` includes {n} rows in `{CONFIGS[k]}`." for k, n in counts.items())
    if "sections" in counts:
        lines.append(
            "Join sections to a lead sheet by `edition_id`. For each section take "
            "`route[first_visit - 1:last_visit]` in Python. Count movements with "
            "`kind == 'movement'`. Introductions, returns and codas have their own rows."
        )
    if "paired" in counts:
        lines.append(
            "Image and paired views include only works with an included page. "
            "Alignment is optional. Use the transcriptions view for every ABC."
        )
    (folder / "README.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


def _check_license(card: str, terms: str, version: str) -> None:
    """Check the songbook's versioned Hub citation independently of its source collection."""
    link = re.search(
        r"^license_link: (https://huggingface\.co/datasets/[\w.-]+/tinta-y-aire)/blob/(\S+)$",
        card,
        re.MULTILINE,
    )
    if not link:
        return
    repo, path = link.groups()
    tag = f"v{version}"
    if path != f"{tag}/LICENSE.md" or terms.splitlines()[:1] != [f"# Tinta y Aire · {tag}"]:
        raise ValueError("License link and heading must match the songbook release")
    credit = terms.partition("## Crédito sugerido · Suggested credit")[2].split("\n## ", 1)[0]
    if f"[*Tinta y Aire*, {tag}]({repo}/tree/{tag})" not in credit:
        raise ValueError("Suggested credit must link to this songbook release")


def _finish(folder, data, public, card_dir=None):
    write_json(folder / "catalog.json", data)
    counts = write_tables(folder, data)
    if card_dir is None:
        _preview_docs(folder, data, public, counts)
    else:
        text = asset(card_dir, "README.md").read_text("utf-8")
        terms = asset(card_dir, "LICENSE.md").read_text("utf-8")
        _check_license(text, terms, data["release_version"])
        for name, contents in (("LICENSE.md", terms), ("README.md", text)):
            if not contents.strip():
                raise ValueError(f"Empty publication document {name}")
            (folder / name).write_text(contents, encoding="utf-8")
        configs = [
            line.split(":", 1)[1].strip()
            for line in text.splitlines()
            if line.startswith("- config_name:")
        ]
        if (
            sorted(configs) != sorted(counts)
            or f"v{data['release_version']}" not in text
            or any(f"path: {CONFIGS[k]}" not in text for k in counts)
        ):
            raise ValueError("Dataset card must describe this version and its available views")
    files = inventory(folder)
    expected = {name for r in data["works"] for name in r["hashes"]}
    expected.update({"catalog.json", "README.md", *(CONFIGS[k] for k in counts)})
    if public:
        expected.add("LICENSE.md")
    if files.keys() != expected:
        raise ValueError("Unexpected export inventory")
    (folder / "SHA256SUMS").write_text(
        "".join(f"{sha}  {name}\n" for name, sha in files.items()), encoding="utf-8"
    )
    return counts


def export(sources, policies, stage, card_dir=None):
    private, public = stage / "private", stage / "public"
    private.mkdir()
    public.mkdir()
    full = _catalog(sources, policies, stage.name, False)
    selected = _catalog(sources, policies, stage.name, True)
    for source in sources:
        for r in source.data["works"]:
            policy = policies[r["edition_id"]]
            row = _private_work(source, r, policy, private)
            full["works"].append(row)
            if visibility(policy) == "playable":
                selected["works"].append(_public_work(source, r, row, private, public))
    # Resolve names only from collections contributing to the public candidate.
    include_listings(selected, dict(people=selected["people"], works=full["works"]))
    return {
        "private": _finish(private, full, False),
        "public": _finish(public, selected, True, card_dir),
    }
