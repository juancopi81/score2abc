"""Assemble a new private library from prepared, credited source assets."""

from __future__ import annotations

import csv
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from urllib.parse import quote

from .edition import (
    ASSETS,
    EDITION_FIELDS,
    SCHEMA,
    asset,
    check_download,
    digest,
    file_list,
    music_fields,
    read_json,
    validate_catalog,
    write_json,
)
from .study import parse_music

# Keep the first release's column order. Nested CSV values are JSON.
COLUMNS = """collection_id work_id edition_id edition_revision title genre composer
composer_certainty country country_scope key metre tonal_center bpm chord_symbols status
approved revision written played book_url book_pages route abc score scan images audio
events canonical alignment editorial download abc_sha256 source_sha256""".split()
COPIED = ("abc", "scan", "score", "audio", "images", "notes", "alignment", "editorial")
DERIVED = ("canonical", "events", "download")


def _table_rows(data, columns=COLUMNS):
    people = {p["person_id"]: p for p in data["people"]}
    optional = [k for k in EDITION_FIELDS if any(k in w for w in data["works"])]
    for w in data["works"]:
        credits = [c for c in w["credits"] if c["role"] == "composer"]
        ids = [c["person_id"] for c in credits]
        yield {
            **{k: w[k] for k in columns},
            **{k: w.get(k) for k in optional},
            "tempo_source": w["tempo"]["source"],
            "composer_ids": ids,
            "source_credit": w["source_credit"],
            "credited_names": [c["name"] for c in credits],
            "composer_aliases": [n for i in ids if i for n in people[i]["aliases"]],
            "previous_composer_ids": [
                n for i in ids if i for n in people[i].get("previous_ids", [])
            ],
            "links": w["links"],
        }


def tables(library, data):
    # Only packaging uses the existing Parquet environment.
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Run the build with a Python environment containing PyArrow") from exc

    rows = list(_table_rows(data))
    path = library / "metadata.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    if pq.read_table(path).to_pylist() != rows:
        raise ValueError("Parquet metadata changed on round trip")
    with (library / "catalog.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                    for k, v in row.items()
                }
            )


def _work(source: Path, library: Path, w: dict):
    tag = w["edition_id"]
    pins = w.get("hashes", {})
    for kind in COPIED:
        for name in file_list(w, kind):
            target = library / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset(source, name), target)
            if pins and pins.get(name) != digest(target):
                raise ValueError(f"{tag}: unexpected input {name}")
    for kind, key in (("abc", "abc"), ("scan", "source"), ("audio", "audio"), ("score", "score")):
        value = digest(library / w[kind])
        field = key + "_sha256"
        if w.get(field, value) != value or (kind == "abc" and w["approved"] and field not in w):
            raise ValueError(f"{tag}: missing or changed {field}")
        w[field] = value

    abc = (library / w["abc"]).read_bytes().decode("utf-8")
    canonical, perf = parse_music(abc)
    download = library / w["download"]
    download.parent.mkdir(exist_ok=True, parents=True)
    download.write_text(check_download(abc, canonical, perf), encoding="utf-8")
    write_json(library / w["events"], perf)
    write_json(library / w["canonical"], canonical)
    fields = music_fields(abc, canonical, perf, w["tempo"]["source"])
    fields["tempo"] = {**w["tempo"], **fields["tempo"]}
    if w.get("route", fields["route"]) != fields["route"]:
        raise ValueError(f"{tag}: supplied playing order differs")
    w.update(fields)
    bars = canonical["measures"]
    w.update(
        written=len(bars),
        played=len(perf["visits"]),
        bpm=perf["bpm"],
        pages=len(w["images"]),
        status="approved" if w["approved"] else "draft",
        decision_count=len(read_json(library / w["editorial"])["decisions"]),
        partial_bars=[m["number"] for m in bars if m["duration_ticks"] != m["expected_ticks"]],
        has_simultaneous_pitches=any(
            len({h["onset_ticks"] for h in m["notes"]}) < len(m["notes"]) for m in bars
        ),
    )
    w.setdefault("seconds", perf["dur"])
    w.setdefault("chord_symbols", "present" if w["counts"]["chord_labels"] else "unmarked")
    w.setdefault("publication", {k: "pending" for k in ("metadata", *ASSETS)})
    for key in ("meter_errors", "partial_joins", "bar_exceptions", "links", "book_pages"):
        w.setdefault(key, [])
    for key in (
        "book_url",
        "book_page",
        "tonal_note",
        "tonal_center",
        "instrumentation",
        "work_country",
        "description",
    ):
        w.setdefault(key, None)
    w.setdefault("author", w["composer"])
    w.setdefault("source_credit", w["author"])
    hashes = {
        name: digest(library / name)
        for kind in (*ASSETS, "download", "notes")
        for name in file_list(w, kind)
    }
    if pins and hashes != pins:
        raise ValueError(f"{tag}: supplied asset hashes differ after assembly")
    # Keep the serialized order when replaying a pinned release.
    w["hashes"] = pins or hashes


def _index(data):
    def option(x):
        return escape(str(x or ""))

    people = {p["person_id"]: p for p in data["people"]}
    rows = []
    for w in data["works"]:
        names = [
            n for c in w["credits"] if c["person_id"] for n in people[c["person_id"]]["aliases"]
        ]
        aliases = " ".join([*names, *w.get("alternative_titles", [])])
        links = " · ".join(
            f'<a href="{quote(w[k])}">{name}</a>'
            for k, name in [
                ("download", "ABC"),
                ("score", "Score"),
                ("scan", "Manuscript"),
                ("editorial", "Decisions"),
            ]
        )
        rows.append(
            f"""<article data-alias="{option(aliases)}">
        <h2>{option(w['title'])}</h2>{option(w['composer'])} · {option(w['genre'])} · {w['status']}
        <p>{links}</p><audio controls preload="none" src="{quote(w['audio'])}"></audio></article>"""
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Private collection</title>
    <style>body{{margin:3vw auto;max-width:68rem;padding:1rem;font:16px system-ui;color:#213438}}
    h1,h2{{font-family:Georgia,serif}}a{{color:#116761}}
    article{{border-top:1px solid #adc2be;padding:1rem 0}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:2rem}}
    input{{font:inherit;padding:.7rem;width:min(32rem,90%);margin-bottom:1rem}}audio{{width:100%}}</style>
    <h1>Private edition {option(data["release_version"])}</h1>
    <p>{len(rows)} works · {sum(w["approved"] for w in data["works"])} approved</p>
    <input aria-label="Search" type="search" placeholder="Title, composer or genre">
    <main>{''.join(rows)}</main>
    <script>
    const fold=s=>s.normalize("NFD").replace(/[\u0300-\u036f]/g,"").toLowerCase();
    document.querySelector("input").oninput=e=>{{
      for(const a of document.querySelectorAll("article"))
        a.hidden=!fold(a.textContent+" "+a.dataset.alias).includes(fold(e.target.value.trim()));
    }};
    document.addEventListener("play",e=>{{
      for(const a of document.querySelectorAll("audio")) if(a!==e.target)a.pause();
    }},true);
    </script></html>"""


def assemble(spec: Path, stage: Path):
    """Stage only declared assets. Do not follow links or infer authorization."""
    data = read_json(spec)
    source = spec.resolve().parent
    library = stage / "library"
    if data["edition"] != stage.name or data["schema_version"] != SCHEMA or not data["works"]:
        raise ValueError("Expected the new edition name, a supported schema and at least one work")
    seen = {"catalog.json", "metadata.parquet", "catalog.csv", "index.html"}
    for w in data["works"]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", w["edition_id"]):
            raise ValueError("Invalid edition ID")
        w.setdefault("canonical", f"Events/{w['edition_id']}/canonical.json")
        w.setdefault("events", f"Events/{w['edition_id']}/events.json")
        w.setdefault("download", f"Downloads/{w['edition_id']}.abc")
        for key in (*COPIED, *DERIVED):
            for name in file_list(w, key):
                path = Path(name)
                if (
                    not path.parts
                    or path.is_absolute()
                    or ".." in path.parts
                    or path.as_posix() != name
                    or name.casefold() in seen
                ):
                    raise ValueError(f"Unsafe or repeated asset path: {name}")
                seen.add(name.casefold())
    library.mkdir()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda w: _work(source, library, w), data["works"]))
    write_json(library / "catalog.json", data)
    validate_catalog(library)
    tables(library, data)
    (library / "index.html").write_text(_index(data), encoding="utf-8")
    return data
