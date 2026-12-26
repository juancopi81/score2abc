"""Check public visibility and compare delivered bytes independently of filenames."""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path

from score2abc.edition import asset, digest, read_json
from score2abc.songbook import visibility
from scripts.export_public_dataset import LISTING_FIELDS

ASSETS = ("abc", "images", "alignment", "audio")


def _selection(root):
    catalog = read_json(asset(root, "catalog.json"))
    if catalog["scope"] != "cleared_selection":
        raise ValueError("Expected a local public selection")
    entries, media, approvals = {}, {}, {}
    for kind, table in (("playable", "works"), ("listed", "pending_works")):
        for r in catalog.get(table, []):
            key = r["edition_id"]
            if key in entries:
                raise ValueError(f"Repeated public edition {key}")
            entries[key] = kind
            if kind == "listed":
                if set(r) != set(LISTING_FIELDS):
                    raise ValueError(f"Unsafe listing {key}")
                continue
            approvals[key] = [r["approved"], r["revision"]]
            expected = {}
            for field in ASSETS:
                if field not in r:
                    continue
                names = r[field] if field == "images" else [r[field]]
                if not names or r["publication"][field] != "cleared":
                    raise ValueError(f"Unexpected public asset {field}")
                for page, name in enumerate(names, 1):
                    sha = digest(asset(root, name))
                    media[key, field, page] = expected[name] = sha
            if expected != r["hashes"] or expected[r["abc"]] != r["abc_sha256"]:
                raise ValueError(f"Public file hashes differ for {key}")
    return catalog, entries, media, approvals


def compare_public(root, baseline, policies):
    catalog, entries, media, approvals = _selection(root)
    visible = {k: visibility(p) for k, p in policies.items() if visibility(p) != "private"}
    expected = {
        (k, kind)
        for k, p in policies.items()
        if visibility(p) == "playable"
        for kind in ASSETS
        if p[kind] == "cleared"
    }
    if entries != visible or expected != {(k, kind) for k, kind, _ in media}:
        raise ValueError("Public projection disagrees with permissions")
    if not baseline:
        return None
    prior, old, previous, reviewed = _selection(baseline)
    shared = previous.keys() & media.keys()
    changed = {k for k in shared if previous[k] != media[k]}
    old_rows = {r["edition_id"]: r for r in prior["works"]}
    metadata = {}
    for row in catalog["works"]:
        key = row["edition_id"]
        if key not in old_rows:
            continue
        before = old_rows[key]
        fields = (row.keys() | before.keys()) - {*ASSETS, "hashes", "abc_sha256"}
        for field in sorted(fields):
            if field not in row or field not in before or before[field] != row[field]:
                metadata.setdefault(field, []).append(key)
    return {
        "baseline": prior["release_version"],
        "catalog_sha256": digest(asset(baseline, "catalog.json")),
        "visibility": {
            k: [old.get(k, "private"), entries.get(k, "private")]
            for k in sorted(old.keys() | entries.keys())
            if old.get(k) != entries.get(k)
        },
        "same": dict(Counter(k[1] for k in sorted(shared - changed))),
        "added": sorted(media.keys() - previous.keys()),
        "removed": sorted(previous.keys() - media.keys()),
        "changed": sorted(changed),
        "metadata_changes": metadata,
        "changed_tables": [
            k for k in ("collections", "people", "compositions") if catalog[k] != prior[k]
        ],
        "review_changes": sorted(
            k for k in approvals.keys() & reviewed.keys() if approvals[k] != reviewed[k]
        ),
        "same_listings": catalog.get("pending_works", []) == prior.get("pending_works", []),
    }


def _summary(delta):
    if delta is None:
        return "No previous public selection was supplied."
    same = delta["same"]
    base = (
        f"Compared with {delta['baseline']}, {same.get('abc', 0)} ABCs, "
        f"{same.get('images', 0)} images and {same.get('alignment', 0)} maps match byte for byte. "
    )
    if delta["same_listings"] and not any(
        delta[k] for k in ("added", "removed", "changed", "visibility", "review_changes")
    ):
        return base + "Listings, visibility and musician approvals are unchanged."
    return base + (
        f"Files added {len(delta['added'])} · removed {len(delta['removed'])} · "
        f"changed {len(delta['changed'])}. Visibility changes {len(delta['visibility'])}. "
        f"Musician review changes {len(delta['review_changes'])}. "
        + ("The listings match." if delta["same_listings"] else "The listings differ.")
    )


def write_review(stage, report):
    data = read_json(stage / "private/catalog.json")
    selected = {r["edition_id"]: r for r in read_json(stage / "public/catalog.json")["works"]}
    titles = {c["collection_id"]: c["title"] for c in data["collections"]}
    labels = {"playable": "Playable", "listed": "Names only", "private": "Private only"}
    counts = Counter()
    rows = []
    for r in data["works"]:
        state = visibility(r["publication"])
        counts[state] += 1
        collection = escape(titles[r["collection_id"]])
        title, composer = escape(r["title"]), escape(r["composer"])
        if r["composer_certainty"] != "as_credited":
            composer += " · " + escape(r["composer_certainty"].replace("_", " "))
        links = []
        if state == "playable":
            public = selected[r["edition_id"]]
            for kind, caption in zip(ASSETS, ("ABC", "Image", "Map", "Audio"), strict=True):
                if kind not in public:
                    continue
                paths = public["images"] if kind == "images" else [public[kind]]
                links.extend(f'<a href="public/{escape(p)}">{caption}</a>' for p in paths)
        study = f'<a href="private/{escape(r["abc"])}">ABC</a>'
        if r.get("piano"):
            study += f' <a href="private/{escape(r["piano"])}">Piano</a>'
        rows.append(
            f'<tr data-state="{state}" data-collection="{collection}">'
            f"<td><strong>{title}</strong><small>{composer}</small></td>"
            f'<td>{collection} <small>№ {r["id"]}</small></td>'
            f'<td><span class="{state}">{labels[state]}</span></td>'
            f'<td>{" ".join(links) or "—"}</td><td>{study}</td></tr>'
        )
    buttons = {"all": len(rows), **{s: counts[s] for s in labels}}
    replacements = {
        "VERSION": report["version"],
        "BUTTONS": "".join(
            f'<button data-key="{k}" aria-pressed="{str(k == "all").lower()}">'
            f'{labels.get(k, "All works")} <b>{n}</b></button>'
            for k, n in buttons.items()
        ),
        "COLLECTIONS": "".join(f"<option>{escape(t)}</option>" for t in titles.values()),
        "ROWS": "\n".join(rows),
        "DELTA": escape(_summary(report["changes"])),
        "WARNINGS": escape(" · ".join(report["warnings"]) or "No printed source issues detected."),
        "STATUS": escape(
            "Blocked · " + " · ".join(report["blockers"])
            if report["blockers"]
            else "Local preview · Requires separate publisher approval"
        ),
    }
    html = Path(__file__).with_suffix(".html").read_text("utf-8")
    for name, value in replacements.items():
        html = html.replace("{{" + name + "}}", value)
    (stage / "REVIEW.html").write_text(html, encoding="utf-8")
