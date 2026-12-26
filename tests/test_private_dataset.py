"""Synthetic data only. The private dataset command never needs a Hub connection."""

from pathlib import Path

import pytest

from score2abc.edition import digest, write_json
from scripts import export_private_dataset as export


def source():
    files = {
        "abc": "ABC/01 Example.abc",
        "download": "Downloads/01 Example.abc",
        "canonical": "Events/01/canonical.json",
        "events": "Events/01/events.json",
        "images": ["Images/01-1.png", "Images/01-2.png"],
        "alignment": "Alignments/01.json",
        "notes": "Notes/01.json",
        "scan": "Manuscripts/01.pdf",
        "score": "Scores/01.pdf",
        "audio": "Recordings/01.mp3",
        "editorial": "Editorial/01.json",
    }
    row = dict.fromkeys(export.TABLE)
    row.update(
        **files,
        edition_id="example",
        approved=True,
        revision=7,
        status="approved",
        abc_sha256="original",
        decision_count=3,
        credits=[],
        links=[],
        source_credit="Composer",
        tempo={"source": "editorial"},
        review="../desk",
        batch="private",
        new_private_field="secret",
    )
    row["hashes"] = {name: key for key in files for name in export.file_list(row, key)}
    row["hashes"][row["abc"]] = row["abc_sha256"]
    return dict(
        schema_version="1.1",
        edition="synthetic",
        release_version="1.2.3",
        as_of="2026-01-01",
        works=[row],
        collections=[{"title": "Example", "unrelated": "private"}],
        people=[],
        compositions=[],
    )


def test_hub_selection_keeps_both_abcs_and_drops_private_links():
    original = source()
    original["works"][0].update(
        alternative_titles=["Alias"],
        visual_reviewer="ai",
        listening_reviewer="ai",
        listening_scope="excerpts",
        review_release="1.1.3",
    )
    data = export.projection(original, "source-hash")
    (row,) = data["works"]
    assert data["source_catalog_sha256"] == "source-hash"
    assert row["approved"] and row["revision"] == 7 and row["decision_count"] == 3
    assert row["alternative_titles"] == ["Alias"]
    assert row["listening_reviewer"] == "ai" and row["review_release"] == "1.1.3"
    assert row["hashes"][row["abc"]] == row["abc_sha256"] == "original"
    assert row["hashes"][row["download"]] == "download"
    assert len(row["hashes"]) == 7
    assert "private" not in data["collections"][0].values()
    assert (
        not {"review", "batch", "score", "notes", "scan", "audio", "editorial", "new_private_field"}
        & row.keys()
    )
    assert original["works"][0]["review"] == "../desk"
    text = export.card(data, "example/private")
    assert "v1.2.3" in text and "split: collection" in text
    assert "path: metadata.parquet" in text


@pytest.mark.parametrize(
    "path", ["Notes/1.abc", "ABC/../private.abc", "/ABC/1.abc", "ABC/file.txt"]
)
def test_wrong_asset_location_is_rejected(path):
    data = source()
    data["works"][0]["abc"] = path
    with pytest.raises(ValueError, match="path"):
        export.projection(data, "source-hash")


@pytest.mark.parametrize(
    "text", ["/Users/test/score", "file:///home/demo", "../review", "a@a.test"]
)
def test_local_traces_are_rejected(text):
    with pytest.raises(ValueError, match="sensitive"):
        export.check_text("example", text)


def test_export_and_check_are_create_once_and_require_exact_inventory(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    release = tmp_path / "source"
    library = release / "library"
    data = source()
    (work,) = data["works"]
    for path in work["hashes"]:
        file = library / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(path)
        work["hashes"][path] = digest(file)
    work["abc_sha256"] = work["hashes"][work["abc"]]
    (library / "Credits.md").write_text("Credits")
    write_json(library / "catalog.json", data)
    pins = {f"library/{k}": digest(library / k) for k in ("catalog.json", "Credits.md")}
    write_json(release / "release.json", {"sha256": pins})
    write_json(
        release / "checks/playback.json",
        {"results": [{"inputs": {"notes": "local", "abc": work["abc_sha256"]}, "visits": 3}]},
    )
    playback = {"results": [{"inputs": {"abc": work["abc_sha256"]}, "visits": 3}]}
    monkeypatch.setattr(export, "verify_release", lambda _: data)
    monkeypatch.setattr(export, "audit", lambda *args: (playback, {"pages": 1}))
    out = tmp_path / "export"
    args = (release, out, "owner/example", Path("site"))
    result = export.prepare(*args)
    assert len(result["sha256"]) == 11
    assert export.prepare(*args, verify_only=True) == result
    playback["results"][0]["visits"] = 4
    with pytest.raises(ValueError, match="playback"):
        export.prepare(*args, verify_only=True)
    playback["results"][0]["visits"] = 3
    with pytest.raises(FileExistsError):
        export.prepare(*args)
    (out / "trace.txt").write_text("unlisted")
    with pytest.raises(ValueError, match="Unexpected dataset entry"):
        export.prepare(*args, verify_only=True)
    (out / "trace.txt").unlink()
    (out / work["abc"]).write_text("tampered")
    with pytest.raises(ValueError, match="Changed dataset file"):
        export.prepare(*args, verify_only=True)
