"""All PDF and retrieval fixtures are generated locally."""

import csv
import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from scripts import score_intake as intake

poppler = pytest.mark.skipif(
    not (shutil.which("pdfinfo") and shutil.which("pdftoppm")), reason="Poppler unavailable"
)


def row(n=1):
    return dict(
        rank=str(n),
        batch="Start",
        title=f"Example {n}",
        alias="",
        composer="Author",
        genre="Dance",
        imprint="Historical print",
        source_date="1870",
        library="Example",
        record=f"#{n:05}",
        pages="1",
        url=f"https://example.org/items/{n}",
        catalogue_rights="Public Domain",
        proposed_file=f"{n:02}-example.pdf",
        check="Look",
    )


def grant(r):
    return dict(
        pdf="https://example.org/score.pdf",
        catalogue=r["url"],
        record=r["record"],
        edition=r["imprint"],
        year=1870,
        public_domain_evidence="Fixture",
        automated_access_basis="Fixture",
    )


def shortlist(tmp_path, count=2):
    path = tmp_path / "list.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row()))
        writer.writeheader()
        writer.writerows(row(i + 1) for i in range(count))
    inbox = tmp_path / "input"
    inbox.mkdir()
    return path, inbox, tmp_path / "report"


def pdf(color="white"):
    data = io.BytesIO()
    Image.new("RGB", (60, 80), color).save(data, "PDF")
    return data.getvalue()


def test_name_hints_never_override_conflicting_catalogue_number(monkeypatch):
    monkeypatch.setattr(intake, "origin_ids", lambda path: set())
    rows = [dict(row(), title="Prueba"), dict(row(2), title="Prueba larga")]
    assert intake.match(Path("Prueba-lárga.pdf"), rows)[0] == "2"
    assert intake.match(Path("IMSLP1-prueba-larga.pdf"), rows)[0] == "1"
    assert intake.match(Path("IMSLP3-prueba.pdf"), rows)[0] is None
    assert intake.match(Path("01.pdf"), rows)[0] == "1"
    assert intake.match(Path("unknown.pdf"), rows)[0] is None
    monkeypatch.setattr(intake, "origin_ids", lambda path: {"#2"})
    assert intake.match(Path("IMSLP1-prueba.pdf"), rows)[0] is None


def test_no_access_from_label_or_restricted_download_handler(monkeypatch):
    def no_network(*args):
        pytest.fail("Unexpected direct request")

    monkeypatch.setattr(intake, "get", no_network)
    for host in intake.MANUAL:
        r = dict(row(), url=f"https://{host}/record")
        with pytest.raises(ValueError):
            intake.fetch(r, dict(grant(r), pdf=f"https://{host}/score.pdf"))
    for changes in [
        dict(edition="other"),
        dict(year=2025),
        dict(automated_access_basis=""),
        dict(record="other"),
        dict(pdf="https://other.example.org/source"),
    ]:
        with pytest.raises(ValueError):
            intake.fetch(row(), dict(grant(row()), **changes))
    monkeypatch.setattr(intake, "get", lambda url, limit: b"User-agent: *\nDisallow: /score.pdf")
    with pytest.raises(ValueError, match="Provider"):
        intake.fetch(row(), grant(row()))


@poppler
def test_content_addressed_snapshot_conflicts_and_duplicates(tmp_path):
    csv_file, inbox, dest = shortlist(tmp_path)
    data = pdf()
    (inbox / "01.pdf").write_bytes(data)
    (inbox / "IMSLP01.pdf").write_bytes(data)
    (inbox / "error.pdf").write_bytes(b"<html>login</html>")
    (inbox / "truncated.pdf").write_bytes(data[:-20])
    (inbox / "unknown.pdf").write_bytes(pdf("black"))
    first = intake.refresh(csv_file, inbox, dest)
    assert first["unique_pdfs"] == 2 and first["duplicate_copies"] == 1
    assert len(first["issues"]) == 3
    a, b = first["items"]
    assert a["status"] == "inspect" and b["status"] == "needs_file"
    assert (dest / a["files"][0]["path"]).read_bytes() == data
    assert "input/" in (dest / "index.html").read_text()
    assert first == intake.refresh(csv_file, inbox, dest)
    assert len(list((dest / "runs").iterdir())) == 1
    (inbox / "02.pdf").write_bytes(data)
    conflict = intake.refresh(csv_file, inbox, dest)
    assert all(r["status"] == "conflict" for r in conflict["items"])
    assert len(list((dest / "runs").iterdir())) == 2
    assert json.loads((dest / "queue.json").read_text()) == conflict


@poppler
def test_checked_downloads_and_interactive_fallback(tmp_path, monkeypatch):
    paths = shortlist(tmp_path)
    original = paths[0].read_text()
    paths[0].write_text(original.replace("#00001,1,", "#00001,3,"))
    calls = []

    def get(url, limit):
        calls.append(url)
        return b"User-agent: *\nAllow: /" if url.endswith("robots.txt") else pdf()

    monkeypatch.setattr(intake, "get", get)
    report = intake.refresh(*paths, grants={"1": grant(row()), "2": grant(row())})
    assert [r["status"] for r in report["items"]] == ["page_check", "needs_file"]
    assert (paths[1] / "01.pdf").exists()
    assert not (paths[1] / "02.pdf").exists()
    intake.refresh(*paths, grants={"1": grant(row())})
    assert len(calls) == 2
    monkeypatch.setattr(
        intake,
        "get",
        lambda url, limit: (
            b"User-agent: *\nAllow: /" if url.endswith("robots.txt") else b"<html></html>"
        ),
    )
    report = intake.refresh(*paths, grants={"2": grant(row(2))})
    assert report["items"][1]["status"] == "needs_file"
    assert not (paths[1] / "02.pdf").exists()


@poppler
def test_visual_match_for_opaque_filename_and_no_override_of_catalogue(tmp_path):
    paths = shortlist(tmp_path)
    inbox = paths[1]
    raw = pdf()
    (inbox / "scan.pdf").write_bytes(raw)
    start = intake.refresh(*paths)
    sha = start["issues"][0]["sha256"]
    matches = {sha: dict(rank="2", url=row(2)["url"], evidence="Imprint on cover")}
    second = intake.refresh(*paths, matches=matches)
    assert second["items"][1]["status"] == "inspect"
    assert second["items"][1]["files"][0]["identification"] == matches[sha]
    (inbox / "IMSLP1.pdf").write_bytes(raw)
    conflict = intake.refresh(*paths, matches=matches)
    assert all(r["status"] == "conflict" for r in conflict["items"])
    matches[sha]["url"] = row()["url"]
    with pytest.raises(ValueError, match="visual match"):
        intake.refresh(*paths, matches=matches)
