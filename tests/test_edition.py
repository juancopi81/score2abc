"""A small synthetic collection. No private sources or network access."""

import shutil
from copy import deepcopy
from pathlib import Path

import pytest

from score2abc import edition

needs_renderer = pytest.mark.skipif(
    not (shutil.which("node") and shutil.which("abc2svg")), reason="needs local ABC renderer"
)
ABC = (
    "X:1\nT:Example\nN:private\nS:local\n% note\nP:ABA\nM:3/4\nL:1/4\n"
    "Q:1/4=100\nK:C\nP:A\nc3 & F3 |\nP:B\n[K:D][Q:1/4=90] c3 & F3 |]\n"
)


def test_editorial_choices_use_version_instead_of_button_order():
    choice = {
        "comparison": [{"version": "other", "name": "F"}, {"version": "proposal", "name": "G"}],
        "id": "1.1.1",
        "bar": 1,
        "title": "Pitch",
        "source": "Staff",
        "confidence": "High on repeat",
        "musical_reason": "Repeat",
        "cue_seconds": 0,
        "priority": True,
    }
    (result,) = edition.editorial_decisions({"decisions": [choice]})
    assert (result["adopted"], result["alternatives"], result["confidence"]) == ("G", ["F"], "high")
    choice["comparison"][0]["version"] = "proposal"
    with pytest.raises(ValueError):
        edition.editorial_decisions({"decisions": [choice]})


def test_asset_must_be_a_file_inside_the_library(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    outside = tmp_path / "outside"
    outside.write_text("private")
    (lib / "alias").symlink_to(outside)
    for name in ("alias", "../outside", str(outside), "missing"):
        with pytest.raises(ValueError):
            edition.asset(lib, name)


@needs_renderer
def test_written_chord_at_graces_survives_clean_download_without_moving_attacks():
    abc = (
        "X:1\nT:Example\nM:3/4\nL:1/4\nQ:1/4=120\nK:C\n"
        '%%text Cifrado editorial. Uso privado.\n"C"c "G"{AB}d2 |]\n'
    )
    score = edition.normalize_abc(abc, include_performance=True)
    native = score.pop("performance")
    saved = deepcopy(native)
    edition.align_grace_chords(score, saved)
    assert saved["melody"] == native["melody"]
    first, second = saved["chords"]
    assert first["duration"] == second["start"] == 0.5
    assert native["chords"][1]["start"] > 0.5
    clean = edition.check_download(abc, score, saved, chord_timing="written_at_graces")
    assert clean == abc.replace("Uso privado.", "Tinta y Aire.")
    with pytest.raises(ValueError, match="performed chords"):
        edition.check_download(abc, score, saved)
    second["start"] += 0.01
    with pytest.raises(ValueError, match="performed chords"):
        edition.check_download(abc, score, saved, chord_timing="written_at_graces")
    native["chords"][1]["start"] -= 0.02
    with pytest.raises(ValueError, match="grace-group"):
        edition.align_grace_chords(score, native)


@needs_renderer
def test_clean_download_keeps_form_tempo_and_inline_keys():
    score = edition.normalize_abc(ABC, include_performance=True)
    perf = score.pop("performance")
    clean = edition.check_download(ABC, score, perf)
    assert clean == ABC.replace("N:private\nS:local\n% note\n", "")
    fields = edition.music_fields(ABC, score, perf, "editorial")
    assert fields["route"] == [1, 2, 1]
    assert [x["key"] for x in fields["key_signatures"]] == ["C", "D"]
    assert [(x["bar"], x["bpm"]) for x in fields["tempo"]["marks"]] == [(1, 100), (2, 90)]
    with pytest.raises(ValueError, match="tempo|performed"):
        edition.check_download(ABC.replace("100", "110"), score, perf)


def fixture_release(root: Path) -> dict:
    lib = root / "library"
    lib.mkdir(parents=True)
    canonical = edition.normalize_abc(ABC, include_performance=True)
    perf = canonical.pop("performance")
    row = {
        "edition_id": "edition-a",
        "collection_id": "volume",
        "work_id": "a",
        "id": 1,
        "edition_revision": 1,
        "approved": False,
        "revision": None,
        "status": "draft",
        "title": "Example",
        "credits": [{"person_id": "one"}],
        "composer": "Composer",
        "composer_certainty": "as_credited",
        "author": "Composer",
        "genre": "Waltz",
        "country": "CO",
        "country_scope": "collection",
        "work_country": None,
        "slug": "test",
        "tonal_center": None,
        "tonal_note": None,
        "book_url": None,
        "book_pages": [],
        "book_page": None,
        "links": [],
        "partial_bars": [],
        "partial_joins": [],
        "bar_exceptions": [],
        "meter_errors": [],
        "chord_symbols": "none_visible_in_manuscript",
        "has_simultaneous_pitches": True,
        "instrumentation": None,
        "decision_count": 0,
        "written": 2,
        "played": 3,
        "seconds": perf["dur"],
        "bpm": perf["bpm"],
        "pages": 1,
        "images": ["source.png"],
        "publication": {k: "pending" for k in ("metadata", *edition.ASSETS)},
        **edition.music_fields(ABC, canonical, perf, "editorial"),
    }
    for name in (
        "abc",
        "notes",
        "scan",
        "score",
        "audio",
        "canonical",
        "events",
        "alignment",
        "editorial",
        "download",
    ):
        row[name] = f"work.{name}"
        (lib / row[name]).write_text(name)
    for name in ("source.png", "index.html", "metadata.parquet"):
        (lib / name).write_text("fixture")
    (lib / row["abc"]).write_text(ABC)
    (lib / row["download"]).write_text(edition.download_abc(ABC))
    edition.write_json(lib / row["canonical"], canonical)
    edition.write_json(lib / row["events"], perf)
    edition.write_json(lib / row["notes"], dict(route=row["route"], private="secret"))
    edition.write_json(
        lib / row["alignment"],
        dict(edition_id="edition-a", bars=[{"written_bar": 1}, {"written_bar": 2}]),
    )
    edition.write_json(lib / row["editorial"], dict(edition_id="edition-a", decisions=[]))
    row["hashes"] = {
        p.name: edition.digest(p)
        for p in lib.iterdir()
        if p.name not in ("index.html", "metadata.parquet")
    }
    for key in ("abc", "scan", "score", "audio"):
        row[("source" if key == "scan" else key) + "_sha256"] = row["hashes"][row[key]]
    catalog = dict(
        edition=root.name,
        schema_version="1.1",
        release_version="1.1",
        predecessor="old",
        works=[row],
        people=[{"person_id": "one"}, {"person_id": "other"}],
        compositions=[{"work_id": "a"}],
        collections=[{"collection_id": "volume"}],
    )
    edition.write_json(lib / "catalog.json", catalog)
    playback = dict(
        edition_id="edition-a",
        written=canonical["counts"]["noteheads"],
        visits=3,
        attacks=len(perf["melody"]),
        inputs={
            k: row["hashes"][row[k]] for k in ("abc", "canonical", "events", "notes", "download")
        },
    )
    edition.write_json(root / "checks/playback.json", {"results": [playback]})
    edition.write_json(
        root / "checks/final.json",
        dict(status="pass", works=1, catalog_sha256=edition.digest(lib / "catalog.json")),
    )
    edition.seal(root)
    return row


def repin(root):
    pins = {
        str(p.relative_to(root)): edition.digest(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "release.json"
    }
    edition.write_json(
        root / "release.json", dict(edition=root.name, status="complete", sha256=pins)
    )


@needs_renderer
def test_retired_composer_ids_and_bilingual_links(tmp_path):
    root = tmp_path / "new"
    fixture_release(root)
    lib = root / "library"
    path = lib / "catalog.json"
    catalog = edition.read_json(path)
    one, other = catalog["people"]
    one["previous_ids"] = ["retired"]
    row = catalog["works"][0]
    link = {"url": "https://example.org/", "reader_label": {"es": "Partitura", "en": "Score"}}
    row["links"] = [link]

    def check():
        edition.write_json(path, catalog)
        edition.validate_catalog(lib)

    check()
    for invalid in (["one"], ["retired"], ["a", "a"], [" "], "not-a-list"):
        other["previous_ids"] = invalid
        with pytest.raises(ValueError, match="previous"):
            check()
    other["previous_ids"] = []
    row["credits"][0]["person_id"] = "retired"
    with pytest.raises(ValueError, match="Unresolved contributor"):
        check()
    row["credits"][0]["person_id"] = "one"
    for invalid in ({"es": "Partitura"}, {"es": " ", "en": "Score"}, "Score", None):
        link["reader_label"] = invalid
        with pytest.raises(ValueError, match="bilingual"):
            check()
    row["links"] = [{"url": "https://example.org/", "label": "Original research note"}]
    check()  # 1.1 libraries still verify.


@needs_renderer
def test_only_verified_successors_can_replace_latest(tmp_path):
    root = tmp_path / "new"
    row = fixture_release(root)
    with pytest.raises(ValueError, match="unsealed"):
        edition.seal(root)
    latest = tmp_path / "latest"
    latest.symlink_to("old")
    check = root / "checks/playback.json"
    original = check.read_bytes()
    edition.write_json(check, {"results": []})
    repin(root)
    with pytest.raises(ValueError, match="playback"):
        edition.activate(root)
    assert latest.readlink() == Path("old")
    check.write_bytes(original)
    repin(root)
    edition.activate(root)
    assert latest.readlink() == Path("new")
    edition.activate(root)
    next_root = tmp_path / "other"
    fixture_release(next_root)
    with pytest.raises(ValueError, match="predecessor"):
        edition.activate(next_root)
    assert latest.resolve() == root
    (root / "library" / row["audio"]).write_text("edited")
    with pytest.raises(ValueError, match="Changed release"):
        edition.verify_release(latest)


@needs_renderer
def test_subset_is_explicit_private_by_default_and_rebinds_offsets(tmp_path):
    lib = tmp_path / "release" / "library"
    row = fixture_release(lib.parent)
    out = tmp_path / "subset"
    requested = {"edition-a": ["abc", "events"]}
    for bad in (requested, {"missing": ["audio"]}, {"edition-a": ["notes"]}, {}):
        with pytest.raises(ValueError):
            edition.subset(lib, bad, out, preview=False)
        assert not out.exists()
    edition.subset(lib, requested, out, preview=True)
    catalog = edition.read_json(out / "catalog.json")
    assert catalog["scope"] == "private_preview"
    assert catalog["people"] == [{"person_id": "one"}]
    (result,) = catalog["works"]
    assert result["publication"] == dict.fromkeys(["metadata", "abc", "events"], "pending")
    assert result["decision_count"] == 0
    assert "scan" not in result and "audio" not in result
    assert set(result["hashes"]) == {row["download"], row["events"], result["notes"]}
    assert "secret" not in (out / result["notes"]).read_text()
    clean = (out / result["abc"]).read_text()
    assert result["tempo"]["marks"][0]["abc_offset"] == clean.index("Q:")
    assert "private" not in clean
    assert (
        edition.read_json(out / result["events"])
        == edition.normalize_abc(clean, include_performance=True)["performance"]
    )
    with pytest.raises(ValueError, match="new path"):
        edition.subset(lib, requested, out, preview=True)
    with pytest.raises(ValueError, match="outside"):
        edition.subset(lib, requested, lib / "inside", preview=True)


@needs_renderer
def test_title_and_review_provenance_validation(tmp_path):
    root = tmp_path / "release"
    fixture_release(root)
    library = root / "library"
    catalog = edition.read_json(library / "catalog.json")
    row = catalog["works"][0]
    row.update(
        alternative_titles=["First name"],
        review_release="1.1.3",
        visual_reviewer="ai",
        listening_reviewer="ai",
        listening_scope="full_route_with_and_without_written_chords",
    )
    edition.write_json(library / "catalog.json", catalog)
    assert not edition.validate_catalog(library)["works"][0]["approved"]
    for change in (
        {"alternative_titles": "A"},
        {"alternative_titles": ["a", "A"]},
        {"alternative_titles": ["example"]},
        {"alternative_titles": [""]},
        {"review_release": None},
        {"listening_reviewer": None},
        {"listening_scope": None},
        {"visual_reviewer": "unknown"},
    ):
        edition.write_json(library / "catalog.json", {**catalog, "works": [{**row, **change}]})
        with pytest.raises(ValueError, match="alternative title|review provenance"):
            edition.validate_catalog(library)


@needs_renderer
def test_public_dataset_checks_each_permission_and_round_trips(tmp_path, monkeypatch):
    from PIL import Image

    from scripts import export_public_dataset as public

    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "release"
    fixture_release(root)
    lib = root / "library"
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "README.md").write_text("Example")
    (docs / "LICENSE.md").write_text("Terms")
    (docs / "unrelated").write_text("secret")
    out = tmp_path / "public"
    selection = tmp_path / "selection.json"
    args = (root, selection, docs, out, tmp_path)
    edition.write_json(selection, {"edition-a": ["abc", "images", "alignment", "audio"]})
    with pytest.raises(ValueError, match="exactly"):
        public.prepare(*args)
    edition.write_json(selection, {"edition-a": ["abc", "images", "alignment"]})
    catalog = edition.read_json(lib / "catalog.json")
    row = catalog["works"][0]
    catalog["people"][0]["private"] = "secret"
    row.update(
        alternative_titles=["Former title"],
        review_release="1.1.3",
        visual_reviewer="ai",
        listening_reviewer="ai",
        listening_scope="full_route_with_and_without_written_chords",
    )
    catalog["compositions"][0]["alternative_titles"] = row["alternative_titles"]
    for kind, new in [("download", "tune.abc"), ("alignment", "bars.json")]:
        old = row[kind]
        (lib / old).rename(lib / new)
        row["hashes"][new] = row["hashes"].pop(old)
        row[kind] = new
    Image.new("L", (8, 8), 255).save(lib / "source.png")
    row["hashes"]["source.png"] = edition.digest(lib / "source.png")
    playback = edition.read_json(root / "checks/playback.json")
    playback["results"][0]["inputs"]["download"] = row["hashes"]["tune.abc"]
    edition.write_json(root / "checks/playback.json", playback)

    def save():
        edition.write_json(lib / "catalog.json", catalog)
        final = edition.read_json(root / "checks/final.json")
        final["catalog_sha256"] = edition.digest(lib / "catalog.json")
        edition.write_json(root / "checks/final.json", final)
        repin(root)

    allowed = dict.fromkeys(["metadata", "abc", "images", "alignment"], "cleared")
    row["publication"].update(allowed)
    for kind in allowed:
        row["publication"][kind] = "pending"
        save()
        with pytest.raises(ValueError, match="Uncleared"):
            public.prepare(*args)
        assert not out.exists()
        row["publication"][kind] = "cleared"
    save()
    monkeypatch.setattr(public, "check_site", lambda *args, **kwargs: {"pages": 1})
    result = public.prepare(*args)
    assert result == public.prepare(*args, verify_only=True)
    assert set(result["sha256"]) == {
        "ABC/tune.abc",
        "Images/source.png",
        "Alignments/bars.json",
        "catalog.json",
        "LICENSE.md",
        "README.md",
        "SHA256SUMS",
        *public.CONFIGS.values(),
    }
    assert "secret" not in (out / "catalog.json").read_text()
    published = edition.read_json(out / "catalog.json")
    assert published["compositions"][0]["alternative_titles"] == ["Former title"]
    (record,) = published["works"]
    assert all(record[key] == row[key] for key in edition.EDITION_FIELDS)
    assert "notes" not in record and record["publication"] == allowed
    assert record["abc_sha256"] == edition.digest(out / "ABC/tune.abc") != row["abc_sha256"]
    for config, path in public.CONFIGS.items():
        (example,) = pq.read_table(out / path).to_pylist()
        assert all(example[key] == row[key] for key in edition.EDITION_FIELDS)
        assert not example["approved"] and example["revision"] is None
        assert ("abc" in example) == (config in {"transcriptions", "paired"})
        assert ("image" in example) == (config in {"images", "paired"})
        if "image" in example:
            assert example["image"]["bytes"] == (lib / "source.png").read_bytes()
        if "abc" in example:
            assert example["abc"] == edition.download_abc(ABC)
    (out / "other.abc").write_text("unselected")
    with pytest.raises(ValueError, match="does not match"):
        public.prepare(*args, verify_only=True)


@needs_renderer
def test_proposal_desk_keeps_provenance_and_never_changes_the_edition(tmp_path):
    from score2abc.review import ReviewApp, ReviewError
    from score2abc.workspace import edition_desk
    from scripts.build_collection_review_dashboard import load_reviews

    source = tmp_path / "release"
    work = fixture_release(source)
    catalog = edition.read_json(source / "library/catalog.json")
    catalog["works"][0].update(approved=True, revision=11, status="approved")
    edition.write_json(source / "library/catalog.json", catalog)
    checks = edition.read_json(source / "checks/final.json")
    checks.update(catalog_sha256=edition.digest(source / "library/catalog.json"))
    edition.write_json(source / "checks/final.json", checks)
    repin(source)

    dest = tmp_path / "desk"
    with pytest.raises(ValueError, match="edition IDs"):
        edition_desk(source, dest, ["other"])
    assert not dest.exists()
    assert edition_desk(source, dest, ["edition-a"]) == 1
    assert not list(dest.rglob("review.json"))
    assert load_reviews(dest)[0]["state"] == "reviewed"
    desk = ReviewApp(dest)
    result = desk.work("test")
    assert result["edition_base"]["revision"] == 11
    assert result["edition_base"]["approved"]
    assert result["revision"] == 0 and result["review_state"] == "unreviewed"
    assert result["abc"] == ABC
    assert {s["kind"] for s in result["sources"]} == {"pdf", "page"}
    proposal = ABC.replace("c3", "d3", 1)
    desk.save("test", dict(abc=proposal, review_state="draft", revision=0))
    assert ReviewApp(dest).work("test")["abc"] == proposal
    assert load_reviews(dest)[0]["state"] == "draft"
    assert (source / "library" / work["abc"]).read_text() == ABC
    assert edition.verify_release(source) == catalog
    (dest / "test/base.abc").write_text(proposal)
    with pytest.raises(ReviewError, match="base changed"):
        desk.work("test")


@needs_renderer
def test_assemble_prepared_assets_without_copying_private_siblings(tmp_path, monkeypatch):
    from score2abc import assembly
    from score2abc.study import new_directory

    source = tmp_path / "source"
    fixture_release(source)
    spec = source / "library/catalog.json"
    data = edition.read_json(spec)
    data.update(edition="new-release")
    row = data["works"][0]
    row["credits"][0].update(name="C.", role="composer")
    row["alternative_titles"] = ["Earlier title"]
    data["people"][0].update(aliases=["C."])
    for k in (
        "hashes",
        "publication",
        "canonical",
        "events",
        "download",
        "source_sha256",
        "counts",
    ):
        row.pop(k)
    edition.write_json(spec, data)
    (source / "library/unused-private-note").write_text("private")
    monkeypatch.setattr(assembly, "tables", lambda lib, epoch: list(assembly._table_rows(epoch)))
    dest = tmp_path / data["edition"]
    with new_directory(dest) as root:
        assembly.assemble(spec, root)
    built = edition.validate_catalog(dest / "library")
    result = built["works"][0]
    assert not (dest / "library/unused-private-note").exists()
    assert (dest / "library" / result["abc"]).read_text() == ABC
    assert result["route"] == [1, 2, 1]
    assert set(result["publication"].values()) == {"pending"}
    assert "Composer" in (dest / "library/index.html").read_text()
    assert "Earlier title" in (dest / "library/index.html").read_text()
    assert next(assembly._table_rows(built))["alternative_titles"] == ["Earlier title"]
    for field, value in (
        ("abc", "../out"),
        ("download", row["abc"]),
        ("route", [1]),
        ("abc_sha256", "fake"),
    ):
        broken = edition.read_json(spec)
        broken.update(edition="reject")
        broken["works"][0][field] = value
        edition.write_json(source / "library/bad.json", broken)
        with pytest.raises(ValueError), new_directory(tmp_path / "reject") as root:
            assembly.assemble(source / "library/bad.json", root)
        assert not (tmp_path / "reject").exists()
