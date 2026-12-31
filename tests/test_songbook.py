"""Local release tests with fabricated scores and permissions only."""

import csv
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image
from test_edition import fixture_release, needs_renderer, repin

from score2abc.edition import digest, read_json, write_json
from score2abc.songbook import (
    BASIS,
    COLUMNS,
    LEGACY_COLUMNS,
    PERMISSIONS,
    Collection,
    apply_printed_credits,
    check_sections,
    collection,
    initial,
    initialize,
    load_master,
    read_permissions,
    records,
    visibility,
)
from scripts import songbook
from scripts.export_songbook import _catalog, _check_license, export
from scripts.songbook_review import compare_public


def permissions(**values):
    return {**dict.fromkeys(PERMISSIONS, "pending"), **values}


def section(work, n, start, end, bars, kind="movement"):
    return dict(
        section_id=f"{work}-s{n}",
        kind=kind,
        label={"es": f"Parte {n}", "en": f"Part {n}"},
        first_visit=start,
        last_visit=end,
        source_bars=bars,
        completeness="complete",
    )


def test_sections_partition_visits_with_repeats_and_written_returns():
    route = [1, 2, 3, 2, 3, 1]
    sections = [
        section("set", 1, 1, 1, [1], "introduction"),
        section("set", 2, 2, 5, [2, 3]),
        section("set", 3, 6, 6, [1], "return"),
    ]
    check_sections(dict(work_id="set", sections=sections), route)
    for change in [
        dict(first_visit=1),
        dict(first_visit=3),
        dict(last_visit=7),
        dict(section_id="set-s1"),
        dict(section_id="other-s2"),
        dict(source_bars=[1, 2, 3]),
        dict(label={"es": "Parte"}),
        dict(private_notes="secret"),
    ]:
        invalid = deepcopy(sections)
        invalid[1].update(change)
        with pytest.raises(ValueError, match="section"):
            check_sections(dict(work_id="set", sections=invalid), route)
    with pytest.raises(ValueError, match="Incomplete"):
        check_sections(dict(work_id="set", sections=sections[:-1]), route)


@needs_renderer
def test_one_abc_with_linked_sections_and_a_private_set(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    _, master = setup_master(tmp_path)
    sources, policies = load_master(master)
    row = sources[0].data["works"][0]
    key = row["work_id"]
    row["sections"] = [section(key, 1, 1, 2, [1, 2]), section(key, 2, 3, 3, [1], "return")]
    check_sections(row, row["route"])
    other = deepcopy(sources[0])
    other.data["collections"][0].update(collection_id="hidden")
    other.data["works"][0].update(
        edition_id="hidden",
        work_id="hidden",
        collection_id="hidden",
        sections=[section("hidden", 1, 1, 3, [1, 2])],
    )
    policies["hidden"] = permissions()
    policies[row["edition_id"]] = permissions(metadata="cleared", abc="cleared")
    root = tmp_path / "1.0.0"
    root.mkdir()
    counts = export([*sources, other], policies, root)
    assert counts["private"]["sections"] == 3
    assert counts["public"] == dict(metadata=1, transcriptions=1, sections=2)
    published = pq.read_table(root / "public/data/sections.parquet").to_pylist()
    assert [s["section_id"] for s in published] == [f"{key}-s1", f"{key}-s2"]
    assert all(s["edition_id"] == row["edition_id"] and "abc" not in s for s in published)


def test_license_distinguishes_songbook_release_from_source_collection():
    repo = "https://huggingface.co/datasets/example/tinta-y-aire"
    card = f"---\nlicense_link: {repo}/blob/v2.0.1/LICENSE.md\n---\n"
    terms = (
        "# Tinta y Aire · v2.0.1\n\n## Crédito sugerido · Suggested credit\n\n"
        f"Tinta y Aire. [*Tinta y Aire*, v2.0.1]({repo}/tree/v2.0.1). Source volume v1.1.5."
    )
    _check_license(card, terms, "2.0.1")
    for wrong in (
        terms.replace("# Tinta y Aire", "# Source volume"),
        terms.replace("tree/v2.0.1", "tree/v2.0.0"),
        terms.replace("/tinta-y-aire/", "/source/"),
    ):
        with pytest.raises(ValueError):
            _check_license(card, wrong, "2.0.1")
    with pytest.raises(ValueError):
        _check_license(card.replace("v2.0.1", "v2.0.0"), terms, "2.0.1")


def contributor(key="person"):
    return dict(
        name="Example", person_id=key, role="composer", certainty="as_credited", source="heading"
    )


@pytest.mark.parametrize(
    "updates, expected",
    [
        (dict(abc="cleared", images="cleared"), "private"),
        (dict(metadata="cleared"), "private"),
        (dict(listing="cleared", abc="withheld"), "listed"),
        (dict(listing="cleared", metadata="cleared", abc="cleared"), "playable"),
        (dict(metadata="cleared", abc="cleared", images="withheld"), "playable"),
    ],
)
def test_explicit_permissions(updates, expected):
    assert visibility(permissions(**updates)) == expected
    assert initial({"publication": {"recording": "withheld"}})["audio"] == "withheld"


def test_one_explicit_decision_per_edition(tmp_path):
    path = tmp_path / "permissions.csv"
    record = dict(edition_id="a", collection_id="one", title="A, B")
    rows = {"a": dict(record, publication={}, approved=True)}
    line = {**record, **permissions(), "decision": ""}

    def load(*lines):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(lines)
        return read_permissions(path, rows)

    assert load(line) == {"a": permissions()}
    assert load({**line, **dict.fromkeys(BASIS, "Research only")}) == {"a": permissions()}
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEGACY_COLUMNS)
        writer.writeheader()
        writer.writerow(line)
    assert read_permissions(path, rows, legacy=True) == {"a": permissions()}
    with pytest.raises(ValueError, match="columns"):
        read_permissions(path, rows)
    for changes in (
        dict(collection_id="two"),
        dict(title="C"),
        dict(edition_id="b"),
        dict(listing="yes"),
        dict(abc=""),
        dict(images="cleared", decision=" "),
    ):
        with pytest.raises(ValueError):
            load(dict(line, **changes))
    with pytest.raises(ValueError, match="duplicate"):
        load(line, line)
    with pytest.raises(ValueError, match="Missing"):
        load()
    assert load(dict(line, listing="cleared", decision="catalog permission")) == {
        "a": permissions(listing="cleared")
    }


def test_repeated_local_numbers_and_titles_with_shared_person(tmp_path):
    def make(key):
        data = dict(
            collections=[{"collection_id": key, "title": key}],
            works=[
                dict(
                    id=1,
                    title="Same",
                    edition_id=key,
                    work_id=key,
                    collection_id=key,
                    credits=[contributor()],
                )
            ],
            people=[dict(person_id="person", name="Example", aliases=[])],
        )
        return Collection(tmp_path, "manifest.json", "pin", data, {})

    a, b = make("a"), make("b")
    policies = {"a": permissions(listing="cleared"), "b": permissions()}
    assert len(records([a, b])) == 2
    full = _catalog([a, b], policies, "1", False)
    assert len(full["people"]) == 1 and len(full["compositions"]) == 2
    public = _catalog([a, b], policies, "1", True)
    assert public["collections"] == a.data["collections"]
    assert public["compositions"] == []
    b.data["people"][0]["name"] = "Other"
    with pytest.raises(ValueError, match="Conflicting"):
        _catalog([a, b], policies, "1", False)
    b.data["works"][0]["edition_id"] = "a"
    with pytest.raises(ValueError, match="Duplicate"):
        records([a, b])


def test_printed_identity_and_credit_survive_changes_of_source_release(tmp_path):
    for release in ("private-1-0-0", "2-0-0"):
        row = dict(edition_id=f"example-{release}", work_id="example", composer="First Last")
        study = Collection(tmp_path, "manifest.json", "", {"works": [row]}, {"example": {}})
        apply_printed_credits([study], {"example": dict(text="F. Last", status="present")})
        assert row["edition_id"] == "example-lead"
        assert (row["composer"], row["printed_credit"]) == ("First Last", "F. Last")
        apply_printed_credits([study], {"example": dict(text=None, status="absent")})
        assert row["printed_credit"] is None and row["printed_credit_status"] == "absent"
        apply_printed_credits([study], {"example": dict(text="F. L", status="partial")})
        assert row["printed_credit"] == "F. L" and row["printed_credit_status"] == "partial"
        for bad in (
            {"unknown": dict(text="Somebody", status="present")},
            {"example": dict(text="Anonymous", status="absent")},
            {"example": dict(text=None, status="partial")},
            {"example": dict(text="F. Last", status="present", notes="private")},
        ):
            with pytest.raises(ValueError):
                apply_printed_credits([study], bad)


def test_printed_pair_keeps_return_and_separate_editorial_revision(tmp_path):
    lib = tmp_path / "library"
    lib.mkdir()
    for path in ("source.pdf", "source.musicxml", "library/lead.abc"):
        (tmp_path / path).write_text("Synthetic file")
    score = digest(tmp_path / "source.pdf")
    abc = digest(lib / "lead.abc")
    mapping = dict(
        display_page={"source_sha256": score},
        systems=[dict(page=1, system=i, written=[i, i]) for i in (1, 2)],
        bars=[dict(page=1, system=n, written=n, bar=i) for i, n in enumerate([1, 2, 1], 1)],
    )
    shared = dict(work_id="study", id=1, title="Title", approved=False, revision=3)
    item = dict(
        **shared,
        edition_id="edition",
        collection_id="print",
        edition_revision=3,
        source_kind="printed_piano",
        chord_origin="editorial",
        publication_authorized=False,
        publication={"abc": "pending"},
        written_source_bars=2,
        written=3,
        played=5,
        abc="lead.abc",
        abc_sha256=abc,
        source_sha256=score,
        alignment="map.json",
        tempo={"bpm": 90},
        credits=[contributor()],
    )
    data = dict(
        schema_version="1.1",
        release_version="1",
        visibility="private",
        publication_authorized=False,
        collections=[{"collection_id": "print"}],
        works=[item],
    )
    files = {
        key: dict(path=p, sha256=digest(tmp_path / p))
        for key, p in [
            ("pdf", "source.pdf"),
            ("piano", "source.musicxml"),
            ("lead", "library/lead.abc"),
        ]
    }

    def save():
        write_json(lib / "map.json", mapping)
        item["hashes"] = {"lead.abc": abc, "map.json": digest(lib / "map.json")}
        write_json(lib / "catalog.json", data)
        catalog_sha = digest(lib / "catalog.json")
        write_json(
            tmp_path / "pairs.json",
            dict(
                catalog_sha256=catalog_sha,
                version="1",
                private=True,
                publication_authorized=False,
                works=[dict(**shared, written=2, visits=5, files=files)],
            ),
        )
        pins = {
            p.relative_to(tmp_path).as_posix(): digest(p)
            for p in tmp_path.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        }
        write_json(
            tmp_path / "manifest.json",
            dict(
                sha256=pins,
                visibility="private",
                publication_authorized=False,
                library_sha256=catalog_sha,
                edition="1",
                collection="print",
            ),
        )

    save()
    source = collection(tmp_path)
    row = source.data["works"][0]
    assert (row["edition_revision"], row["revision"], row["approved"]) == (3, None, False)
    assert (row["written"], row["written_source_bars"]) == (3, 2)
    assert source.pairs["study"]["files"]["piano"]["path"] == "source.musicxml"
    (tmp_path / "source.musicxml").write_text("Different")
    with pytest.raises(ValueError, match="Changed portable"):
        collection(tmp_path)
    (tmp_path / "source.musicxml").write_text("Synthetic file")
    mapping["bars"][2]["system"] = 2
    save()
    with pytest.raises(ValueError, match="source system"):
        collection(tmp_path)


def test_songbook_pair_shares_release_edition_and_approval():
    version = "1.1.0"
    header = dict(edition="tinta-y-aire-1.1.0", songbook_version=version, release_version=version)
    row = dict(
        edition_id="score",
        collection_id="paper",
        work_id="work",
        source_release="0.3.0",
        edition_revision=2,
        approved=False,
        revision=None,
    )
    full = dict(header, scope="private_dataset", works=[dict(row, abc_sha256="annotated")])
    web = dict(header, scope="cleared_selection", works=[dict(row, abc_sha256="clean")])
    songbook.check_pair(full, web, version)
    for field in ("release_version", "songbook_version", "edition", "scope"):
        with pytest.raises(ValueError, match="songbook version"):
            songbook.check_pair(full, {**web, field: "stale"}, version)
    for change in (dict(edition_id="new"), dict(approved=True), dict(source_release="0.2.0")):
        with pytest.raises(ValueError, match="Different source"):
            songbook.check_pair(full, dict(web, works=[{**row, **change}]), version)


def test_bilingual_site_credits():
    node = shutil.which("node")
    if not node:
        pytest.skip("Optional Node.js is unavailable")
    subprocess.run(
        [node, "--test", Path(__file__).with_name("site_credits.test.js")], check=True, timeout=20
    )


def test_site_checks_flag_an_incorrect_return_and_missing_collection_terms():
    detail = dict(title="Test", bar=5, written=1, expected=1, actual=2)
    issues = songbook.site_issues(
        dict(missingTerms=["piano"], printed=dict(mismatchedBars=1, barDetails=[detail]))
    )
    assert "piano" in issues[0] and "written bar 1" in issues[1]
    assert songbook.site_issues(dict(printed=dict(mismatchedBars=1)))


def setup_master(tmp_path):
    source, master = tmp_path / "source", tmp_path / "master"
    fixture_release(source)
    path = source / "library/catalog.json"
    data = read_json(path)
    data["collections"][0]["title"] = "Collection"
    data["people"][0].update(name="Example", aliases=[])
    row = data["works"][0]
    row["credits"] = [contributor("one")]
    png = source / "library/source.png"
    Image.new("L", (2, 2)).save(png)
    row["hashes"]["source.png"] = digest(png)
    write_json(path, data)
    final = source / "checks/final.json"
    write_json(final, dict(read_json(final), catalog_sha256=digest(path)))
    repin(source)
    latest = tmp_path / "latest"
    latest.symlink_to(source)
    initialize(master, [latest])
    return source, master


@needs_renderer
def test_resolves_latest_once_and_stops_on_source_drift(tmp_path):
    source, master = setup_master(tmp_path)
    assert read_json(master / "master.json")["sources"][0]["path"] == "../source"
    with pytest.raises(FileExistsError):
        initialize(master, [source])
    with pytest.raises(ValueError, match="outside"):
        initialize(source / "unsafe", [source])
    (source / "release.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        load_master(master)


@needs_renderer
@pytest.mark.parametrize(
    "listing, grants, expected",
    [
        ("pending", {}, "listed"),
        ("pending", {"metadata": "cleared", "abc": "withheld"}, "listed"),
        ("pending", {"abc": "cleared", "images": "cleared"}, "listed"),
        ("withheld", {}, "private"),
        ("cleared", {"abc": "withheld"}, "listed"),
        ("pending", {"metadata": "cleared", "abc": "cleared"}, "playable"),
    ],
)
def test_master_resolves_only_names_by_default(tmp_path, listing, grants, expected):
    _, master = setup_master(tmp_path)
    path = master / "permissions.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        (row,) = csv.DictReader(f)
    row.update(listing=listing, decision="Publisher decision", **grants)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    before = path.read_bytes()
    sources, policies = load_master(master)
    assert visibility(policies["edition-a"]) == expected
    assert songbook.plan(sources, policies)[0][expected] == 1
    assert policies["edition-a"] == permissions(
        listing="cleared" if expected == "listed" else listing, **grants
    )
    assert path.read_bytes() == before

    # A pre-default master must still reproduce its original private inventory.
    spec = master / "master.json"
    write_json(spec, dict(read_json(spec), schema=2))
    assert load_master(master)[1]["edition-a"] == permissions(listing=listing, **grants)


@needs_renderer
def test_abc_with_and_without_scans_and_private_notes(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    source, master = setup_master(tmp_path)
    sources, policies = load_master(master)
    provenance = dict(
        source_repository="Test library",
        source_page=2,
        printed_chords=False,
        printed_credit="F. Last",
        printed_credit_status="present",
    )
    sources[0].data["works"][0].update(provenance)
    private = deepcopy(sources[0])
    private.data["collections"][0].update(collection_id="secret", title="Secret")
    private.data["works"][0].update(
        edition_id="secret", work_id="secret", collection_id="secret", title="Secret title"
    )
    private.data["works"][0]["credits"] = [contributor("secret")]
    private.data["people"][0].update(person_id="secret", name="Secret")
    policies["secret"] = permissions(listing="withheld")
    text, scans = tmp_path / "0.1.0", tmp_path / "0.1.1"
    for stage in (text, scans):
        stage.mkdir()
        policies["edition-a"] = permissions(
            metadata="cleared",
            abc="cleared",
            images="cleared" if stage == scans else "withheld",
        )
        tables = export([*sources, private], policies, stage)
        assert tables["private"]["metadata"] == 2
        public = stage / "public"
        (row,) = read_json(public / "catalog.json")["works"]
        assert "alignment" not in row and not (public / "Alignments").exists()
        assert ("images" in row) == (stage == scans)
        assert (public / "Images").exists() == (stage == scans)
        assert "Secret" not in (public / "catalog.json").read_text()
        assert (public / row["abc"]).read_bytes() == (source / "library/work.download").read_bytes()
        assert "private" not in (public / row["abc"]).read_text()
        assert "private" in (stage / "private" / row["abc"]).read_text()
        assert not (public / "Events").exists()
        for table in [public / "metadata.parquet", *(public / "data").glob("*.parquet")]:
            assert pq.read_table(table, columns=list(provenance)).to_pylist() == [provenance]
        assert ("paired" in tables["public"]) == (stage == scans)
        assert ("config_name: images" in (public / "README.md").read_text()) == (stage == scans)
    change = compare_public(scans / "public", text / "public", policies)
    assert change["same"] == {"abc": 1}
    assert change["added"] == [("edition-a", "images", 1)]
    with pytest.raises(ValueError, match="permissions"):
        compare_public(text / "public", None, policies)


@needs_renderer
def test_local_approval_binds_policy_and_exact_inventory(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    _, master = setup_master(tmp_path)
    output = tmp_path / "0.1.0"
    monkeypatch.setattr(
        songbook, "audit", lambda *args: ({"results": [{"edition_id": "edition-a"}]}, {})
    )
    monkeypatch.setattr(songbook, "check_site", lambda *args, **kwargs: {})
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "README.md").write_text("A listing-only release v0.1.0")
    (docs / "LICENSE.md").write_text("Example terms")
    result = songbook.build(master, output, tmp_path / "website", None, docs)
    assert not result["approved"]
    public = read_json(output / "public/catalog.json")
    assert public["works"] == []
    (listing,) = public["pending_works"]
    assert listing["edition_id"] == "edition-a"
    assert set(listing) == {
        "id",
        "edition_id",
        "work_id",
        "collection_id",
        "title",
        "alternative_titles",
        "genre",
        "composer",
        "composer_certainty",
        "credits",
    }
    assert not public["compositions"]
    folder = output / "public"
    assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == {
        "LICENSE.md",
        "README.md",
        "SHA256SUMS",
        "catalog.json",
    }
    assert not (output / "public/metadata.parquet").exists()
    with pytest.raises(ValueError, match="Awaiting"):
        songbook.verify(master, output, require_approval=True)
    with pytest.raises(ValueError, match="Incorrect"):
        songbook.approve(master, output, "wrong")
    gate = output / "build.json"
    original = gate.read_bytes()
    write_json(gate, dict(read_json(gate), blockers=["check"]))
    with pytest.raises(ValueError, match="unresolved"):
        songbook.approve(master, output, digest(gate))
    gate.write_bytes(original)
    songbook.approve(master, output, result["digest"])
    assert songbook.verify(master, output, require_approval=True)["approved"]
    ledger = master / "permissions.csv"
    original = ledger.read_bytes()
    ledger.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="changed master"):
        songbook.verify(master, output)
    ledger.write_bytes(original)
    extra = output / "public/secret"
    extra.symlink_to(ledger)
    with pytest.raises(ValueError, match="Unsafe"):
        songbook.verify(master, output)
    extra.unlink()
    extra.write_text("private")
    with pytest.raises(ValueError, match="inventory"):
        songbook.verify(master, output)
    extra.unlink()
    (output / "public/catalog.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        songbook.verify(master, output)


@needs_renderer
def test_reconcile_export_with_master_even_if_hashes_were_rewritten(tmp_path):
    pytest.importorskip("pyarrow")
    _, master = setup_master(tmp_path)
    sources, policies = load_master(master)
    key = "edition-a"
    policies[key] = permissions(metadata="cleared", abc="cleared")
    root = tmp_path / "2.1.0"
    root.mkdir()
    export(sources, policies, root)
    private = read_json(root / "private/catalog.json")
    index = root / "public/catalog.json"
    public = read_json(index)

    def verify(selected):
        write_json(index, selected)
        songbook.check_projection(root, sources, policies, private, selected)

    verify(public)
    for change in (
        dict(title="unreviewed"),
        dict(notes="leak"),
        dict(route=[8]),
        dict(publication=dict(metadata="cleared", abc="cleared", images="cleared")),
    ):
        edited = deepcopy(public)
        edited["works"][0].update(change)
        with pytest.raises(ValueError, match="metadata"):
            verify(edited)
    with pytest.raises(ValueError, match="permissions"):
        verify(dict(public, works=[]))
    with pytest.raises(ValueError, match="listing"):
        verify(dict(public, pending_works=[{"edition_id": "hidden", "notes": "leak"}]))
    row = public["works"][0]
    abc = root / "public" / row["abc"]
    abc.write_bytes(abc.read_bytes() + b"% private note\n")
    row["abc_sha256"] = row["hashes"][row["abc"]] = digest(abc)
    with pytest.raises(ValueError, match="cleaned private"):
        verify(public)
    private["works"][0]["publication"]["images"] = "cleared"
    with pytest.raises(ValueError, match="private source"):
        verify(public)
