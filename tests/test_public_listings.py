"""Synthetic publication boundaries for the names-only catalog."""

import json

import pytest

from scripts.export_public_dataset import include_listings


def catalogs():
    credit = dict(
        role="composer", name="Example", person_id="one", certainty="attributed", source="index"
    )
    waiting = dict(
        id=2,
        edition_id="edition-b",
        work_id="work-b",
        collection_id="collection",
        title="Example title",
        alternative_titles=["Example alias"],
        genre="Dance",
        composer="Example",
        composer_certainty="attributed",
        credits=[credit, dict(credit, role="alternative_attribution", person_id="two", name="B")],
        publication={"listing": "cleared", "metadata": "pending", "abc": "pending"},
        abc="secret",
        images=["secret"],
        hashes={"private": "secret"},
        notes="secret",
        links=["secret"],
    )
    people = [
        dict(person_id=key, name=name, aliases=[name + " alias"], private="secret")
        for key, name in [("one", "Example"), ("two", "Contributor"), ("unused", "secret")]
    ]
    hidden = dict(waiting, edition_id="private", title="secret", publication={"abc": "pending"})
    available = dict(edition_id="edition-a", credits=[credit])
    public = dict(works=[available], collections=[{"collection_id": "collection"}])
    private = dict(works=[dict(waiting, **available), waiting, hidden], people=people)
    return public, private


def test_only_explicit_listings_and_referenced_people_are_exported():
    public, private = catalogs()
    before = json.dumps(private)
    include_listings(public, private)
    assert json.dumps(private) == before
    assert "secret" not in json.dumps(public)
    assert [r["edition_id"] for r in public["works"]] == ["edition-a"]
    (listing,) = public["pending_works"]
    assert listing["edition_id"] == "edition-b"
    assert set(listing) == set(
        "id edition_id work_id collection_id title alternative_titles genre "
        "composer composer_certainty credits".split()
    )
    assert [p["person_id"] for p in public["people"]] == ["one", "two"]
    assert all(set(p) == {"person_id", "name", "aliases"} for p in public["people"])
    # A newly published work disappears from the waiting list even if listing is still allowed.
    public["works"].append(dict(edition_id="edition-b", credits=listing["credits"]))
    include_listings(public, private)
    assert public["pending_works"] == []


@pytest.mark.parametrize(
    "problem", ["credit", "url", "missing", "duplicate", "alias", "nested", "collection"]
)
def test_malformed_listing_fails_closed(problem):
    public, private = catalogs()
    row = private["works"][1]
    if problem == "credit":
        row["credits"][1]["notes"] = "secret"
    if problem == "url":
        row["credits"][1]["source"] = "https://example.org"
    if problem == "missing":
        private["people"].pop(1)
    if problem == "duplicate":
        private["works"].append(row)
    if problem == "alias":
        private["people"][1]["aliases"] = [{"abc": "secret"}]
    if problem == "nested":
        row["title"] = {"notes": "secret"}
    if problem == "collection":
        row["collection_id"] = "hidden"
    with pytest.raises(ValueError):
        include_listings(public, private)
    assert "pending_works" not in public
