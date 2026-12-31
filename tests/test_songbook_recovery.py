"""Offline restore checks with an earlier release's synthetic source."""

import os
import shutil
from pathlib import Path

import pytest

from score2abc.edition import digest, read_json, write_json
from scripts import songbook_hub as hub
from scripts import songbook_recovery as recovery


@pytest.fixture
def tree(tmp_path, monkeypatch):
    out = tmp_path / "out"
    book = out / "songbook"
    edition = book / "2.0.0"
    release = book / "release-v2.0.0"
    active = release / "sources/active"
    source = book / "release-v1.0.0/source"
    config = {"private": "juancopi81/synthetic-private"}
    write_json(book / "hub.json", config)
    monkeypatch.setattr(hub, "repositories", lambda: pytest.fail("used live configuration"))
    write_json(source / "notes.json", {"value": 1})
    write_json(source / "manifest.json", {"sha256": {"notes.json": digest(source / "notes.json")}})
    pin = {
        "path": os.path.relpath(source, active),
        "manifest": "manifest.json",
        "sha256": digest(source / "manifest.json"),
    }
    write_json(active / "master.json", {"sources": [pin]})
    (active / "permissions.csv").write_text("edition_id,listing\n")
    (book / "master").symlink_to(active.relative_to(book))
    inputs = {name: digest(active / name) for name in ("master.json", "permissions.csv")}
    files = {}
    receipt = {"tag": "v2.0.0", "inputs": inputs}
    for side, repo in hub.repository_names(config).items():
        catalog = f"{side}/catalog.json"
        write_json(edition / catalog, {"works": []})
        files[catalog] = digest(edition / catalog)
        receipt[side] = {
            "repo": repo,
            "private": side == "private",
            "tag": receipt["tag"],
            "sha": "a" * 40,
            "verified": 1,
            "catalog": files[catalog],
            "site": side,
        }
    write_json(edition / "build.json", {"inputs": inputs, "files": files})
    fingerprint = digest(edition / "build.json")
    write_json(edition / "approval.json", {"reviewed": fingerprint})
    write_json(release / "verified.json", {**receipt, "build": fingerprint})

    def verified(master, root, *, require_approval):
        assert require_approval and master.is_relative_to(root.parent)
        return {"digest": digest(root / "build.json")}

    monkeypatch.setattr(recovery, "verify", verified)
    return out


def test_portable_selection_and_both_site_checks(tree, tmp_path, monkeypatch):
    (tree / "unrelated").write_text("not a release file")
    plan_dir = tmp_path / "plan"
    recovery.save_plan(tree, "v2.0.0", plan_dir)
    with pytest.raises(FileExistsError):
        recovery.save_plan(tree, "v2.0.0", plan_dir)
    restored = tmp_path / "restored"
    names = (plan_dir / "files.raw").read_bytes().split(b"\0")
    assert names[-1] == b"" and b"unrelated" not in names
    for item in names[:-1]:
        relative = Path(os.fsdecode(item))
        path = restored / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / relative, path, follow_symlinks=False)
    tree.rename(tmp_path / "offline")
    plan = read_json(plan_dir / "inventory.json")
    assert (restored / "songbook/master").is_symlink()
    assert "songbook/release-v1.0.0/source/notes.json" in plan["files"]
    monkeypatch.setattr(recovery, "_check_site", lambda side, *args: side)
    result = recovery.check_restore(restored, plan, tmp_path)
    assert result == {"private": "private", "public": "public"}
    (restored / "songbook/master/permissions.csv").write_text("drift")
    with pytest.raises(ValueError, match="Changed pinned file"):
        recovery.check_restore(restored, plan, tmp_path)


def test_absolute_link_to_the_live_master_is_unsafe(tree):
    link = tree / "songbook/master"
    active = link.resolve()
    link.unlink()
    link.symlink_to(active)
    with pytest.raises(ValueError, match="relative"):
        recovery.inventory(tree, "v2.0.0")


def test_source_cannot_be_satisfied_by_an_external_symlink(tree, tmp_path):
    source = tree / "songbook/release-v1.0.0/source"
    source.rename(tmp_path / "external")
    source.symlink_to(tmp_path / "external")
    with pytest.raises(ValueError, match="inside"):
        recovery.inventory(tree, "v2.0.0")


def test_missing_receipt_blocks_planning(tree, tmp_path):
    (tree / "songbook/release-v2.0.0/verified.json").unlink()
    with pytest.raises(ValueError, match="verified.json"):
        recovery.save_plan(tree, "v2.0.0", tmp_path / "unused")
    assert not (tmp_path / "unused").exists()


def test_restore_checks_both_receipts_against_the_copied_configuration(tree, monkeypatch):
    receipt = tree / "songbook/release-v2.0.0/verified.json"
    plan = recovery.inventory(tree, "v2.0.0")
    monkeypatch.setattr(recovery, "_check_site", lambda *args: "private")
    with pytest.raises(ValueError, match="website differs"):
        recovery.check_restore(tree, plan, tree.parent)
    data = read_json(receipt)
    data["public"]["private"] = True
    write_json(receipt, data)
    with pytest.raises(ValueError, match="Invalid public"):
        recovery.inventory(tree, "v2.0.0")


def test_unsafe_plan_destination_and_extra_config_fields(tree, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        recovery.save_plan(tree, "v2.0.0", tree / "songbook/master/plan")
    write_json(tree / "songbook/hub.json", {"private": "juancopi81/synthetic", "extra": 1})
    with pytest.raises(ValueError, match="only a private repository"):
        recovery.save_plan(tree, "v2.0.0", tmp_path / "plan")
