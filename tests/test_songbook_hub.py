"""Exercise the paired release boundary without a Hub account or network."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from score2abc.edition import digest, read_json, write_json
from scripts import songbook_hub as hub


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    config = tmp_path / "hub.json"
    monkeypatch.setattr(hub, "HUB_CONFIG", config)
    write_json(config, {"private": "juancopi81/synthetic-private"})
    hub.repositories.cache_clear()
    yield config
    hub.repositories.cache_clear()


def test_destination_required_and_separate(isolated_config):
    for invalid in (None, "another/collection", hub.PUBLIC_REPO, "juancopi81/../other"):
        write_json(isolated_config, {"private": invalid})
        with pytest.raises(ValueError, match="Invalid private repository"):
            hub.repositories()
    isolated_config.unlink()
    with pytest.raises(ValueError, match="Missing or unsafe"):
        hub.repositories()


class Denied(Exception):
    response = Obj(status_code=401)


class Hub:
    def __init__(self):
        self.refs = {
            repo: {"main": "a" * 40, "v1.2.0": "a" * 40} for repo in hub.repositories().values()
        }
        self.writes = []
        self.blobs = {}
        self.exposed = False

    def dataset_info(self, repo, *, revision, token, files_metadata=False):
        private = repo.endswith("-private")
        if private and not token and not self.exposed:
            raise Denied
        return Obj(
            id=repo,
            sha=self.refs[repo][revision],
            private=private,
            gated=False,
            siblings=[
                Obj(rfilename=f, lfs=None, blob_id=self.blobs.get(repo))
                for f in (".gitattributes", "catalog.json")
            ],
        )

    def list_repo_refs(self, repo, **kwargs):
        return Obj(
            tags=[Obj(name=k, target_commit=v) for k, v in self.refs[repo].items() if k != "main"]
        )

    def create_commit(self, repo_id, *, operations, parent_commit, **kwargs):
        assert parent_commit == self.refs[repo_id]["main"]
        assert len(operations) == 1 and operations[0].path_in_repo == "catalog.json"
        self.writes.append(repo_id)
        payload = operations[0].path_or_fileobj
        self.blobs[repo_id] = hashlib.sha1(
            b"blob " + str(len(payload)).encode() + b"\0" + payload, usedforsecurity=False
        ).hexdigest()
        self.refs[repo_id]["main"] = "b" * 40
        return Obj(oid="b" * 40)

    def create_tag(self, repo_id, tag, revision, **kwargs):
        assert tag not in self.refs[repo_id]
        self.refs[repo_id][tag] = revision


def release(root):
    root.mkdir()
    files = {}
    for side in hub.repositories():
        name = f"{side}/catalog.json"
        write_json(root / name, dict(side=side, version=root.name))
        files[name] = digest(root / name)
    gate = root / "build.json"
    write_json(gate, dict(files=files, inputs={}, warnings=[], blockers=[], changes={}))
    sha = digest(gate)
    write_json(root / "approval.json", dict(reviewed=sha))
    return dict(
        build=sha,
        tag="v" + root.name,
        **{
            side: dict(
                repo=repo,
                private=side == "private",
                tag="v" + root.name,
                verified=1,
                sha="a" * 40,
                catalog=files[f"{side}/catalog.json"],
            )
            for side, repo in hub.repositories().items()
        },
    )


def test_drift_exposure_and_wrong_destination(tmp_path):
    root = tmp_path / "1.2.0"
    pair = release(root)
    api = Hub()
    build = hub.validate_receipt(pair, root)
    hub.check_live(api, pair, build)
    with pytest.raises(ValueError, match="Git blob"):
        hub.check_live(api, pair, build, root)
    for repo in hub.repositories().values():
        for ref in ("main", pair["tag"]):
            api.refs[repo][ref] = "d" * 40
            with pytest.raises(ValueError, match="revision"):
                hub.check_live(api, pair, build)
            api.refs[repo][ref] = "a" * 40
    api.exposed = True
    with pytest.raises(ValueError, match="readable"):
        hub.check_live(api, pair, build)
    pair["public"]["repo"] = hub.repositories()["private"]
    with pytest.raises(ValueError, match="receipt"):
        hub.validate_receipt(pair, root)
    assert api.writes == []


@pytest.mark.parametrize("side, allow_link", [("private", True), ("public", False)])
def test_restore_keeps_verified_blobs_after_cache_closes(tmp_path, monkeypatch, side, allow_link):
    content = b"synthetic dataset"
    pins = {"a/file": hashlib.sha256(content).hexdigest()}
    seen = []

    def download(*, cache_dir, token, **kwargs):
        assert token is (side == "private")
        root = Path(cache_dir)
        assert not list(root.iterdir())
        blob = root / "blob"
        blob.write_bytes(content)
        seen.append((root, blob.stat().st_ino))
        snapshot = root / "snapshot"
        (snapshot / "a").mkdir(parents=True)
        (snapshot / "a/file").symlink_to(blob)
        return snapshot

    def unavailable(*args):
        raise OSError("No hard links")

    monkeypatch.setitem(sys.modules, "huggingface_hub", Obj(snapshot_download=download))
    if not allow_link:
        monkeypatch.setattr(Path, "hardlink_to", unavailable)
    dest = tmp_path / side
    hub.restore(side, "v1.3.0", pins, dest)
    file = dest / "a/file"
    assert not seen[0][0].exists() and not file.is_symlink()
    assert file.read_bytes() == content
    if allow_link:
        assert file.stat().st_ino == seen[0][1]
    with pytest.raises(FileExistsError):
        hub.restore(side, "v1.3.0", pins, dest)
    with pytest.raises(ValueError, match="Unverified restored"):
        hub.restore(side, "v1.3.0", {"a/file": "bad"}, tmp_path / "bad")


def test_restore_rejects_reused_local_files(tmp_path, monkeypatch):
    existing = tmp_path / "local"
    existing.write_bytes(b"already here")

    def download(*, cache_dir, **kwargs):
        snapshot = Path(cache_dir)
        (snapshot / "file").symlink_to(existing)
        return snapshot

    monkeypatch.setitem(sys.modules, "huggingface_hub", Obj(snapshot_download=download))
    with pytest.raises(ValueError, match="outside fresh cache"):
        hub.restore("public", "v1.3.0", {"file": digest(existing)}, tmp_path / "restored")


def test_read_only_then_resume_only_after_private_restore(tmp_path, monkeypatch):
    import score2abc.songbook as source
    from scripts import songbook

    monkeypatch.setitem(sys.modules, "huggingface_hub", Obj(CommitOperationAdd=Obj))
    api = Hub()
    pair = release(tmp_path / "1.2.0")
    receipt = tmp_path / "verified.json"
    write_json(receipt, pair)
    root = tmp_path / "1.3.0"
    release(root)
    gate = root / "build.json"
    delta = dict(catalog_sha256=pair["public"]["catalog"])
    write_json(gate, dict(read_json(gate), changes=delta))
    fingerprint = digest(gate)
    monkeypatch.setattr(source, "load_master", lambda m: ([], {}))
    monkeypatch.setattr(songbook, "verify", lambda *a, **kw: dict(digest=fingerprint))
    monkeypatch.setattr(hub, "client", lambda: api)
    monkeypatch.setattr(hub, "compare_public", lambda *a: delta)
    monkeypatch.setattr(hub, "_check_site", lambda *a: {})

    def broken(*args):
        raise ValueError("Restored file differs")

    monkeypatch.setattr(hub, "restore", broken)
    args = (tmp_path, root, receipt, fingerprint, tmp_path)
    assert hub.publish(*args)["uploaded"] is False
    assert api.writes == []
    api.refs[hub.repositories()["public"]]["v1.3.0"] = "c" * 40
    with pytest.raises(ValueError, match="existing public tag"):
        hub.publish(*args, execute=True)
    del api.refs[hub.repositories()["public"]]["v1.3.0"]
    assert api.writes == []
    with pytest.raises(ValueError, match="Restored"):
        hub.publish(*args, execute=True)
    assert api.writes == [hub.repositories()["private"]]
    assert not (tmp_path / "release-v1.3.0/verified.json").exists()
    monkeypatch.setattr(hub, "restore", lambda *args: None)
    result = hub.publish(*args, execute=True)
    assert api.writes == list(hub.repositories().values())
    assert read_json(tmp_path / "release-v1.3.0/verified.json") == result
