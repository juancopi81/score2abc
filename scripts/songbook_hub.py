"""Guard the two existing Hub datasets. The Hub client is an optional release tool."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from functools import cache
from pathlib import Path

from score2abc.edition import asset, digest, read_json
from scripts.check_edition_site import audit, check_site
from scripts.songbook_review import compare_public

ENDPOINT = "https://huggingface.co"
PUBLIC_REPO = "juancopi81/tinta-y-aire"
HUB_CONFIG = Path(__file__).resolve().parents[1] / "out/songbook/hub.json"


@cache
def repositories():
    """Pin the private destination independently of the release receipt for this process."""
    return repository_names(read_json(asset(HUB_CONFIG.parent, HUB_CONFIG.name)))


def repository_names(config):
    private = config.get("private") if isinstance(config, dict) else None
    if (
        not isinstance(private, str)
        or not re.fullmatch(r"juancopi81/[A-Za-z0-9][A-Za-z0-9._-]*", private)
        or private.casefold() == PUBLIC_REPO.casefold()
    ):
        raise ValueError("Invalid private repository in out/songbook/hub.json")
    return {"private": private, "public": PUBLIC_REPO}


def pins(build, side):
    prefix = side + "/"
    return {k[len(prefix) :]: h for k, h in build["files"].items() if k.startswith(prefix)}


def version(tag):
    if not re.fullmatch(r"v(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", tag):
        raise ValueError("Expected a release tag vMAJOR.MINOR.PATCH")
    return tuple(map(int, tag[1:].split(".")))


def validate_receipt(receipt, root, *, restored_config=None):
    """Bind the last operator-selected receipt to its local approved inventory."""
    tag = receipt["tag"]
    version(tag)
    if root.name != tag[1:] or receipt["build"] != digest(asset(root, "build.json")):
        raise ValueError("Wrong prior release or build digest")
    if read_json(asset(root, "approval.json")) != {"reviewed": receipt["build"]}:
        raise ValueError("Prior release lacks approval")
    build = read_json(root / "build.json")
    repos = repositories() if restored_config is None else repository_names(restored_config)
    for side, repo in repos.items():
        info = receipt[side]
        files = pins(build, side)
        if (
            info["repo"] != repo
            or info["private"] is not (side == "private")
            or info["tag"] != tag
            or not re.fullmatch("[0-9a-f]{40}", info["sha"])
            or info["verified"] != len(files)
            or info["catalog"] != files["catalog.json"]
        ):
            raise ValueError(f"Invalid {side} release receipt")
    return build


def inspect_ref(api, side, revision, sha, files, folder=None):
    """Validate the public view anonymously. Also probe private access signed out."""
    private = side == "private"
    repo = repositories()[side]
    info = api.dataset_info(repo, revision=revision, files_metadata=True, token=private)
    if info.id != repo or info.private is not private or info.sha != sha or info.gated:
        raise ValueError(f"Unexpected repository, access or revision for {side} {revision}")
    if private:
        try:
            api.dataset_info(repo, revision=revision, token=False)
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) not in (401, 403, 404):
                raise
        else:
            raise ValueError("Private dataset is readable anonymously")
    if {s.rfilename for s in info.siblings} != set(files) | {".gitattributes"}:
        raise ValueError(f"Unexpected remote inventory on {side}")
    for entry in info.siblings:
        if entry.lfs and files.get(entry.rfilename) != entry.lfs.sha256:
            raise ValueError(f"Remote LFS digest differs for {entry.rfilename}")
        if folder and not entry.lfs and entry.rfilename != ".gitattributes":
            data = asset(folder, entry.rfilename).read_bytes()
            blob = b"blob " + str(len(data)).encode() + b"\0" + data
            if (
                hashlib.sha256(data).hexdigest() != files[entry.rfilename]
                or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != entry.blob_id
            ):
                raise ValueError(f"Remote Git blob differs for {entry.rfilename}")


def check_live(api, receipt, build, root=None):
    for side in repositories():
        for ref in (receipt["tag"], "main"):
            inspect_ref(
                api,
                side,
                ref,
                receipt[side]["sha"],
                pins(build, side),
                root / side if root else None,
            )


def client():
    from huggingface_hub import HfApi

    api = HfApi(endpoint=ENDPOINT, token=True)
    if api.endpoint != ENDPOINT or api.whoami()["name"] != "juancopi81":
        raise ValueError("Unexpected Hub account or endpoint")
    return api


def _record(path, data):
    if path.exists():
        if path.is_symlink() or read_json(path) != data:
            raise ValueError(f"Conflicting release receipt {path.name}")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def _tags(api, side):
    refs = api.list_repo_refs(repositories()[side], repo_type="dataset", token=side == "private")
    return {t.name: t.target_commit for t in refs.tags}


def _state(api, side, prior, old, build, folder, tag, fingerprint):
    # A partial release may resume only from this build's own saved commit.
    info = prior[side]
    before, after = pins(old, side), pins(build, side)
    if before.keys() - after.keys():
        raise ValueError(f"Automatic release cannot delete {side} files")
    inspect_ref(api, side, prior["tag"], info["sha"], before)
    log = folder / f"{side}-commit.json"
    saved = read_json(asset(folder, log.name)) if log.exists() else None
    base = dict(repo=repositories()[side], parent=info["sha"], tag=tag, build=fingerprint)
    if saved and saved != dict(base, sha=saved["sha"]):
        raise ValueError("Unrelated partial release")
    sha = saved["sha"] if saved else info["sha"]
    inspect_ref(api, side, "main", sha, after if saved else before)
    target = _tags(api, side).get(tag)
    if target and (not saved or target != sha):
        raise ValueError(f"Refusing to move existing {side} tag")
    return log, base, saved, target


def _commit(api, root, side, build, old, state):
    from huggingface_hub import CommitOperationAdd

    log, base, saved, target = state
    if not saved:
        before = pins(old, side)
        ops = []
        for name, sha in pins(build, side).items():
            if before.get(name) == sha:
                continue
            content = asset(root / side, name).read_bytes()
            if hashlib.sha256(content).hexdigest() != sha:
                raise ValueError(f"File changed before upload {name}")
            ops.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))
        result = api.create_commit(
            repo_id=base["repo"],
            repo_type="dataset",
            revision="main",
            parent_commit=base["parent"],
            operations=ops,
            commit_message=f"Tinta y Aire {base['tag']} · {side} dataset",
        )
        saved = dict(base, sha=result.oid)
        _record(log, saved)
    sha = saved["sha"]
    inspect_ref(api, side, "main", sha, pins(build, side), root / side)
    if not target:
        api.create_tag(repo_id=base["repo"], repo_type="dataset", tag=base["tag"], revision=sha)
    inspect_ref(api, side, base["tag"], sha, pins(build, side))
    return sha


def restore(side, tag, files, destination):
    from huggingface_hub import snapshot_download

    # Use an empty cache so a previous signed-in download cannot satisfy the public check.
    with tempfile.TemporaryDirectory(dir=destination.parent) as cache:
        snapshot = Path(
            snapshot_download(
                repo_id=repositories()[side],
                repo_type="dataset",
                revision=tag,
                endpoint=ENDPOINT,
                token=side == "private",
                cache_dir=cache,
                allow_patterns=list(files),
                max_workers=4,
            )
        )
        cache_root = Path(cache).resolve()
        for name, sha in files.items():
            source = (snapshot / name).resolve(strict=True)
            if not source.is_relative_to(cache_root) or not source.is_file():
                raise ValueError(f"Restored {side} file outside fresh cache: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            # Hub snapshots link to blobs. Keep the freshly downloaded bytes after
            # the cache closes without needing room for a second full dataset.
            try:
                target.hardlink_to(source)
            except OSError:
                with target.open("xb") as dst, source.open("rb") as src:
                    shutil.copyfileobj(src, dst)
            if digest(target) != sha:
                raise ValueError(f"Unverified restored {side} file {name}")


def _check_site(side, restored, website, root):
    if side == "private":
        playback, report = audit(restored / side, website)
        if playback != read_json(root / "checks/playback.json"):
            raise ValueError("Playback differs after restore")
    else:
        report = check_site(restored / side, website, reference=restored / "private")
    if report != read_json(root / "checks" / f"{side}.json"):
        raise ValueError(f"Restored {side} site differs from the approved build")
    return {"pages": report["pages"], "matched_downloads": report["matched_downloads"]}


def publish(master, root, previous, fingerprint, website, *, execute=False):
    from score2abc.songbook import load_master
    from scripts.songbook import verify

    prior = read_json(previous)
    tag = "v" + root.name
    if version(tag) <= version(prior["tag"]):
        raise ValueError("Expected a newer songbook version")
    previous_root = root.parent / prior["tag"][1:]
    old = validate_receipt(prior, previous_root)
    result = verify(master, root, require_approval=True, rebuild=True)
    build = read_json(root / "build.json")
    if (
        result["digest"] != fingerprint
        or digest(root / "build.json") != fingerprint
        or build["warnings"]
        or build["blockers"]
    ):
        raise ValueError("Expected the exact reviewed digest with clean checks")
    _, policies = load_master(master)
    delta = compare_public(root / "public", previous_root / "public", policies)
    if (
        delta["catalog_sha256"] != prior["public"]["catalog"]
        or json.loads(json.dumps(delta)) != build["changes"]
    ):
        raise ValueError("Build must compare against the previous public release")
    folder = root.parent / f"release-{tag}"
    if folder.is_symlink():
        raise ValueError("Unsafe receipt folder")
    api = client()
    for side in repositories():
        _state(api, side, prior, old, build, folder, tag, fingerprint)
    if not execute:
        return dict(tag=tag, build=fingerprint, uploaded=False)
    folder.mkdir(exist_ok=True, mode=0o700)
    receipt = dict(tag=tag, build=fingerprint, inputs=build["inputs"])
    with tempfile.TemporaryDirectory() as tmp:
        for side in repositories():
            if verify(master, root, require_approval=True)["digest"] != fingerprint:
                raise ValueError("Approval changed during publication")
            if side == "public":
                for ref in (tag, "main"):
                    inspect_ref(
                        api, "private", ref, receipt["private"]["sha"], pins(build, "private")
                    )
            state = _state(api, side, prior, old, build, folder, tag, fingerprint)
            sha = _commit(api, root, side, build, old, state)
            files = pins(build, side)
            restore(side, tag, files, Path(tmp) / side)
            site = _check_site(side, Path(tmp), website, root)
            receipt[side] = dict(
                repo=repositories()[side],
                sha=sha,
                private=side == "private",
                tag=tag,
                verified=len(files),
                catalog=files["catalog.json"],
                site=site,
            )
    check_live(api, receipt, build, root)
    for side in repositories():
        inspect_ref(api, side, prior["tag"], prior[side]["sha"], pins(old, side))
    _record(folder / "verified.json", receipt)
    return receipt
