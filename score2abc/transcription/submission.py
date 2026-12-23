"""Freeze both stages of a planned comparison before reference scoring."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("initial", "reviewed")
SEAL_KIND = "astra_assisted_workflow_submission_seal"
SEAL_STATUS = "both_stages_frozen_before_reference_scoring"
TRANSPORT_PLAN_KIND = "single_target_assisted_api_transport_plan"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha(path)}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def seal_subscription_pair(plan_path: Path, case_root: Path) -> Path:
    """Bind both saved subscription stages before any numerical reference scoring."""
    return _seal_pair(plan_path, case_root, auth_mode="chatgpt_subscription")


def seal_api_pair(plan_path: Path, case_root: Path) -> Path:
    """Bind both API stages under the explicit single-target transport contract."""
    if read_json(plan_path).get("kind") != TRANSPORT_PLAN_KIND:
        raise ValueError("API pair requires a single-target transport plan")
    return _seal_pair(plan_path, case_root, auth_mode="openai_api")


def _seal_pair(plan_path: Path, case_root: Path, *, auth_mode: str) -> Path:
    from score2abc.transcription import runtime as runner

    plan_path, case_root = Path(plan_path).resolve(), Path(case_root).resolve()
    plan = read_json(plan_path)
    case = case_root.name
    if case not in plan["targets"]:
        raise ValueError("Expected a preregistered case directory")
    destination = case_root / "submission_seal.json"
    if destination.exists():
        raise FileExistsError("Submission seal is create-once")
    stages, artifacts = {}, []
    for stage in STAGES:
        packet, audit, result = (
            case_root / f"{stage}_packet",
            case_root / f"{stage}_audit",
            case_root / stage,
        )
        for directory, kind in (
            (packet, "astra_reproduction_input"),
            (audit, "astra_reproduction_audit"),
            (result, "astra_reproduction_stage"),
        ):
            runner.verify_seal(directory, kind)
            artifacts.extend(pin(path) for path in sorted(directory.rglob("*")) if path.is_file())
        provenance, audit_record = read_json(result / "stage_provenance.json"), read_json(
            audit / "audit.json"
        )
        if (
            provenance.get("auth_mode") != auth_mode
            or provenance.get("input_seal_sha256") != sha(packet / "seal.json")
            or (
                auth_mode == "chatgpt_subscription"
                and provenance.get("audit_sha256") != sha(audit / "seal.json")
            )
            or (auth_mode == "openai_api" and audit_record.get("backend") != "api")
            or audit_record.get("status") != "passed"
            or audit_record.get("input_seal_sha256") != sha(packet / "seal.json")
        ):
            label = "Subscription" if auth_mode == "chatgpt_subscription" else "API"
            raise ValueError(f"{label} input, audit and execution linkage differs")
        stages[stage] = {
            key: pin(result / filename)
            for key, filename in (
                ("abc", "score.abc"),
                ("decisions", "decisions.json"),
                ("provenance", "stage_provenance.json"),
            )
        }
    seal = {
        "schema_version": 1,
        "kind": SEAL_KIND,
        "status": SEAL_STATUS,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": sha(plan_path),
        "target_id": case,
        "source_pdf_sha256": plan["targets"][case]["source_pdf"]["sha256"],
        "reference_feedback_given": False,
        "evidence_kind": plan["evidence_kind"],
        "execution_contract": pin(plan_path.parent / "execution_contract.json"),
        "stages": stages,
        "artifacts": artifacts,
    }
    with destination.open("x") as handle:
        json.dump(seal, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination
