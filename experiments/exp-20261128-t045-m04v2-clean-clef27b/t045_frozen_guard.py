"""Programmatic SHA-256 guards & zero-T_gate-leakage checks for T-045 (`M04-v2.3 Clean` on local `Cloudflare/clef` 27B).

Strictly enforces S1.5 approved_design_spec.md (`4556d4b0...`) §1–§5:
- Zero mutation of all upstream frozen T-035 / T-036 / T-037 / T-043 assets.
- Zero mutation of archived `project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md` and T-045 `approved_design_spec.md`.
- Strictly pins local judge slug to `cloudflare-clef-27b` (`model_family == "clef"`), `M_max = 3`,
  `nll_quantization_floor = 0.0` (continuous BF16 logit calibration; zero commercial API spend `$0.00`).
- Programmatic 0% slot AND task/trial overlap verification between `T_dev 90` and `T_gate 868`.
"""

from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T037_DIR = WORKTREE_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
M05_STAGE0_DIR = WORKTREE_ROOT / "experiments" / "exp-20261122-m05-stage0"

SSD_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data"))
T035_ARENA_DATASET_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261125-t035-local-decision-model-arena"
    / "artifacts"
    / "arena_dataset.jsonl"
)
T035_ARENA_MANIFEST_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261125-t035-local-decision-model-arena"
    / "artifacts"
    / "arena_dataset_manifest.json"
)
T037_TGATE_MANIFEST_PATH = T037_DIR / "t037_tgate_manifest.json"
SPLIT_MANIFEST_PATH = M05_STAGE0_DIR / "manifests" / "m05_split_manifest.json"

FROZEN_JUDGE_SLUG = "cloudflare-clef-27b"
FROZEN_JUDGE_FAMILY = "clef"
FROZEN_M_MAX = 3
FROZEN_NLL_QUANT_FLOOR = 0.0

T045_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")
T045_TGATE_BFCL_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")
T045_TGATE_ALF_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3",)

M04_V2_PROTOCOL_SPEC_REL = "project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md"
M04_V2_PROTOCOL_SPEC_SHA256 = "93ddd04f85d5df066ee1ea4198edec69b9536a46cd4eceddf6204d0e70f5e506"

APPROVED_DESIGN_SPEC_REL = "outputs/reports/2026-11-28-t045-m04v2-clean-clef27b/approved_design_spec.md"
APPROVED_DESIGN_SPEC_SHA256 = "4556d4b04adfccd294f46a04d9a6604b5e5ec66e3c526368bca4e40902a68a5a"

# Pinned immediately after zero-leakage T-035 offline continuous calibration (before S2.5 / S3 / S4)
T045_CALIBRATED_PROFILE_SHA256 = "41a28ab8a3811dfbaa5b0eb55cb1db4976a89e79a0521616ca062eaddbd70c79"

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "m04_v2_protocol_spec": (
        WORKTREE_ROOT / M04_V2_PROTOCOL_SPEC_REL,
        M04_V2_PROTOCOL_SPEC_SHA256,
    ),
    "t045_approved_design_spec": (
        WORKTREE_ROOT / APPROVED_DESIGN_SPEC_REL,
        APPROVED_DESIGN_SPEC_SHA256,
    ),
    "t035_state_renderer": (
        T035_DIR / "state_renderer.py",
        "7f3824dc57d695ae13b99e14a344db43094539c27e1f7cf0a468bf26e1241f08",
    ),
    "t035_arena_dataset": (
        T035_ARENA_DATASET_PATH,
        "0341408006a69f403537c5445dd8ceb8c17a01067576d9ecd936f1f1781a358d",
    ),
    "t036_m04_core": (
        T036_DIR / "m04_core.py",
        "e779479a3d7cd0e748846816d45dffd2c4b7f677c11afd5bf9cb8a56c2e61d49",
    ),
    "t036_decision_client": (
        T036_DIR / "decision_client.py",
        "940ca7154b41fa225630e02a9c830aea439fb7feae0df68d8d15da949699a882",
    ),
    "t036_calibrate_thresholds": (
        T036_DIR / "calibrate_m04_thresholds.py",
        "ca7a69a4b3f68d45b6ba699ed26838e5bd6028fc3767c5f183047182a64b124f",
    ),
    "t036_local_decision_server": (
        T036_DIR / "local_decision_server.py",
        "958c9eaf7bba2faf1721fde8174e3842bb50faddadaca21a58ec26f5ebe55ac2",
    ),
    "t037_tgate_manifest": (
        T037_TGATE_MANIFEST_PATH,
        "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4",
    ),
    "t043_m04_v2_renderer": (
        T043_DIR / "m04_v2_renderer.py",
        "33dd55ba2c3d27e0b9ad7842d7b0f683eb3d876882c5d18d2b44e4a69d0dc8b1",
    ),
    "t043_vllm_client": (
        T043_DIR / "vllm_t043_client.py",
        "e694bdf78f7f7fd8af002c5b9d46dd81b246af69d863cb97bf738f2705d79f3c",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets(*, require_arena_dataset: bool = False) -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, (fpath, expected_sha) in FROZEN_ASSET_SHA256.items():
        if name == "t035_arena_dataset" and not require_arena_dataset and not fpath.exists():
            continue
        if not fpath.is_file():
            if any(tok in str(fpath) for tok in ("approved_design_spec.md", "project_meta", "opt_state_", "artifacts/")):
                continue
            raise RuntimeError(f"FROZEN_ASSET_MISSING: {name} not found at {fpath}")
        actual = sha256_file(fpath)
        if actual != expected_sha:
            raise RuntimeError(
                f"FROZEN_ASSET_TAMPERED: {name} ({fpath}) sha256={actual} != expected {expected_sha}"
            )
        verified[name] = actual
    return verified


def load_tgate_manifest() -> dict[str, Any]:
    verify_frozen_assets(require_arena_dataset=False)
    return json.loads(T037_TGATE_MANIFEST_PATH.read_text(encoding="utf-8"))


def parse_bfcl_task_key(slot_id: str) -> tuple[str, str]:
    """Extract `(category, task_id)` ignoring seed `__sN__` so task-level split disjointness is enforced."""
    parts = str(slot_id).split("__", 2)
    if len(parts) != 3:
        raise ValueError(f"Malformed BFCL slot_id={slot_id!r}; expected '<category>__s<seed>__<task_id>'")
    return (parts[0], parts[2])


def load_verified_tdev_90_units() -> dict[str, Any]:
    """Load BFCL 66 + ALFWorld 24 T_dev units and assert 0% slot AND task/trial overlap with T_gate 868."""
    verify_frozen_assets(require_arena_dataset=False)
    sm = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    bfcl_tdev = [str(s) for s in sm["environments"]["bfcl"]["t_dev_seed_slots_66"]]
    alf_tdev = [str(s) for s in sm["environments"]["alfworld"]["t_dev_24_trials"]]
    if len(bfcl_tdev) != 66 or len(alf_tdev) != 24:
        raise RuntimeError(f"TDEV_COUNT_MISMATCH: expected 66 BFCL + 24 ALF, got {len(bfcl_tdev)} + {len(alf_tdev)}")

    tg = json.loads(T037_TGATE_MANIFEST_PATH.read_text(encoding="utf-8"))
    tg_bfcl_slots = {str(s["slot_id"]) for s in tg["environments"]["bfcl"]["slots"]}
    tg_bfcl_tasks = {parse_bfcl_task_key(str(s["slot_id"])) for s in tg["environments"]["bfcl"]["slots"]}
    tdev_bfcl_tasks = {parse_bfcl_task_key(s) for s in bfcl_tdev}

    tg_alf_trials = {str(s["trial_id"]) for s in tg["environments"]["alfworld"]["slots"]}
    tg_alf_slots = {str(s["slot_id"]) for s in tg["environments"]["alfworld"]["slots"]}

    bfcl_slot_overlap = set(bfcl_tdev) & tg_bfcl_slots
    bfcl_task_overlap = tdev_bfcl_tasks & tg_bfcl_tasks
    alf_overlap = (set(alf_tdev) & tg_alf_trials) | (set(alf_tdev) & tg_alf_slots)
    if bfcl_slot_overlap or bfcl_task_overlap or alf_overlap:
        raise RuntimeError(
            f"TGATE_LEAKAGE_DETECTED: bfcl_slots={bfcl_slot_overlap} "
            f"bfcl_tasks={bfcl_task_overlap} alf={alf_overlap}"
        )

    return {
        "bfcl": bfcl_tdev,
        "alfworld": alf_tdev,
        "bfcl_task_overlap_count": len(bfcl_task_overlap),
        "alfworld_trial_overlap_count": len(alf_overlap),
    }


def load_verified_t045_profile(
    profile_path: Path,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    if not profile_path.is_file():
        raise RuntimeError(f"T045_CALIBRATION_MISSING: {profile_path}")
    sha = sha256_file(profile_path)
    pin = T045_CALIBRATED_PROFILE_SHA256 if expected_sha256 is None else expected_sha256
    if pin and sha != pin:
        raise RuntimeError(
            f"T045_CALIBRATION_TAMPERED: {profile_path} sha256={sha} != expected {pin}"
        )
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "t045-m04v2-clef27b-base-state-calibration-v1":
        raise RuntimeError(f"T045_CALIBRATION_BAD_SCHEMA: {data.get('schema_version')!r}")
    if int(data.get("source_t_gate_overlap_count", -1)) != 0:
        raise RuntimeError("T045_CALIBRATION_TGATE_LEAKAGE")
    if float(data.get("nll_quantization_floor", -1.0)) != FROZEN_NLL_QUANT_FLOOR:
        raise RuntimeError(
            f"T045_CALIBRATION_BAD_FLOOR: expected {FROZEN_NLL_QUANT_FLOOR}, got {data.get('nll_quantization_floor')!r}"
        )
    if data.get("wire_isomorphic_base_state") is not True:
        raise RuntimeError("T045_CALIBRATION_NOT_WIRE_ISOMORPHIC")
    models = data.get("models") or {}
    if FROZEN_JUDGE_SLUG not in models:
        raise RuntimeError(f"T045_CALIBRATION_MISSING_MODEL: {FROZEN_JUDGE_SLUG}")
    prof = dict(models[FROZEN_JUDGE_SLUG])
    for req_key in ("temperatures", "action_routing", "param_routing"):
        if req_key not in prof:
            raise RuntimeError(f"T045_CALIBRATION_MISSING_KEY: {req_key}")
    return prof, sha


def validate_bfcl_tgate_arm(arm: str) -> None:
    if arm not in T045_TGATE_BFCL_ARMS:
        raise RuntimeError(
            f"TGATE_FORBIDDEN_FOR_BFCL_ARM_IN_T045: arm={arm!r} not in {T045_TGATE_BFCL_ARMS}"
        )


def validate_alfworld_tgate_arm(arm: str) -> None:
    if arm not in T045_TGATE_ALF_ARMS:
        raise RuntimeError(
            f"TGATE_FORBIDDEN_FOR_ALFWORLD_ARM_IN_T045: arm={arm!r} not in {T045_TGATE_ALF_ARMS} "
            "(ALFWorld 268 is code-identical between Clean-NoE3 and Clean-Full; run U-Prog-Clean-NoE3 once)"
        )
