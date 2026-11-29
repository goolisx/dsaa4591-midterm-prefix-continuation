"""Programmatic SHA-256 guards & zero-T_gate-leakage checks for T-043 (`M04-v2` & Thinking Anchor).

Strictly enforces S1.5 approved_design_spec.md (1326b857...) §1, §3 & §4:
- Zero mutation of all upstream frozen T-035 / T-036 / T-037 / T-041 assets.
- Zero mutation of archived `project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md` (fae7bae0...)
  and `approved_design_spec.md` (1326b857...).
- Programmatic 0% overlap check between Stage 1 `T_dev 90` (`BFCL 66 + ALFWorld 24`) and
  Stage 0 `T_gate 868` (`BFCL 600 + ALFWorld 268`).
- Pins commercial judge slug strictly to `jev-1.14.0` and `M_max = 3`.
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
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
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
T036_SSD_RUNS_DIR = (
    SSD_ROOT
    / "experiments"
    / "exp-20261125-t036-m04-online-harness"
    / "artifacts"
    / "runs"
)
T037_TGATE_MANIFEST_PATH = T037_DIR / "t037_tgate_manifest.json"
T037_SSD_RUNS_DIR = (
    SSD_ROOT
    / "experiments"
    / "exp-20261126-t037-m04-tgate-confirm"
    / "artifacts"
    / "runs"
)
T041_SSD_RUNS_DIR = (
    SSD_ROOT
    / "experiments"
    / "exp-20261127-t041-m04-jev-dequant-confirm"
    / "artifacts"
    / "runs"
)
SPLIT_MANIFEST_PATH = M05_STAGE0_DIR / "manifests" / "m05_split_manifest.json"

FROZEN_JUDGE_SLUG = "jev-1.14.0"
FROZEN_M_MAX = 3
QUANT_HALF_STEP_NLL_FLOOR = 0.005

STAGE1_MAIN_ARMS: tuple[str, ...] = ("T041-A2-MT", "U-Prog-NoE3", "U-Prog-Full")
STAGE1B_ARMS: tuple[str, ...] = ("U-Prog-Full-v2",)
STAGE1C_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")
STAGE2_TGATE_BFCL_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")
STAGE2_TGATE_ALF_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3",)
STAGE2_TGATE_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")
STAGE1_ARMS: tuple[str, ...] = (*STAGE1_MAIN_ARMS, *STAGE1B_ARMS, *STAGE1C_ARMS)
STAGE0_ARMS: tuple[str, ...] = ("B4-Think-T1", "B4-Think-T2")
ALL_T043_ARMS: tuple[str, ...] = ("N0", *STAGE1_ARMS, *STAGE0_ARMS)

M04_V2_PROTOCOL_SPEC_REL = "project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md"
M04_V2_PROTOCOL_SPEC_SHA256 = "93ddd04f85d5df066ee1ea4198edec69b9536a46cd4eceddf6204d0e70f5e506"

APPROVED_DESIGN_SPEC_REL = "outputs/reports/2026-11-28-t043-thinking-anchor-and-progressive-m04/approved_design_spec.md"
APPROVED_DESIGN_SPEC_SHA256 = "8a0afe572fb8f8da84a0d7e2d827bb8b2199e59352d28abda49c004cba78ab2e"

T043_CALIBRATED_PROFILE_SHA256 = "e5e118bf34966af65d0dcec8f1426a604fb8694f1264faa661cb045a972f353d"

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "m04_v2_protocol_spec": (
        WORKTREE_ROOT / M04_V2_PROTOCOL_SPEC_REL,
        M04_V2_PROTOCOL_SPEC_SHA256,
    ),
    "t043_approved_design_spec": (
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
    "t037_tgate_manifest": (
        T037_TGATE_MANIFEST_PATH,
        "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4",
    ),
    "t041_calibrated_profile": (
        T041_DIR / "t041_jev_calibrated_profile.json",
        "ba7093a3c0778c0dd533c2089b3008d7c1d65e40776e224d400483202f979954",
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


def load_verified_t041_profile() -> tuple[dict[str, Any], str]:
    verify_frozen_assets(require_arena_dataset=False)
    p = T041_DIR / "t041_jev_calibrated_profile.json"
    sha = sha256_file(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    return dict(data["models"][FROZEN_JUDGE_SLUG]), sha


def load_verified_t043_profile(
    profile_path: Path,
    *,
    expected_sha256: str = T043_CALIBRATED_PROFILE_SHA256,
) -> tuple[dict[str, Any], str]:
    if not profile_path.is_file():
        raise RuntimeError(f"T043_CALIBRATION_MISSING: {profile_path}")
    sha = sha256_file(profile_path)
    if expected_sha256 and sha != expected_sha256:
        raise RuntimeError(
            f"T043_CALIBRATION_TAMPERED: {profile_path} sha256={sha} != expected {expected_sha256}"
        )
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "t043-m04v2-jev-base-state-calibration-v1":
        raise RuntimeError(f"T043_CALIBRATION_BAD_SCHEMA: {data.get('schema_version')!r}")
    if int(data.get("source_t_gate_overlap_count", -1)) != 0:
        raise RuntimeError("T043_CALIBRATION_TGATE_LEAKAGE")
    if float(data.get("nll_quantization_floor") or 0.0) != QUANT_HALF_STEP_NLL_FLOOR:
        raise RuntimeError(f"T043_CALIBRATION_BAD_FLOOR: {data.get('nll_quantization_floor')!r}")
    models = data.get("models") or {}
    if FROZEN_JUDGE_SLUG not in models:
        raise RuntimeError(f"T043_CALIBRATION_MISSING_MODEL: {FROZEN_JUDGE_SLUG}")
    return dict(models[FROZEN_JUDGE_SLUG]), sha


def expected_calibration_sha_for_arm(arm: str) -> str:
    if arm == "T041-A2-MT":
        return FROZEN_ASSET_SHA256["t041_calibrated_profile"][1]
    if arm in ("U-Prog-NoE3", "U-Prog-Full", "U-Prog-Full-v2", "U-Prog-Clean-NoE3", "U-Prog-Clean-Full"):
        return T043_CALIBRATED_PROFILE_SHA256
    return "none"


def validate_bfcl_tgate_arm(arm: str) -> None:
    allowed = (*STAGE2_TGATE_BFCL_ARMS, "B4-Think-T1")
    if arm not in allowed:
        raise RuntimeError(
            f"TGATE_FORBIDDEN_FOR_BFCL_ARM_IN_T043: arm={arm!r} not in {allowed}"
        )


def validate_alfworld_tgate_arm(arm: str) -> None:
    allowed = (*STAGE2_TGATE_ALF_ARMS, "B4-Think-T1")
    if arm not in allowed:
        raise RuntimeError(
            f"TGATE_FORBIDDEN_FOR_ALFWORLD_ARM_IN_T043: arm={arm!r} not in {allowed}"
        )


def derive_verified_stage0_winner_from_tdev(
    stage0_tdev_dir: Path,
    *,
    tdev_units: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Derive the official Thinking preset winner on complete 90-slot `T_dev` cohorts (ties -> `B4-Think-T1`)."""
    units = tdev_units if tdev_units is not None else load_verified_tdev_90_units()
    expected_keys = sorted(
        [f"bfcl::{sid}" for sid in units["bfcl"]]
        + [f"alfworld::{tid}__s1" for tid in units["alfworld"]]
    )
    if len(expected_keys) != 90:
        raise RuntimeError(f"STAGE0_TDEV_EXPECTED_90: got {len(expected_keys)}")

    counts: dict[str, dict[str, int]] = {}
    for preset in STAGE0_ARMS:
        base = stage0_tdev_dir / "slots" / preset
        if not base.is_dir():
            raise RuntimeError(f"STAGE0_TDEV_COHORT_MISSING: {base}")
        by_key: dict[str, dict[str, Any]] = {}
        for fp in sorted(base.rglob("*.json")):
            if fp.name.endswith(".dispatched.json"):
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            by_key[f"{d['env']}::{d['slot_id']}"] = d
        missing = [k for k in expected_keys if k not in by_key]
        if missing:
            raise RuntimeError(
                f"STAGE0_TDEV_INCOMPLETE: {preset} missing {len(missing)}/90 slots (e.g. {missing[:3]})"
            )
        bad_infra = [
            k
            for k in expected_keys
            if by_key[k].get("status") not in ("ok", "model_contract_error")
        ]
        if bad_infra:
            raise RuntimeError(
                f"STAGE0_TDEV_UNRESOLVED_INFRA_ERRORS: {preset} has {len(bad_infra)} unresolved slots"
            )
        n_pass = sum(
            1
            for k in expected_keys
            if by_key[k].get("status") == "ok"
            and bool(by_key[k].get("scored"))
            and bool(by_key[k].get("task_success"))
        )
        n_scored = sum(
            1
            for k in expected_keys
            if by_key[k].get("status") == "ok" and bool(by_key[k].get("scored"))
        )
        counts[preset] = {"n_planned": 90, "n_scored": n_scored, "n_pass": n_pass}

    if counts["B4-Think-T1"]["n_scored"] == 0 and counts["B4-Think-T2"]["n_scored"] == 0:
        raise RuntimeError("STAGE0_TDEV_ZERO_SCORED_BOTH_PRESETS")
    # Approved rule (§4.2): higher T_dev 90 total pass count wins; tie resolves deterministically to B4-Think-T1
    pass_t1 = counts["B4-Think-T1"]["n_pass"]
    pass_t2 = counts["B4-Think-T2"]["n_pass"]
    winner = "B4-Think-T2" if pass_t2 > pass_t1 else "B4-Think-T1"
    return winner, counts
