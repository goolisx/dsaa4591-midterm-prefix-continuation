"""Programmatic SHA-256 guards, 6-tier × 4-arm registry & strict isolation checks for T-064.

Strictly enforces S1.5 `approved_design_spec.md` (`c2c36b0063c6ae78042d8f9d66f43f7db67068268a63bbab9e915f88c6738747`):
- Zero mutation of all 24 upstream frozen assets (`T-035`..`T-057`) and `scripts/orchestrator/`.
- Hard isolation guard forbidding any path under `./data/external_archive_guard/`.
- Locks benchmark to frozen `BFCL v4` multi-turn `T_gate 600` (`t037_tgate_manifest.json`) across all 6 `Qwen3.5` tiers.
- Locks the 4 `Clean-MT-NoSandbox` judge-seat arms (`sandbox_probes_total == 0`):
  1. `SelfExam1-SelfMT-NoSandbox` (`(Self, Self)`, `$0.00` Jev API, `ledger_slot_id == "none"`)
  2. `SelfExam1-JevMT-NoSandbox` (`(Self, Jev)`)
  3. `JevExam1-SelfMT-NoSandbox` (`(Jev, Self)`)
  4. `JevExam1-JevMT-NoSandbox` (`(Jev, Jev)`; 5 non-4B tiers on `T_gate`, `4B` blocked & reused from `T-057 C2`)
"""

from __future__ import annotations

from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
SSD_ROOT = Path(os.environ.get("FYP_DATA_ROOT", "./data"))
FORBIDDEN_MIDTERM_TOKEN = "external_archive_guard"

T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T037_DIR = WORKTREE_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T047_DIR = WORKTREE_ROOT / "experiments" / "exp-20261129-t047-executor-scaling-jev"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
T051_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t051-large-tier-self-and-jevmt-ablation"
T052_DIR = WORKTREE_ROOT / "experiments" / "exp-20261201-t052-jev-except-mt-self-ablation"
T057_DIR = WORKTREE_ROOT / "experiments" / "exp-20261204-t057-m04v23-component-ablation"
M05_STAGE0_DIR = WORKTREE_ROOT / "experiments" / "exp-20261122-m05-stage0"

REPORT_DIR = WORKTREE_ROOT / "outputs" / "reports" / "2026-12-14-t064-nosandbox-2x2-scaling"
APPROVED_SPEC_PATH = REPORT_DIR / "approved_design_spec.md"
APPROVED_SPEC_SHA256 = "c2c36b0063c6ae78042d8f9d66f43f7db67068268a63bbab9e915f88c6738747"

T035_ARENA_DATASET_PATH = (
    SSD_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena" / "artifacts" / "arena_dataset.jsonl"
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
T043_JEV_CALIBRATION_PATH = T047_DIR / "t043_jev_calibrated_profile.json"
T023_BFCL600_REF_PATH = T047_DIR / "t023_bfcl600_reference.json"
MISS_FUNC_HELDOUT_TOOLS_PATH = T047_DIR / "miss_func_heldout_tools.json"
T050_SELF_CALIBRATION_PATH = T050_DIR / "t050_self_judge_calibrated_profiles.json"
T051_SELF_CALIBRATION_PATH = T051_DIR / "t051_large_tier_self_judge_profiles.json"
T054_ANALYZER_PATH = WORKTREE_ROOT / "outputs" / "reports" / "2026-12-02-t054-clean-track-b-bfcl" / "analyze_t054_clean_track_b.py"
T055_ANALYZER_PATH = WORKTREE_ROOT / "outputs" / "reports" / "2026-12-03-t055-multiscale-clean-track-b" / "analyze_t055_multiscale_clean_track_b.py"

FROZEN_M_MAX = 3
FROZEN_JEV_SLUG = "jev-1.14.0"
FROZEN_JEV_FAMILY = "typesafe_jev"
FROZEN_M1A_FAMILY = "vllm_method1a"

T043_JEV_CALIBRATION_SHA256 = "e5e118bf34966af65d0dcec8f1426a604fb8694f1264faa661cb045a972f353d"
T050_SELF_CALIBRATION_SHA256 = "3547799340aec4a8feec3085be6a79e8655fa6adf28dca05bb4e1e91c6007177"
T051_SELF_CALIBRATION_SHA256 = "22b538824e6121cd09a0b4dc61823402c404407d036eb8df45d8a4fcaff58adb"

ARM_SELF_SELF = "SelfExam1-SelfMT-NoSandbox"
ARM_SELF_JEV = "SelfExam1-JevMT-NoSandbox"
ARM_JEV_SELF = "JevExam1-SelfMT-NoSandbox"
ARM_JEV_JEV = "JevExam1-JevMT-NoSandbox"

T064_ARMS: tuple[str, ...] = (
    ARM_SELF_SELF,
    ARM_SELF_JEV,
    ARM_JEV_SELF,
    ARM_JEV_JEV,
)

ARM_SPECS: dict[str, dict[str, Any]] = {
    ARM_SELF_SELF: {
        "arm": ARM_SELF_SELF,
        "action_judge_kind": "self",
        "mt_judge_kind": "self",
        "uses_jev": False,
        "short_tag": "self_self",
        "paired_t052_arm": "ExecJudge-NoE3",
    },
    ARM_SELF_JEV: {
        "arm": ARM_SELF_JEV,
        "action_judge_kind": "self",
        "mt_judge_kind": "jev",
        "uses_jev": True,
        "short_tag": "self_jev",
        "paired_t052_arm": "ExecJudge-JevMT-NoE3",
    },
    ARM_JEV_SELF: {
        "arm": ARM_JEV_SELF,
        "action_judge_kind": "jev",
        "mt_judge_kind": "self",
        "uses_jev": True,
        "short_tag": "jev_self",
        "paired_t052_arm": "JevExam1-SelfMT-NoE3",
    },
    ARM_JEV_JEV: {
        "arm": ARM_JEV_JEV,
        "action_judge_kind": "jev",
        "mt_judge_kind": "jev",
        "uses_jev": True,
        "short_tag": "jev_jev",
        "paired_t052_arm": "U-Prog-Clean-NoE3",
    },
}

T064_TIERS: tuple[str, ...] = (
    "qwen3.5-0.8b",
    "qwen3.5-2b",
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.5-35b-a3b-awq",
    "qwen3.5-27b-awq",
)
ALL_SIX_TIERS = T064_TIERS

EXECUTOR_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b": {
        "executor_slug": "qwen3.5-0.8b",
        "hf_repo_id": "Qwen/Qwen3.5-0.8B",
        "served_model_name": "Qwen/Qwen3.5-0.8B",
        "remote_model_dir": "./models/Qwen3.5-0.8B",
        "total_params_b": 0.8,
        "active_params_b": 0.8,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "tp_size": 1,
        "replicas_per_host": 2,
        "tunnels_per_replica": 2,
        "max_model_len": 131072,
        "max_num_seqs": 24,
        "pilot_concurrency": 4,
        "tgate_concurrency": 16,
        "self_cal_source": "t050",
    },
    "qwen3.5-2b": {
        "executor_slug": "qwen3.5-2b",
        "hf_repo_id": "Qwen/Qwen3.5-2B",
        "served_model_name": "Qwen/Qwen3.5-2B",
        "remote_model_dir": "./models/Qwen3.5-2B",
        "total_params_b": 2.0,
        "active_params_b": 2.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "tp_size": 1,
        "replicas_per_host": 2,
        "tunnels_per_replica": 2,
        "max_model_len": 131072,
        "max_num_seqs": 24,
        "pilot_concurrency": 4,
        "tgate_concurrency": 16,
        "self_cal_source": "t050",
    },
    "qwen3.5-4b": {
        "executor_slug": "qwen3.5-4b",
        "hf_repo_id": "Qwen/Qwen3.5-4B",
        "served_model_name": "Qwen/Qwen3.5-4B",
        "remote_model_dir": "./models/Qwen3.5-4B",
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "tp_size": 1,
        "replicas_per_host": 2,
        "tunnels_per_replica": 2,
        "max_model_len": 196608,
        "max_num_seqs": 16,
        "pilot_concurrency": 4,
        "tgate_concurrency": 12,
        "self_cal_source": "t050",
    },
    "qwen3.5-9b": {
        "executor_slug": "qwen3.5-9b",
        "hf_repo_id": "Qwen/Qwen3.5-9B",
        "served_model_name": "Qwen/Qwen3.5-9B",
        "remote_model_dir": "./models/Qwen3.5-9B",
        "total_params_b": 9.0,
        "active_params_b": 9.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "tp_size": 2,
        "replicas_per_host": 1,
        "tunnels_per_replica": 3,
        "max_model_len": 131072,
        "max_num_seqs": 24,
        "pilot_concurrency": 4,
        "tgate_concurrency": 12,
        "self_cal_source": "t050",
    },
    "qwen3.5-35b-a3b-awq": {
        "executor_slug": "qwen3.5-35b-a3b-awq",
        "hf_repo_id": "QuantTrio/Qwen3.5-35B-A3B-AWQ",
        "served_model_name": "QuantTrio/Qwen3.5-35B-A3B-AWQ",
        "remote_model_dir": "./models/Qwen3.5-35B-A3B-AWQ",
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "precision": "awq4-moe",
        "vllm_dtype": "auto",
        "tp_size": 2,
        "replicas_per_host": 1,
        "tunnels_per_replica": 3,
        "max_model_len": 131072,
        "max_num_seqs": 24,
        "pilot_concurrency": 4,
        "tgate_concurrency": 12,
        "self_cal_source": "t051",
    },
    "qwen3.5-27b-awq": {
        "executor_slug": "qwen3.5-27b-awq",
        "hf_repo_id": "QuantTrio/Qwen3.5-27B-AWQ",
        "served_model_name": "QuantTrio/Qwen3.5-27B-AWQ",
        "remote_model_dir": "./models/Qwen3.5-27B-AWQ",
        "total_params_b": 27.0,
        "active_params_b": 27.0,
        "precision": "awq4",
        "vllm_dtype": "auto",
        "tp_size": 2,
        "replicas_per_host": 1,
        "tunnels_per_replica": 3,
        "max_model_len": 131072,
        "max_num_seqs": 24,
        "pilot_concurrency": 4,
        "tgate_concurrency": 12,
        "self_cal_source": "t051",
    },
}

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "approved_design_spec": (APPROVED_SPEC_PATH, APPROVED_SPEC_SHA256),
    "m04_v2_spec": (
        WORKTREE_ROOT / "project_meta" / "M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md",
        "93ddd04f85d5df066ee1ea4198edec69b9536a46cd4eceddf6204d0e70f5e506",
    ),
    "t035_state_renderer": (
        T035_DIR / "state_renderer.py",
        "7f3824dc57d695ae13b99e14a344db43094539c27e1f7cf0a468bf26e1241f08",
    ),
    "t035_vllm_baseline_runner": (
        T035_DIR / "vllm_baseline_runner.py",
        "34a170a6995b9c972b0b41fe044b3dfb34247f104c012e1d44ade3406df60c55",
    ),
    "t035_arena_dataset": (
        T035_ARENA_DATASET_PATH,
        "0341408006a69f403537c5445dd8ceb8c17a01067576d9ecd936f1f1781a358d",
    ),
    "t035_arena_manifest": (
        T035_ARENA_MANIFEST_PATH,
        "ed06e3658e7233833a90ec151a774ac7b1b3c43aeeb8a30442921454ed96989b",
    ),
    "t036_m04_core": (
        T036_DIR / "m04_core.py",
        "e779479a3d7cd0e748846816d45dffd2c4b7f677c11afd5bf9cb8a56c2e61d49",
    ),
    "t036_decision_client": (
        T036_DIR / "decision_client.py",
        "940ca7154b41fa225630e02a9c830aea439fb7feae0df68d8d15da949699a882",
    ),
    "t036_calibrate_m04_thresholds": (
        T036_DIR / "calibrate_m04_thresholds.py",
        "ca7a69a4b3f68d45b6ba699ed26838e5bd6028fc3767c5f183047182a64b124f",
    ),
    "t037_tgate_manifest": (
        T037_TGATE_MANIFEST_PATH,
        "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4",
    ),
    "t040_typesafe_jev_client": (
        T040_DIR / "typesafe_jev_client.py",
        "eb3428b033f91d261bc3023d982c5a21f2fdbb3a01254d877b0a8b080274b5d9",
    ),
    "t040_typesafe_jev_gateway": (
        T040_DIR / "typesafe_jev_gateway.py",
        "c8b3651ba7461ab56f3087c6a34cc3a1c35cf9fab65969e19f9334eb6c64e69e",
    ),
    "t043_m04_v2_renderer": (
        T043_DIR / "m04_v2_renderer.py",
        "33dd55ba2c3d27e0b9ad7842d7b0f683eb3d876882c5d18d2b44e4a69d0dc8b1",
    ),
    "t043_vllm_client": (
        T043_DIR / "vllm_t043_client.py",
        "e694bdf78f7f7fd8af002c5b9d46dd81b246af69d863cb97bf738f2705d79f3c",
    ),
    "t043_jev_calibrated_profile": (
        T043_JEV_CALIBRATION_PATH,
        T043_JEV_CALIBRATION_SHA256,
    ),
    "t023_bfcl600_reference": (
        T023_BFCL600_REF_PATH,
        "923730bdafad2c0905ece333b2d9fce7ef864b32d0ac7e085ea3e91bb35eebf8",
    ),
    "miss_func_heldout_tools": (
        MISS_FUNC_HELDOUT_TOOLS_PATH,
        "3532ebf1ba56496e969e25c1b2d4b2b950e4c2ccb70c14cb81c1ceea9e0af252",
    ),
    "t050_split_judge_controller": (
        T050_DIR / "m04_v2_3_split_judge_controller.py",
        "d5832e8c0a5814a3dec912032af7625ef45bfd9687babb2a345402b85f5b98f7",
    ),
    "t050_vllm_method1a_client": (
        T050_DIR / "vllm_method1a_client.py",
        "92e6897a9122e6063e274e71c9135ddb96fa9c596352ae1998bddd1307cd8229",
    ),
    "t050_self_judge_calibrated_profiles": (
        T050_SELF_CALIBRATION_PATH,
        T050_SELF_CALIBRATION_SHA256,
    ),
    "t051_large_tier_self_judge_profiles": (
        T051_SELF_CALIBRATION_PATH,
        T051_SELF_CALIBRATION_SHA256,
    ),
    "t052_jev_gateway": (
        T052_DIR / "t052_jev_gateway.py",
        "210508e78830a92219651ef6e3375b92d3dadd27278451116cefd78f800cb3c2",
    ),
    "t057_component_ablation_controller": (
        T057_DIR / "m04_v2_3_component_ablation_controller.py",
        "a874da9b435d51138fbd1a8240c570108c8de3677f49cb6c2d7cb474e4aa7284",
    ),
    "t054_clean_track_b_analyzer": (
        T054_ANALYZER_PATH,
        "26e80f12988c38384c78ab5a443b6c6d34f782c812701d04e87f3a1747badb4a",
    ),
    "t055_multiscale_clean_track_b_analyzer": (
        T055_ANALYZER_PATH,
        "c9b781a21149769dc55f41140e7102d318cfff72cf7e925429e89ff7c968c013",
    ),
}


def assert_not_midterm_admin_path(path: str | Path) -> Path:
    """Forbid any write/output/ledger path pointing into the parallel session's external_archive_guard dir."""
    raw = str(path)
    abs_p = Path(os.path.abspath(raw))
    res_p = Path(path).resolve(strict=False)
    for candidate in (Path(raw), abs_p, res_p):
        if FORBIDDEN_MIDTERM_TOKEN in candidate.parts or FORBIDDEN_MIDTERM_TOKEN in str(candidate):
            raise RuntimeError(f"EXTERNAL_ARCHIVE_GUARD_ISOLATION_BREACH: forbidden path {path!r}")
    return res_p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets() -> dict[str, str]:
    assert_not_midterm_admin_path(EXP_DIR / "artifacts")
    assert_not_midterm_admin_path(REPORT_DIR)
    verified: dict[str, str] = {}
    for name, (fpath, expected_sha) in FROZEN_ASSET_SHA256.items():
        if not fpath.is_file():
            if any(tok in str(fpath) for tok in ("approved_design_spec.md", "project_meta", "opt_state_", "artifacts/")):
                continue
            raise RuntimeError(f"FROZEN_ASSET_MISSING [{name}]: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected_sha:
            raise RuntimeError(
                f"FROZEN_ASSET_SHA256_MISMATCH [{name}] ({fpath}): expected {expected_sha}, got {actual}"
            )
        verified[name] = actual
    return verified


def get_executor_spec(executor_slug: str) -> dict[str, Any]:
    if executor_slug not in EXECUTOR_REGISTRY:
        raise ValueError(f"Unsupported executor_slug={executor_slug!r}; valid={ALL_SIX_TIERS}")
    return dict(EXECUTOR_REGISTRY[executor_slug])


def get_self_calibration_path_and_sha(executor_slug: str) -> tuple[Path, str]:
    spec = get_executor_spec(executor_slug)
    if spec["self_cal_source"] == "t050":
        return T050_SELF_CALIBRATION_PATH, T050_SELF_CALIBRATION_SHA256
    if spec["self_cal_source"] == "t051":
        return T051_SELF_CALIBRATION_PATH, T051_SELF_CALIBRATION_SHA256
    raise RuntimeError(f"Invalid self_cal_source for {executor_slug}: {spec}")


def validate_arm(arm: str) -> dict[str, Any]:
    if arm not in ARM_SPECS:
        raise ValueError(f"Unsupported T-064 arm={arm!r}; valid={T064_ARMS}")
    return dict(ARM_SPECS[arm])


def get_runnable_tgate_arms_for_tier(executor_slug: str) -> tuple[str, ...]:
    get_executor_spec(executor_slug)
    if executor_slug == "qwen3.5-4b":
        return (ARM_SELF_SELF, ARM_SELF_JEV, ARM_JEV_SELF)
    return T064_ARMS


def assert_tgate_arm_allowed(executor_slug: str, arm: str) -> None:
    get_executor_spec(executor_slug)
    validate_arm(arm)
    if executor_slug == "qwen3.5-4b" and arm == ARM_JEV_JEV:
        raise RuntimeError(
            "T064_4B_JEV_JEV_TGATE_RERUN_FORBIDDEN: qwen3.5-4b (Jev, Jev)-NoSandbox is frozen read-only from T-057 C2 (334/600)"
        )


def build_ledger_slot_id(executor_slug: str, arm: str, slot_id: str) -> str:
    get_executor_spec(executor_slug)
    spec = validate_arm(arm)
    if not spec["uses_jev"]:
        return "none"
    return f"{executor_slug}::{arm}::{slot_id}"


def parse_bfcl_task_key(slot_id: str) -> tuple[str, str]:
    parts = str(slot_id).split("__", 2)
    if len(parts) != 3 or not parts[1].startswith("s"):
        raise ValueError(f"Invalid BFCL slot_id={slot_id!r}")
    return (parts[0], parts[2])


def load_tgate_bfcl_manifest() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if sha256_file(T037_TGATE_MANIFEST_PATH) != FROZEN_ASSET_SHA256["t037_tgate_manifest"][1]:
        raise RuntimeError("T037_TGATE_MANIFEST_SHA_MISMATCH")
    data = json.loads(T037_TGATE_MANIFEST_PATH.read_text(encoding="utf-8"))
    slots = list(data["environments"]["bfcl"]["slots"])
    if len(slots) != 600:
        raise RuntimeError(f"Expected 600 BFCL T_gate slots, got {len(slots)}")
    return data, slots


def load_verified_tdev_bfcl_66() -> list[str]:
    sm = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    tdev_bfcl = [str(s) for s in sm["environments"]["bfcl"]["t_dev_seed_slots_66"]]
    if len(tdev_bfcl) != 66:
        raise RuntimeError(f"Expected 66 BFCL T_dev slots, got {len(tdev_bfcl)}")
    _, tgate_slots = load_tgate_bfcl_manifest()
    tgate_ids = {str(s["slot_id"]) for s in tgate_slots}
    tgate_tasks = {parse_bfcl_task_key(s) for s in tgate_ids}
    tdev_tasks = {parse_bfcl_task_key(s) for s in tdev_bfcl}
    if (set(tdev_bfcl) & tgate_ids) or (tdev_tasks & tgate_tasks):
        raise RuntimeError("TGATE_LEAKAGE_DETECTED between T_dev BFCL 66 and T_gate BFCL 600")
    return tdev_bfcl


def load_verified_t043_jev_profile(path: Path = T043_JEV_CALIBRATION_PATH) -> tuple[dict[str, Any], str]:
    sha = sha256_file(path)
    if sha != T043_JEV_CALIBRATION_SHA256:
        raise RuntimeError(
            f"JEV_CALIBRATION_SHA256_MISMATCH ({path}): expected {T043_JEV_CALIBRATION_SHA256}, got {sha}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    prof = data["models"][FROZEN_JEV_SLUG]
    if int(prof["action_routing"]["m_max_default"]) != FROZEN_M_MAX:
        raise RuntimeError("Jev profile m_max_default != 3")
    return dict(prof), sha


def load_verified_self_judge_profile(executor_slug: str) -> tuple[dict[str, Any], str]:
    path, expected_sha = get_self_calibration_path_and_sha(executor_slug)
    if not path.is_file():
        raise RuntimeError(f"SELF_JUDGE_CALIBRATION_FILE_MISSING: {path}")
    sha = sha256_file(path)
    if sha != expected_sha:
        raise RuntimeError(f"SELF_JUDGE_CALIBRATION_SHA256_MISMATCH ({path}): expected {expected_sha}, got {sha}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if int(data.get("source_t_gate_overlap_count", -1)) != 0:
        raise RuntimeError(f"SELF_JUDGE_CAL_TGATE_OVERLAP_NONZERO in {path}")
    if str(data.get("source_dataset_sha256") or "") != FROZEN_ASSET_SHA256["t035_arena_dataset"][1]:
        raise RuntimeError(f"SELF_JUDGE_CAL_DATASET_SHA_MISMATCH in {path}")
    if float(data.get("nll_quantization_floor", -1.0)) != 0.0:
        raise RuntimeError(f"SELF_JUDGE_CAL_FLOOR_NONZERO in {path}")
    if data.get("wire_isomorphic_base_state") is not True:
        raise RuntimeError(f"SELF_JUDGE_CAL_NOT_WIRE_ISOMORPHIC in {path}")
    models = data.get("models") or {}
    if executor_slug not in models:
        raise RuntimeError(f"Missing tier {executor_slug!r} in {path}; keys={sorted(models.keys())}")
    prof = dict(models[executor_slug])
    temps = prof["temperatures"]
    if float(temps["action"]) != float(temps["mt_judge"]):
        raise RuntimeError(f"T_mt_judge != T_action for {executor_slug}")
    return prof, sha


def is_vllm_context_overflow_msg(msg: str) -> bool:
    return ("HTTP 400" in msg or "HTTP_400" in msg) and (
        "maximum context length is" in msg
        or '"param":"input_tokens"' in msg
        or '"param": "input_tokens"' in msg
    )


def is_terminal_model_contract_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "ProbeStop" and "model_contract_error" in str(exc):
        return True
    return is_vllm_context_overflow_msg(str(exc))


def is_synchronous_zero_charge_402_event(rec: Mapping[str, Any]) -> bool:
    """Return True iff a WAL record is an explicit synchronous zero-charge HTTP 402 billing refusal."""
    try:
        raw_cost = rec.get("cost_usd")
        cost_dec = Decimal(str(raw_cost if raw_cost is not None else "0"))
    except Exception:
        return False
    return (
        str(rec.get("event") or "") == "judge_error"
        and int(rec.get("http_status") or 0) == 402
        and rec.get("usage_available") is not True
        and cost_dec == Decimal("0")
    )


def is_billing_402_halt_record(rec: Mapping[str, Any], live_lifetime_jerr: int) -> bool:
    """Return True iff a cached slot JSON failed solely due to commercial HTTP 402 credit exhaustion."""
    arm = str(rec.get("arm") or "")
    if arm not in ARM_SPECS or not ARM_SPECS[arm]["uses_jev"]:
        return False
    if int(live_lifetime_jerr) != 0:
        return False
    st = str(rec.get("status") or "")
    if st not in ("judge_error", "error"):
        return False
    err_str = str(rec.get("error") or "")
    if "HTTP_402" not in err_str:
        return False
    spec = ARM_SPECS[arm]
    if "judge_error@uprog_blind_exam1" in err_str and spec["action_judge_kind"] != "jev":
        return False
    if "judge_error@uprog_mt_judge" in err_str and spec["mt_judge_kind"] != "jev":
        return False
    return True


def _is_strict_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def validate_slot_record_identity(
    rec: Mapping[str, Any],
    *,
    expected_slot_id: str,
    expected_arm: str,
    expected_executor_slug: str,
    expected_self_cal_sha256: str,
) -> tuple[bool, str | None]:
    spec = get_executor_spec(expected_executor_slug)
    arm_spec = validate_arm(expected_arm)
    expected_mml = int(spec["max_model_len"])
    expected_served = str(spec["served_model_name"])
    uses_jev = bool(arm_spec["uses_jev"])

    if str(rec.get("env") or "") != "bfcl":
        return False, f"env mismatch: {rec.get('env')!r} != 'bfcl'"
    if str(rec.get("slot_id") or "") != expected_slot_id:
        return False, f"slot_id mismatch: {rec.get('slot_id')!r} != {expected_slot_id!r}"
    if str(rec.get("arm") or "") != expected_arm:
        return False, f"arm mismatch: {rec.get('arm')!r} != {expected_arm!r}"
    if str(rec.get("executor_slug") or "") != expected_executor_slug:
        return False, f"executor_slug mismatch: {rec.get('executor_slug')!r} != {expected_executor_slug!r}"
    if str(rec.get("served_model_name") or "") != expected_served:
        return False, f"served_model_name mismatch: {rec.get('served_model_name')!r} != {expected_served!r}"
    if rec.get("max_model_len") != expected_mml or isinstance(rec.get("max_model_len"), bool):
        return False, f"max_model_len mismatch: {rec.get('max_model_len')!r} != {expected_mml}"
    if rec.get("observed_server_max_model_len") != expected_mml or isinstance(
        rec.get("observed_server_max_model_len"), bool
    ):
        return (
            False,
            f"observed_server_max_model_len mismatch: {rec.get('observed_server_max_model_len')!r} != {expected_mml}",
        )
    if rec.get("enable_thinking") is not False:
        return False, f"enable_thinking must be False, got {rec.get('enable_thinking')!r}"
    if not isinstance(rec.get("task_success"), bool) or not isinstance(rec.get("scored"), bool):
        return False, "task_success and scored must be booleans"
    if rec.get("status") != "ok" and (rec.get("task_success") is True or rec.get("scored") is True):
        return False, f"non-ok slot (status={rec.get('status')!r}) cannot have task_success=True or scored=True"

    # Verify Stage-1 action judge metadata
    exp_act_slug = FROZEN_JEV_SLUG if arm_spec["action_judge_kind"] == "jev" else expected_executor_slug
    exp_act_fam = FROZEN_JEV_FAMILY if arm_spec["action_judge_kind"] == "jev" else FROZEN_M1A_FAMILY
    exp_act_sha = T043_JEV_CALIBRATION_SHA256 if arm_spec["action_judge_kind"] == "jev" else expected_self_cal_sha256
    if str(rec.get("action_judge_slug") or "") != exp_act_slug:
        return False, f"action_judge_slug mismatch: {rec.get('action_judge_slug')!r} != {exp_act_slug!r}"
    if str(rec.get("action_judge_family") or "") != exp_act_fam:
        return False, f"action_judge_family mismatch: {rec.get('action_judge_family')!r} != {exp_act_fam!r}"
    if str(rec.get("action_calibration_sha256") or "") != exp_act_sha:
        return False, f"action_calibration_sha256 mismatch: {rec.get('action_calibration_sha256')!r} != {exp_act_sha!r}"

    # Verify Stage-3 MT-Judge metadata
    exp_mt_slug = FROZEN_JEV_SLUG if arm_spec["mt_judge_kind"] == "jev" else expected_executor_slug
    exp_mt_fam = FROZEN_JEV_FAMILY if arm_spec["mt_judge_kind"] == "jev" else FROZEN_M1A_FAMILY
    exp_mt_sha = T043_JEV_CALIBRATION_SHA256 if arm_spec["mt_judge_kind"] == "jev" else expected_self_cal_sha256
    if str(rec.get("mt_judge_slug") or "") != exp_mt_slug:
        return False, f"mt_judge_slug mismatch: {rec.get('mt_judge_slug')!r} != {exp_mt_slug!r}"
    if str(rec.get("mt_judge_family") or "") != exp_mt_fam:
        return False, f"mt_judge_family mismatch: {rec.get('mt_judge_family')!r} != {exp_mt_fam!r}"
    if str(rec.get("mt_calibration_sha256") or "") != exp_mt_sha:
        return False, f"mt_calibration_sha256 mismatch: {rec.get('mt_calibration_sha256')!r} != {exp_mt_sha!r}"

    cost_v = rec.get("external_api_cost_usd")
    if isinstance(cost_v, bool) or not isinstance(cost_v, (int, float)) or not math.isfinite(float(cost_v)) or float(cost_v) < 0.0:
        return False, f"external_api_cost_usd invalid: {cost_v!r}"

    for cnt_key in (
        "steps",
        "interventions",
        "judge_calls_total",
        "action_judge_calls_total",
        "action_judge_jev_http_calls_total",
        "mt_judge_calls_total",
        "mt_judge_jev_http_calls_total",
        "sandbox_probes_total",
    ):
        if cnt_key not in rec or not _is_strict_nonneg_int(rec[cnt_key]):
            return False, f"{cnt_key} must be non-negative int, got {rec.get(cnt_key)!r}"

    # Strict Clean-MT-NoSandbox invariant: zero 1-step cloned sandbox probes across ALL arms
    if int(rec["sandbox_probes_total"]) != 0:
        return False, f"NOSANDBOX_INVARIANT_BREACH: sandbox_probes_total={rec['sandbox_probes_total']} != 0"
    if isinstance(rec.get("step_traces"), list) and any(
        isinstance(st, Mapping) and bool(st.get("sandbox_probes")) for st in rec["step_traces"]
    ):
        return False, "NOSANDBOX_INVARIANT_BREACH: step_traces contains non-empty sandbox_probes"

    if arm_spec["action_judge_kind"] == "self" and int(rec["action_judge_jev_http_calls_total"]) != 0:
        return False, f"{expected_arm} must have 0 Exam I Jev calls, got {rec['action_judge_jev_http_calls_total']}"
    if arm_spec["mt_judge_kind"] == "self" and int(rec["mt_judge_jev_http_calls_total"]) != 0:
        return False, f"{expected_arm} must have 0 MT-Judge Jev calls, got {rec['mt_judge_jev_http_calls_total']}"

    expected_lsid = build_ledger_slot_id(expected_executor_slug, expected_arm, expected_slot_id)
    if str(rec.get("ledger_slot_id") or "") != expected_lsid:
        return False, f"ledger_slot_id mismatch: {rec.get('ledger_slot_id')!r} != {expected_lsid!r}"

    acct = rec.get("jev_accounting")
    if not isinstance(acct, Mapping):
        return False, f"jev_accounting must be mapping, got {acct!r}"

    raw_ext_str = rec.get("external_api_cost_usd_str")
    if not isinstance(raw_ext_str, str) or not raw_ext_str.strip():
        return False, f"external_api_cost_usd_str must be non-empty string, got {raw_ext_str!r}"
    ext_str = raw_ext_str.strip()
    if Decimal(f"{float(cost_v):.8f}") != Decimal(ext_str):
        return False, f"external_api_cost_usd ({cost_v!r}) != external_api_cost_usd_str ({ext_str!r})"
    acct_str = str(acct.get("cost_usd_str") or f"{float(acct.get('cost_usd') or 0.0):.8f}")
    if Decimal(ext_str) != Decimal(acct_str):
        return False, f"external_api_cost_usd_str ({ext_str}) != jev_accounting.cost_usd_str ({acct_str})"

    if not uses_jev:
        if Decimal(ext_str) != Decimal("0"):
            return False, f"{expected_arm} must have $0.00000000 Jev cost, got {ext_str}"
        if int(acct.get("ok_calls") or 0) != 0 or int(acct.get("lifetime_unknown_holds") or 0) != 0:
            return False, f"{expected_arm} must have zero WAL calls/holds, got {acct!r}"
        if rec.get("status") == "ok" and rec.get("scored") is not True:
            return False, "status='ok' slot must have scored=True"
        if rec.get("status") == "ok" and int(rec["steps"]) < 1:
            return False, "ok slot must have >=1 step"
        return True, None

    u_life = int(acct.get("lifetime_unknown_holds") or 0)
    if u_life > 0 and rec.get("status") != "unknown_hold":
        return False, f"Slot with lifetime_unknown_holds={u_life} must have status='unknown_hold', got {rec.get('status')!r}"
    if rec.get("status") == "unknown_hold" and u_life < 1:
        return False, f"unknown_hold slot must record >=1 lifetime_unknown_holds, got {acct!r}"

    j_life = int(acct.get("lifetime_judge_errors") or acct.get("judge_errors") or 0)
    if j_life > 0 and rec.get("status") == "ok":
        return False, f"Slot with lifetime_judge_errors={j_life} cannot have status='ok'"

    if rec.get("status") == "ok" and rec.get("scored") is not True:
        return False, "status='ok' slot must have scored=True"

    if not _is_strict_nonneg_int(acct.get("attempt_start_ledger_line")) or not _is_strict_nonneg_int(
        acct.get("attempt_end_ledger_line")
    ):
        return False, f"attempt_start_ledger_line and attempt_end_ledger_line must be non-negative ints, got {acct!r}"
    if int(acct["attempt_end_ledger_line"]) < int(acct["attempt_start_ledger_line"]):
        return False, (
            f"attempt_end_ledger_line ({acct['attempt_end_ledger_line']}) < "
            f"attempt_start_ledger_line ({acct['attempt_start_ledger_line']})"
        )

    tok = rec.get("tokens")
    if isinstance(tok, Mapping):
        if int(tok.get("jev_input_tokens") or 0) != int(acct.get("input_tokens") or 0):
            return False, "tokens.jev_input_tokens != jev_accounting.input_tokens"
        if int(tok.get("jev_output_tokens") or 0) != int(acct.get("output_tokens") or 0):
            return False, "tokens.jev_output_tokens != jev_accounting.output_tokens"

    if rec.get("status") == "ok":
        if int(rec["steps"]) < 1:
            return False, f"ok slot must have >=1 step, got {rec['steps']}"
        total_jev_http = int(rec["action_judge_jev_http_calls_total"]) + int(rec["mt_judge_jev_http_calls_total"])
        if arm_spec["action_judge_kind"] == "jev" and int(rec["action_judge_jev_http_calls_total"]) < 1:
            return False, f"{expected_arm} ok slot must have >=1 action_judge_jev_http_calls"
        if int(acct.get("ok_calls") or 0) != total_jev_http:
            return False, f"ok_calls ({acct.get('ok_calls')}) != total Jev HTTP calls ({total_jev_http})"

    return True, None
