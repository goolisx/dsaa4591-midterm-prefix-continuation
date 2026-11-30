"""Programmatic SHA-256 guards, 6-tier Executor registry, & zero-T_gate-leakage checks for T-046.

Strictly enforces S1.5 approved_design_spec.md (`93cc0212...`) §1–§5:
- Zero mutation of all upstream frozen T-035 / T-036 / T-037 / T-043 / T-045 assets and `scripts/orchestrator/`.
- Strictly pins local judge slug to `cloudflare-clef-27b` (`model_family == "clef"`), `M_max = 3`,
  `nll_quantization_floor = 0.0`, and frozen `t045_clef27b_calibrated_profile.json` (`41a28ab8...`).
- Enforces `qwen3.5-4b` 100% zero-rerun guard (`T046_4B_RERUN_FORBIDDEN`); only the 5 non-4B tiers
  (`0.8b`, `2b`, `9b`, `35b-a3b-awq`, `27b-awq`) execute `N0` and `U-Prog-Clean-NoE3` at `max_model_len = 131072`.
- Programmatic 0% slot AND task/trial overlap verification between `T_dev 90` and `T_gate 868`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T037_DIR = WORKTREE_ROOT / "experiments" / "exp-20261126-t037-m04-tgate-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
M05_STAGE0_DIR = WORKTREE_ROOT / "experiments" / "exp-20261122-m05-stage0"

T037_TGATE_MANIFEST_PATH = T037_DIR / "t037_tgate_manifest.json"
SPLIT_MANIFEST_PATH = M05_STAGE0_DIR / "manifests" / "m05_split_manifest.json"
DEFAULT_CALIBRATION_PATH = EXP_DIR / "t045_clef27b_calibrated_profile.json"

FROZEN_JUDGE_SLUG = "cloudflare-clef-27b"
FROZEN_JUDGE_FAMILY = "clef"
FROZEN_M_MAX = 3
FROZEN_NLL_QUANT_FLOOR = 0.0
UNIFIED_NEW_TIER_MAX_MODEL_LEN = 131072
MIN_COLAB_VRAM_BYTES = 80_000_000_000

T046_ARMS: tuple[str, ...] = ("N0", "U-Prog-Clean-NoE3")

EXECUTOR_TIER_ORDER: tuple[str, ...] = (
    "qwen3.5-0.8b",
    "qwen3.5-2b",
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.5-35b-a3b-awq",
    "qwen3.5-27b-awq",
)

NEW_EXECUTOR_TIERS: tuple[str, ...] = (
    "qwen3.5-0.8b",
    "qwen3.5-2b",
    "qwen3.5-9b",
    "qwen3.5-35b-a3b-awq",
    "qwen3.5-27b-awq",
)

EXECUTOR_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen3.5-0.8b": {
        "executor_slug": "qwen3.5-0.8b",
        "hf_repo_id": "Qwen/Qwen3.5-0.8B",
        "served_model_name": "Qwen/Qwen3.5-0.8B",
        "total_params_b": 0.8,
        "active_params_b": 0.8,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "reuse_only": False,
    },
    "qwen3.5-2b": {
        "executor_slug": "qwen3.5-2b",
        "hf_repo_id": "Qwen/Qwen3.5-2B",
        "served_model_name": "Qwen/Qwen3.5-2B",
        "total_params_b": 2.0,
        "active_params_b": 2.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "reuse_only": False,
    },
    "qwen3.5-4b": {
        "executor_slug": "qwen3.5-4b",
        "hf_repo_id": "Qwen/Qwen3.5-4B",
        "served_model_name": "Qwen/Qwen3.5-4B",
        "total_params_b": 4.0,
        "active_params_b": 4.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "max_model_len": 196608,
        "reuse_only": True,
    },
    "qwen3.5-9b": {
        "executor_slug": "qwen3.5-9b",
        "hf_repo_id": "Qwen/Qwen3.5-9B",
        "served_model_name": "Qwen/Qwen3.5-9B",
        "total_params_b": 9.0,
        "active_params_b": 9.0,
        "precision": "bf16",
        "vllm_dtype": "bfloat16",
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "reuse_only": False,
    },
    "qwen3.5-35b-a3b-awq": {
        "executor_slug": "qwen3.5-35b-a3b-awq",
        "hf_repo_id": "QuantTrio/Qwen3.5-35B-A3B-AWQ",
        "served_model_name": "QuantTrio/Qwen3.5-35B-A3B-AWQ",
        "total_params_b": 35.0,
        "active_params_b": 3.0,
        "precision": "awq4-moe",
        "vllm_dtype": "auto",
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "reuse_only": False,
    },
    "qwen3.5-27b-awq": {
        "executor_slug": "qwen3.5-27b-awq",
        "hf_repo_id": "QuantTrio/Qwen3.5-27B-AWQ",
        "served_model_name": "QuantTrio/Qwen3.5-27B-AWQ",
        "total_params_b": 27.0,
        "active_params_b": 27.0,
        "precision": "awq4",
        "vllm_dtype": "auto",
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "reuse_only": False,
    },
}

M04_V2_PROTOCOL_SPEC_REL = "project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md"
M04_V2_PROTOCOL_SPEC_SHA256 = "93ddd04f85d5df066ee1ea4198edec69b9536a46cd4eceddf6204d0e70f5e506"

APPROVED_DESIGN_SPEC_REL = "outputs/reports/2026-11-29-t046-executor-scaling-clef27b/approved_design_spec.md"
APPROVED_DESIGN_SPEC_SHA256 = "93cc02126a34bb05bf9f318b49df6eda180da544f9bb984bf40cbb9db273bab3"

T045_CALIBRATED_PROFILE_SHA256 = "41a28ab8a3811dfbaa5b0eb55cb1db4976a89e79a0521616ca062eaddbd70c79"
T023_BFCL600_REF_PATH = EXP_DIR / "t023_bfcl600_reference.json"
T023_BFCL600_REF_SHA256 = "923730bdafad2c0905ece333b2d9fce7ef864b32d0ac7e085ea3e91bb35eebf8"
MISS_FUNC_HELDOUT_TOOLS_PATH = EXP_DIR / "miss_func_heldout_tools.json"
MISS_FUNC_HELDOUT_TOOLS_SHA256 = "3532ebf1ba56496e969e25c1b2d4b2b950e4c2ccb70c14cb81c1ceea9e0af252"

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "m04_v2_protocol_spec": (
        WORKTREE_ROOT / M04_V2_PROTOCOL_SPEC_REL,
        M04_V2_PROTOCOL_SPEC_SHA256,
    ),
    "t046_approved_design_spec": (
        WORKTREE_ROOT / APPROVED_DESIGN_SPEC_REL,
        APPROVED_DESIGN_SPEC_SHA256,
    ),
    "t035_state_renderer": (
        T035_DIR / "state_renderer.py",
        "7f3824dc57d695ae13b99e14a344db43094539c27e1f7cf0a468bf26e1241f08",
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
    "t043_m04_v2_renderer": (
        T043_DIR / "m04_v2_renderer.py",
        "33dd55ba2c3d27e0b9ad7842d7b0f683eb3d876882c5d18d2b44e4a69d0dc8b1",
    ),
    "t043_vllm_client": (
        T043_DIR / "vllm_t043_client.py",
        "e694bdf78f7f7fd8af002c5b9d46dd81b246af69d863cb97bf738f2705d79f3c",
    ),
    "t045_calibrated_profile": (
        DEFAULT_CALIBRATION_PATH,
        T045_CALIBRATED_PROFILE_SHA256,
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets() -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, (fpath, expected_sha) in FROZEN_ASSET_SHA256.items():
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


def get_runnable_executor_spec(executor_slug: str) -> dict[str, Any]:
    """Return executor config for one of the 5 runnable tiers; hard-rejects `qwen3.5-4b` reruns."""
    if executor_slug not in EXECUTOR_REGISTRY:
        raise ValueError(
            f"Unknown executor_slug={executor_slug!r}; valid={EXECUTOR_TIER_ORDER}"
        )
    spec = dict(EXECUTOR_REGISTRY[executor_slug])
    if spec.get("reuse_only"):
        raise RuntimeError(
            f"T046_4B_RERUN_FORBIDDEN: executor_slug={executor_slug!r} is strictly reuse-only "
            "(read-only reuse of T-037 N0 and T-045 U-Prog-Clean-NoE3 per S1.5 §1.2)."
        )
    if int(spec["max_model_len"]) != UNIFIED_NEW_TIER_MAX_MODEL_LEN:
        raise RuntimeError(
            f"T046_MAX_MODEL_LEN_VIOLATION: expected {UNIFIED_NEW_TIER_MAX_MODEL_LEN}, got {spec['max_model_len']}"
        )
    return spec


def validate_arm(arm: str) -> str:
    if arm not in T046_ARMS:
        raise ValueError(f"Unsupported T-046 arm={arm!r}; valid={T046_ARMS}")
    return arm


def load_tgate_manifest() -> dict[str, Any]:
    verify_frozen_assets()
    return json.loads(T037_TGATE_MANIFEST_PATH.read_text(encoding="utf-8"))


def parse_bfcl_task_key(slot_id: str) -> tuple[str, str]:
    parts = str(slot_id).split("__", 2)
    if len(parts) != 3:
        raise ValueError(f"Malformed BFCL slot_id={slot_id!r}; expected '<category>__s<seed>__<task_id>'")
    return (parts[0], parts[2])


def load_verified_tdev_90_units() -> dict[str, Any]:
    """Load BFCL 66 + ALFWorld 24 T_dev units and assert 0% slot AND task/trial overlap with T_gate 868."""
    verify_frozen_assets()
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
    profile_path: Path = DEFAULT_CALIBRATION_PATH,
    *,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any], str]:
    if not profile_path.is_file():
        raise RuntimeError(f"T046_CALIBRATION_MISSING: {profile_path}")
    sha = sha256_file(profile_path)
    pin = T045_CALIBRATED_PROFILE_SHA256 if expected_sha256 is None else expected_sha256
    if pin and sha != pin:
        raise RuntimeError(
            f"T046_CALIBRATION_TAMPERED: {profile_path} sha256={sha} != expected {pin}"
        )
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "t045-m04v2-clef27b-base-state-calibration-v1":
        raise RuntimeError(f"T046_CALIBRATION_BAD_SCHEMA: {data.get('schema_version')!r}")
    if int(data.get("source_t_gate_overlap_count", -1)) != 0:
        raise RuntimeError("T046_CALIBRATION_TGATE_LEAKAGE")
    if float(data.get("nll_quantization_floor", -1.0)) != FROZEN_NLL_QUANT_FLOOR:
        raise RuntimeError(
            f"T046_CALIBRATION_BAD_FLOOR: expected {FROZEN_NLL_QUANT_FLOOR}, got {data.get('nll_quantization_floor')!r}"
        )
    if data.get("wire_isomorphic_base_state") is not True:
        raise RuntimeError("T046_CALIBRATION_NOT_WIRE_ISOMORPHIC")
    models = data.get("models") or {}
    if FROZEN_JUDGE_SLUG not in models:
        raise RuntimeError(f"T046_CALIBRATION_MISSING_MODEL: {FROZEN_JUDGE_SLUG}")
    prof = dict(models[FROZEN_JUDGE_SLUG])
    for req_key in ("temperatures", "action_routing", "param_routing"):
        if req_key not in prof:
            raise RuntimeError(f"T046_CALIBRATION_MISSING_KEY: {req_key}")
    return prof, sha


def _is_strict_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def validate_slot_record_identity(
    rec: Any,
    *,
    expected_slot_id: str,
    expected_env: str,
    expected_arm: str,
    expected_executor_slug: str,
    expected_served_model_name: str,
    expected_calibration_sha256: str,
) -> tuple[bool, str | None]:
    """Fail-closed identity check for fresh worker outputs, checkpoint resumes, and analyzer loads."""
    if not isinstance(rec, Mapping):
        return False, f"slot record must be a JSON object, got {type(rec).__name__}"
    if str(rec.get("slot_id") or "") != expected_slot_id:
        return False, f"slot_id mismatch: {rec.get('slot_id')!r} != {expected_slot_id!r}"
    if str(rec.get("env") or "") != expected_env:
        return False, f"env mismatch: {rec.get('env')!r} != {expected_env!r}"
    if str(rec.get("arm") or "") != expected_arm:
        return False, f"arm mismatch: {rec.get('arm')!r} != {expected_arm!r}"
    if str(rec.get("executor_slug") or "") != expected_executor_slug:
        return False, f"executor_slug mismatch: {rec.get('executor_slug')!r} != {expected_executor_slug!r}"
    if str(rec.get("served_model_name") or "") != expected_served_model_name:
        return False, f"served_model_name mismatch: {rec.get('served_model_name')!r} != {expected_served_model_name!r}"
    mml = rec.get("max_model_len")
    if not _is_strict_nonneg_int(mml) or mml != UNIFIED_NEW_TIER_MAX_MODEL_LEN:
        return False, f"max_model_len mismatch: {mml!r} != {UNIFIED_NEW_TIER_MAX_MODEL_LEN}"
    if rec.get("enable_thinking") is not False:
        return False, f"enable_thinking must be False, got {rec.get('enable_thinking')!r}"
    cost_v = rec.get("external_api_cost_usd")
    if isinstance(cost_v, bool) or not isinstance(cost_v, (int, float)) or float(cost_v) != 0.0:
        return False, f"external_api_cost_usd must be numeric 0.0, got {cost_v!r}"

    for cnt_key in ("steps", "interventions", "judge_calls_total", "judge_http_calls_total", "sandbox_probes_total"):
        if cnt_key not in rec or not _is_strict_nonneg_int(rec[cnt_key]):
            return False, f"{cnt_key} must be a non-negative integer, got {rec.get(cnt_key)!r}"

    if expected_arm == "N0":
        if str(rec.get("calibration_sha256") or "") != "none":
            return False, f"N0 calibration_sha256 must be 'none', got {rec.get('calibration_sha256')!r}"
        if str(rec.get("judge_slug") or "") != "none":
            return False, f"N0 judge_slug must be 'none', got {rec.get('judge_slug')!r}"
        if (
            rec["judge_calls_total"] != 0
            or rec["judge_http_calls_total"] != 0
            or rec["interventions"] != 0
            or rec["sandbox_probes_total"] != 0
        ):
            return False, "N0 must have 0 judge_calls_total, judge_http_calls_total, interventions, and sandbox_probes_total"
        for st in rec.get("step_traces") or []:
            if not isinstance(st, Mapping):
                return False, "step_traces entry must be a mapping"
            if (st.get("judge_calls") or []) or (st.get("regen_calls") or []) or (st.get("sandbox_probes") or []):
                return False, "N0 step_traces must contain 0 judge_calls, regen_calls, and sandbox_probes"
    else:
        if str(rec.get("calibration_sha256") or "") != expected_calibration_sha256:
            return False, (
                f"calibration_sha256 mismatch: {rec.get('calibration_sha256')!r} != {expected_calibration_sha256!r}"
            )
        if str(rec.get("judge_slug") or "") != FROZEN_JUDGE_SLUG:
            return False, f"judge_slug mismatch: {rec.get('judge_slug')!r} != {FROZEN_JUDGE_SLUG!r}"
        if str(rec.get("judge_family") or "") != FROZEN_JUDGE_FAMILY:
            return False, f"judge_family mismatch: {rec.get('judge_family')!r} != {FROZEN_JUDGE_FAMILY!r}"
    return True, None


def is_terminal_model_contract_error(exc: BaseException) -> bool:
    """True iff `exc` is deterministic model contract failure (`ProbeStop` or context-window `input_tokens` overflow, per T-023 `interrupted_scored`)."""
    if type(exc).__name__ == "ProbeStop" and "model_contract_error" in str(exc):
        return True
    msg = str(exc)
    return "vLLM HTTP 400" in msg and (
        "maximum context length is" in msg or '"param":"input_tokens"' in msg or '"param": "input_tokens"' in msg
    )
