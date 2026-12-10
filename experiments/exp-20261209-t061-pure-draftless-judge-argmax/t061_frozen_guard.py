from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
MAIN_REPO_ROOT = WORKTREE_ROOT.parents[1] if WORKTREE_ROOT.parent.name == ".worktrees" else WORKTREE_ROOT
SPLIT_MANIFEST_PATH = MAIN_REPO_ROOT / "experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json"
EXP_ID = "exp-20261209-t061-pure-draftless-judge-argmax"
BRANCH_NAME = "exp/20261209-t061-pure-draftless-judge-argmax"
REPORT_REL = "outputs/reports/2026-12-09-t061-pure-draftless-judge-argmax"
REPORT_DIR = WORKTREE_ROOT / REPORT_REL
APPROVED_SPEC_REL = f"{REPORT_REL}/approved_design_spec.md"
APPROVED_SPEC_SHA256 = "4788cfcc544a9a94a4981fa00609ad8dbf2e48f6c7634f49e13a480913279767"
TGATE_MANIFEST_REL = "experiments/exp-20261126-t037-m04-tgate-confirm/t037_tgate_manifest.json"
TGATE_MANIFEST_SHA256 = "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4"
T037_TGATE_MANIFEST_PATH = WORKTREE_ROOT / TGATE_MANIFEST_REL
PRESCALE_5090_OPT_REL = f"experiments/{EXP_ID}/opt_state_t061_prescale_5090_bfcl600.json"
PRESCALE_5090_REC_REL = "project_meta/state/reviews/exp-20261209-t061-prescale-5090-bfcl600.review.json"
PRESCALE_COLAB_OPT_REL = f"experiments/{EXP_ID}/opt_state_t061_prescale_colab_bfcl600.json"
PRESCALE_COLAB_REC_REL = "project_meta/state/reviews/exp-20261209-t061-prescale-colab-bfcl600.review.json"
FROZEN_JEV_SLUG = "jev-1.14.0"
FROZEN_JEV_FAMILY = "typesafe_jev"
FROZEN_CLEF_SLUG = "cloudflare-clef-27b"
FROZEN_CLEF_FAMILY = "clef"
T043_JEV_CALIBRATION_SHA256 = "e5e118bf34966af65d0dcec8f1426a604fb8694f1264faa661cb045a972f353d"
T045_CLEF_CALIBRATION_SHA256 = "41a28ab8a3811dfbaa5b0eb55cb1db4976a89e79a0521616ca062eaddbd70c79"

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
    "approved_design_spec": (WORKTREE_ROOT / APPROVED_SPEC_REL, APPROVED_SPEC_SHA256),
    "M04_V2_PROGRESSIVE_PROTOCOL_SPEC": (
        WORKTREE_ROOT / "project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md",
        "93ddd04f85d5df066ee1ea4198edec69b9536a46cd4eceddf6204d0e70f5e506",
    ),
    "state_renderer": (
        WORKTREE_ROOT / "experiments/exp-20261125-t035-local-decision-model-arena/state_renderer.py",
        "7f3824dc57d695ae13b99e14a344db43094539c27e1f7cf0a468bf26e1241f08",
    ),
    "m04_core": (
        WORKTREE_ROOT / "experiments/exp-20261125-t036-m04-online-harness/m04_core.py",
        "e779479a3d7cd0e748846816d45dffd2c4b7f677c11afd5bf9cb8a56c2e61d49",
    ),
    "decision_client": (
        WORKTREE_ROOT / "experiments/exp-20261125-t036-m04-online-harness/decision_client.py",
        "940ca7154b41fa225630e02a9c830aea439fb7feae0df68d8d15da949699a882",
    ),
    "calibrate_m04_thresholds": (
        WORKTREE_ROOT / "experiments/exp-20261125-t036-m04-online-harness/calibrate_m04_thresholds.py",
        "ca7a69a4b3f68d45b6ba699ed26838e5bd6028fc3767c5f183047182a64b124f",
    ),
    "t037_tgate_manifest": (
        WORKTREE_ROOT / TGATE_MANIFEST_REL,
        TGATE_MANIFEST_SHA256,
    ),
    "typesafe_jev_client": (
        WORKTREE_ROOT / "experiments/exp-20261127-t040-m04-jev-confirm/typesafe_jev_client.py",
        "eb3428b033f91d261bc3023d982c5a21f2fdbb3a01254d877b0a8b080274b5d9",
    ),
    "m04_v2_renderer": (
        WORKTREE_ROOT / "experiments/exp-20261128-t043-thinking-anchor-and-progressive-m04/m04_v2_renderer.py",
        "33dd55ba2c3d27e0b9ad7842d7b0f683eb3d876882c5d18d2b44e4a69d0dc8b1",
    ),
    "vllm_t043_client": (
        WORKTREE_ROOT / "experiments/exp-20261128-t043-thinking-anchor-and-progressive-m04/vllm_t043_client.py",
        "e694bdf78f7f7fd8af002c5b9d46dd81b246af69d863cb97bf738f2705d79f3c",
    ),
    "t043_jev_calibrated_profile": (
        WORKTREE_ROOT / "experiments/exp-20261128-t043-thinking-anchor-and-progressive-m04/t043_jev_calibrated_profile.json",
        T043_JEV_CALIBRATION_SHA256,
    ),
    "t045_clef27b_calibrated_profile": (
        WORKTREE_ROOT / "experiments/exp-20261128-t045-m04v2-clean-clef27b/t045_clef27b_calibrated_profile.json",
        T045_CLEF_CALIBRATION_SHA256,
    ),
    "t045_clef_client": (
        WORKTREE_ROOT / "experiments/exp-20261128-t045-m04v2-clean-clef27b/t045_clef_client.py",
        "64de7204a02c96a96fc2a819d5542339921f5d16f87244d0e4caf6e881f25d16",
    ),
    "analyze_t054_clean_track_b": (
        WORKTREE_ROOT / "outputs/reports/2026-12-02-t054-clean-track-b-bfcl/analyze_t054_clean_track_b.py",
        "26e80f12988c38384c78ab5a443b6c6d34f782c812701d04e87f3a1747badb4a",
    ),
    "analyze_t055_multiscale_clean_track_b": (
        WORKTREE_ROOT / "outputs/reports/2026-12-03-t055-multiscale-clean-track-b/analyze_t055_multiscale_clean_track_b.py",
        "c9b781a21149769dc55f41140e7102d318cfff72cf7e925429e89ff7c968c013",
    ),
    "t057_component_ablation_summary": (
        WORKTREE_ROOT / "outputs/reports/2026-12-04-t057-m04v23-component-ablation/t057_component_ablation_summary.json",
        "610c98be47acc4a295199b5a9e05f427c464e91df55d8a8dcbf1c0eb288705fe",
    ),
    "analyze_t059_unified_reconciliation": (
        WORKTREE_ROOT / "outputs/reports/2026-12-06-t059-unified-theory-empirics-reconciliation/analyze_t059_unified_reconciliation.py",
        "c1c9598dc8613e746366ae1f2a1ed3c8aadf8cc21bdc33c607792227013fef72",
    ),
    "t059_unified_reconciliation_summary": (
        WORKTREE_ROOT / "outputs/reports/2026-12-06-t059-unified-theory-empirics-reconciliation/t059_unified_reconciliation_summary.json",
        "9faf2390d89df4e1db6a7e65cb13f09c19571276052d17c57213035ec0714f63",
    ),
}

EXECUTOR_4B_SPEC: dict[str, Any] = {
    "executor_slug": "qwen3.5-4b",
    "hf_repo_id": "Qwen/Qwen3.5-4B",
    "served_model_name": "Qwen/Qwen3.5-4B",
    "remote_model_dir": "./models/Qwen3.5-4B",
    "vllm_dtype": "bfloat16",
    "tp_size": 1,
    "replicas_per_host": 2,
    "tunnels_per_replica": 2,
    "max_model_len": 196608,
    "max_num_seqs": 16,
    "pilot_concurrency_5090": 6,
    "tgate_concurrency_5090": 12,
}

VLLM_4B_SERVE_FLAGS: tuple[str, ...] = (
    "--served-model-name", "Qwen/Qwen3.5-4B",
    "--dtype", "bfloat16",
    "--tensor-parallel-size", "1",
    "--max-model-len", "196608",
    "--language-model-only",
    "--gpu-memory-utilization", "0.90",
    "--max-num-batched-tokens", "8192",
    "--max-num-seqs", "16",
    "--enable-chunked-prefill",
    "--enable-prefix-caching",
    "--mamba-cache-mode", "align",
    "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen3_coder",
    "--reasoning-parser", "qwen3",
    "--generation-config", "vllm",
    "--seed", "0",
)

T061_ARM_SPECS: dict[str, dict[str, str]] = {
    "Jev-Pure-Draftless-Top1": {
        "arm": "Jev-Pure-Draftless-Top1",
        "lane": "5090",
        "variant": "Pure-Draftless-Top1",
        "judge_kind": "jev",
    },
    "Clef-Pure-Draftless-Top1": {
        "arm": "Clef-Pure-Draftless-Top1",
        "lane": "colab",
        "variant": "Pure-Draftless-Top1",
        "judge_kind": "clef",
    },
}

LANE_A_ARMS: tuple[str, ...] = ("Jev-Pure-Draftless-Top1",)
LANE_B_ARMS: tuple[str, ...] = ("Clef-Pure-Draftless-Top1",)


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


def validate_arm(arm: str) -> dict[str, str]:
    if arm not in T061_ARM_SPECS:
        raise ValueError(f"Unsupported T-061 arm {arm!r}")
    return dict(T061_ARM_SPECS[arm])


get_arm_spec = validate_arm


def build_ledger_slot_id(arm: str, slot_id: str) -> str:
    validate_arm(arm)
    if not slot_id:
        raise ValueError("slot_id must be non-empty")
    return f"qwen3.5-4b::{arm}::{slot_id}"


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


def _load_profile(asset: str, slug: str) -> tuple[dict[str, Any], str]:
    path, expected = FROZEN_ASSET_SHA256[asset]
    sha = sha256_file(path)
    if sha != expected:
        raise RuntimeError(f"CALIBRATION_SHA256_MISMATCH: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data["models"][slug]), sha


def load_verified_t043_jev_profile() -> tuple[dict[str, Any], str]:
    return _load_profile("t043_jev_calibrated_profile", FROZEN_JEV_SLUG)


def load_verified_t045_clef_profile() -> tuple[dict[str, Any], str]:
    return _load_profile("t045_clef27b_calibrated_profile", FROZEN_CLEF_SLUG)


def is_vllm_context_overflow_msg(msg: str) -> bool:
    return ("HTTP 400" in msg or "HTTP_400" in msg) and (
        "maximum context length is" in msg
        or '"param":"input_tokens"' in msg
        or '"param": "input_tokens"' in msg
    )


def is_terminal_model_contract_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "ProbeStop":
        return True
    return is_vllm_context_overflow_msg(str(exc))


def is_synchronous_zero_charge_402_event(rec: Mapping[str, Any]) -> bool:
    """Return True iff a WAL record is an explicit synchronous zero-charge HTTP 402 billing refusal."""
    return (
        str(rec.get("event") or "") == "judge_error"
        and int(rec.get("http_status") or 0) == 402
        and rec.get("usage_available") is not True
    )


def is_billing_402_halt_record(rec: Mapping[str, Any], live_lifetime_jerr: int) -> bool:
    err_str = str(rec.get("error") or "")
    return (
        int(live_lifetime_jerr) == 0
        and str(rec.get("status") or "") in ("judge_error", "error")
        and ("HTTP_402" in err_str or "refused_402_billing" in err_str)
        and str(rec.get("judge_kind") or "") == "jev"
    )
