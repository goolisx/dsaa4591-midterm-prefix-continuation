"""Cryptographic SHA-256 frozen-asset guard and T_gate manifest loader for T-037.

Guarantees 100% zero algorithmic, prompt, menu, adapter, or calibration drift between
T-036 (T_dev) and T-037 (T_gate), and unconditionally blocks the frozen ToolSandbox
`unknown_hold` pack `s0__search_message_with_recency_latest_alt`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
TGATE_MANIFEST_PATH = EXP_DIR / "t037_tgate_manifest.json"

FROZEN_T036_SHA256: dict[str, str] = {
    "m04_core.py": "e779479a3d7cd0e748846816d45dffd2c4b7f677c11afd5bf9cb8a56c2e61d49",
    "calibrated_routing_profiles.json": "387e77e7a462a11a15949620eb16533f545826524eba2f85453c1203d321c38f",
    "decision_client.py": "940ca7154b41fa225630e02a9c830aea439fb7feae0df68d8d15da949699a882",
}

FROZEN_TGATE_MANIFEST_SHA256 = "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4"

FORBIDDEN_UNKNOWN_HOLD_PACKS: frozenset[str] = frozenset(
    {"s0__search_message_with_recency_latest_alt"}
)

T037_VALID_ARMS: tuple[str, ...] = ("N0", "A2+MT-Judge", "A1+MT-Judge", "A1-NoMT")
FROZEN_JUDGE_SLUG = "cloudflare-clef-27b"
FROZEN_M_MAX = 3


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_t036_assets(t036_dir: Path = T036_DIR) -> dict[str, str]:
    """Verify exact SHA-256 of frozen T-036 core, calibration, and native client modules."""
    verified: dict[str, str] = {}
    for fname, expected in FROZEN_T036_SHA256.items():
        p = t036_dir / fname
        if not p.is_file():
            raise RuntimeError(f"FROZEN_ASSET_MISSING: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(
                f"FROZEN_ASSET_DRIFT: {fname} expected={expected} actual={actual}"
            )
        verified[fname] = actual
    return verified


def load_verified_calibration_profile(
    calibration_json: Path,
    judge_slug: str = FROZEN_JUDGE_SLUG,
) -> tuple[dict[str, Any], str]:
    """Read exact calibration bytes once, verify SHA-256 against frozen digest, and return (profile, sha256)."""
    if not calibration_json.is_file():
        raise RuntimeError(f"FROZEN_CALIBRATION_MISSING: {calibration_json}")
    raw = calibration_json.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = FROZEN_T036_SHA256["calibrated_routing_profiles.json"]
    if actual != expected:
        raise RuntimeError(
            f"FROZEN_CALIBRATION_DRIFT: path={calibration_json} expected={expected} actual={actual}"
        )
    cal_all = json.loads(raw.decode("utf-8"))
    if judge_slug not in (cal_all.get("models") or {}):
        raise RuntimeError(f"FROZEN_CALIBRATION_MISSING_MODEL: {judge_slug}")
    return dict(cal_all["models"][judge_slug]), actual


def load_tgate_manifest(
    manifest_path: Path = TGATE_MANIFEST_PATH,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise RuntimeError(f"TGATE_MANIFEST_MISSING: {manifest_path}")
    raw = manifest_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if verify_sha256 and actual != FROZEN_TGATE_MANIFEST_SHA256:
        raise RuntimeError(
            f"TGATE_MANIFEST_DRIFT: path={manifest_path} expected={FROZEN_TGATE_MANIFEST_SHA256} actual={actual}"
        )
    data = json.loads(raw.decode("utf-8"))
    if data.get("schema_version") != "t037-tgate-manifest-v1":
        raise RuntimeError(f"UNEXPECTED_TGATE_MANIFEST_SCHEMA: {data.get('schema_version')!r}")
    ts_ids = {s["slot_id"] for s in data["environments"]["toolsandbox"]["slots"]}
    bad = ts_ids & FORBIDDEN_UNKNOWN_HOLD_PACKS
    if bad:
        raise RuntimeError(f"UNKNOWN_HOLD_LEAK_BLOCKED: {sorted(bad)}")
    return data
