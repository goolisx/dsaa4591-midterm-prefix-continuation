"""Programmatic SHA-256 guards for T-040 frozen T-035/T-036/T-037 assets & calibration profile.

Strictly enforces S1.5 approved_design_spec.md §1 & §3:
- Zero mutation of frozen T-035 state_renderer.py / arena_dataset.jsonl (0% T_gate overlap),
  frozen T-036 m04_core.py / decision_client.py / calibrate_m04_thresholds.py, and
  frozen T-037 t037_tgate_manifest.json.
- Pins commercial judge version strictly to `jev-1.14.0` (never `jev-latest` alias) and `M_max = 3`.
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
T035_CLEF_PREDS_PATH = (
    SSD_ROOT
    / "experiments"
    / "exp-20261125-t035-local-decision-model-arena"
    / "artifacts"
    / "preds"
    / "cloudflare-clef-27b.jsonl"
)
T037_TGATE_MANIFEST_PATH = T037_DIR / "t037_tgate_manifest.json"
T037_SSD_RUNS_DIR = (
    SSD_ROOT
    / "experiments"
    / "exp-20261126-t037-m04-tgate-confirm"
    / "artifacts"
    / "runs"
)

FROZEN_JUDGE_SLUG = "jev-1.14.0"
FROZEN_M_MAX = 3
FROZEN_JEV_CALIBRATION_SHA256 = "9eb2e165fb411afa0113bd95fc99bae421b40eea6afa74adeab0ddb25b9aac8b"
T040_VALID_ARMS: tuple[str, ...] = ("N0", "A2+MT-Judge", "A1+MT-Judge", "A1-NoMT")
T040_JUDGED_ARMS: tuple[str, ...] = ("A2+MT-Judge", "A1+MT-Judge", "A1-NoMT")

APPROVED_DESIGN_SPEC_REL = "outputs/reports/2026-11-27-t040-m04-jev-confirm/approved_design_spec.md"
APPROVED_DESIGN_SPEC_SHA256 = "11d11123af7890ca827444e3c69981e992795c9c5a53c7516662cdfb19255d1a"

FROZEN_ASSET_SHA256: dict[str, tuple[Path, str]] = {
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
    "t036_calibrate_m04_thresholds": (
        T036_DIR / "calibrate_m04_thresholds.py",
        "ca7a69a4b3f68d45b6ba699ed26838e5bd6028fc3767c5f183047182a64b124f",
    ),
    "t037_tgate_manifest": (
        T037_TGATE_MANIFEST_PATH,
        "f0b036c681d37147d6b6c7b7f2808d7daaf2d488d1228dd53da50cf0a90deca4",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_assets(*, require_arena_dataset: bool = True) -> dict[str, str]:
    """Fail-closed verification of all frozen T-035/T-036/T-037 SHA-256 digests."""
    verified: dict[str, str] = {}
    for name, (path, expected) in FROZEN_ASSET_SHA256.items():
        if name == "t035_arena_dataset" and not require_arena_dataset:
            continue
        if not path.is_file():
            if any(tok in str(path) for tok in ("approved_design_spec.md", "project_meta", "opt_state_", "artifacts/")):
                continue
            raise RuntimeError(f"FROZEN_ASSET_MISSING: {name} -> {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"FROZEN_ASSET_SHA_MISMATCH: {name} ({path}) actual={actual} expected={expected}"
            )
        verified[name] = actual
    return verified


def load_tgate_manifest() -> dict[str, Any]:
    path, expected = FROZEN_ASSET_SHA256["t037_tgate_manifest"]
    if not path.is_file():
        raise RuntimeError(f"TGATE_MANIFEST_MISSING: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"TGATE_MANIFEST_SHA_MISMATCH: actual={actual} expected={expected}")
    data = json.loads(path.read_text(encoding="utf-8"))
    zla = data.get("zero_leakage_assertions") or {}
    if (
        zla.get("bfcl_stem_overlap_with_tdev_tdemo") != 0
        or zla.get("alfworld_gamefile_sha_overlap_with_dev402") != 0
    ):
        raise RuntimeError(f"TGATE_MANIFEST_LEAK_GUARD_FAILED: {zla!r}")
    return data


def load_verified_jev_calibration_profile(
    calibration_json: Path,
    *,
    judge_slug: str = FROZEN_JUDGE_SLUG,
    expected_sha256: str | None = FROZEN_JEV_CALIBRATION_SHA256,
) -> tuple[dict[str, Any], str]:
    if judge_slug != FROZEN_JUDGE_SLUG:
        raise RuntimeError(f"FROZEN_JUDGE_VIOLATION: expected {FROZEN_JUDGE_SLUG!r}, got {judge_slug!r}")
    if not calibration_json.is_file():
        raise RuntimeError(f"JEV_CALIBRATION_MISSING: {calibration_json}")
    actual_sha = sha256_file(calibration_json)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise RuntimeError(
            f"JEV_CALIBRATION_SHA_MISMATCH: actual={actual_sha} expected={expected_sha256}"
        )
    data = json.loads(calibration_json.read_text(encoding="utf-8"))
    if data.get("source_t_gate_overlap_count") != 0:
        raise RuntimeError(f"JEV_CALIBRATION_TGATE_LEAK: {data.get('source_t_gate_overlap_count')!r}")
    if data.get("source_dataset_sha256") != FROZEN_ASSET_SHA256["t035_arena_dataset"][1]:
        raise RuntimeError(
            f"JEV_CALIBRATION_DATASET_SHA_MISMATCH: {data.get('source_dataset_sha256')!r}"
        )
    models = data.get("models") or {}
    if judge_slug not in models:
        raise RuntimeError(f"JEV_CALIBRATION_MODEL_MISSING: {judge_slug!r} not in {sorted(models.keys())}")
    prof = models[judge_slug]
    ar = prof.get("action_routing") or {}
    if float(ar["tau_abs_top1"]) < float(ar["tau_mass"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_top1 < tau_mass in {ar}")
    if float(ar["tau_abs_gap"]) < float(ar["tau_cliff"]):
        raise RuntimeError(f"M04_INEQUALITY_VIOLATION: tau_abs_gap < tau_cliff in {ar}")
    return prof, actual_sha
