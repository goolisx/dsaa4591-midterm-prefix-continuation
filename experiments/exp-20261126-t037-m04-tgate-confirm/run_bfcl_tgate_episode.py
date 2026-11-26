#!/usr/bin/env python3
"""T-037 BFCL T_gate episode runner (zero logic duplication; delegates to frozen T-036 runner)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t037_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    T037_VALID_ARMS,
    load_tgate_manifest,
    load_verified_calibration_profile,
    verify_frozen_t036_assets,
)
import run_bfcl_episode as t036_bfcl  # type: ignore  # noqa: E402
from decision_client import LocalDecisionHTTPClient  # type: ignore  # noqa: E402
from vllm_executor_client import VLLMExecutorClient  # type: ignore  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one BFCL T_gate (or T_dev pilot/wire) slot under frozen T-036 M04")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--arm", required=True, choices=T037_VALID_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-slug", default=FROZEN_JUDGE_SLUG)
    ap.add_argument("--calibration-json", type=Path, default=T036_DIR / "calibrated_routing_profiles.json")
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tdev", action="store_true", help="Authorize T_dev slot ONLY for S2.5 wire_dump or S4 pilot")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    verify_frozen_t036_assets()
    if args.m_max != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    if args.arm != "N0" and args.judge_slug != FROZEN_JUDGE_SLUG:
        raise RuntimeError(f"FROZEN_JUDGE_VIOLATION: expected {FROZEN_JUDGE_SLUG}, got {args.judge_slug}")

    if args.allow_tdev:
        allowed_slots = t036_bfcl._load_allowed_bfcl_tdev_slots()
    else:
        m = load_tgate_manifest()
        allowed_slots = {s["slot_id"] for s in m["environments"]["bfcl"]["slots"]}
    if args.slot_id not in allowed_slots:
        raise RuntimeError(f"SLOT_NOT_AUTHORIZED: bfcl slot_id={args.slot_id!r} allow_tdev={args.allow_tdev}")

    vllm = VLLMExecutorClient([u.strip() for u in args.vllm_urls.split(",") if u.strip()])
    client = None
    cal_prof = None
    cal_sha = "none"
    if args.arm != "N0":
        if not args.judge_url:
            raise ValueError("--judge-url is required for non-N0 arms")
        client = LocalDecisionHTTPClient(args.judge_url, model_slug=args.judge_slug)
        cal_prof, cal_sha = load_verified_calibration_profile(args.calibration_json, args.judge_slug)

    with patch.object(t036_bfcl, "_load_allowed_bfcl_tdev_slots", return_value=allowed_slots):
        res = t036_bfcl.run_bfcl_slot(
            slot_id=args.slot_id,
            arm=args.arm,
            vllm=vllm,
            decision_client=client,
            calibration_profile=cal_prof,
            m_max=args.m_max,
            capture_wire=args.capture_wire,
        )
    res["calibration_sha256"] = cal_sha

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    print(json.dumps({k: v for k, v in res.items() if k != "step_traces"}, ensure_ascii=False))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
