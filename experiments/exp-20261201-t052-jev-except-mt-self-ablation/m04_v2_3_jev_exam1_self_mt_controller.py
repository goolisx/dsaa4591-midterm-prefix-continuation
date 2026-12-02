"""Complementary 4th-Quadrant Split-Judge Controller (`JevExam1-SelfMT-NoE3`) for T-052.

Strictly implements S1.5 `approved_design_spec.md` (`4444449f...`) §2.1, §2.2 & §2.3:
- Subclasses frozen `M04V23SplitJudgeNoE3Controller` (`T-050`) with ZERO routing/step-execution duplication
  (`_select_judge_pair`, `_format_judge_log`, `_call_judge_raw`, `_call_judge`, `run_step`, and
  `_run_step_core` are inherited 100% verbatim).
- Locks `arm == "JevExam1-SelfMT-NoE3"` (`NoE3`: strictly `0` `Exam III` calls):
  - Stage-1 `Blind Exam I` (`action_judge_client`): commercial `jev-1.14.0` (`model_family == 'typesafe_jev'`).
  - Stage-3 `Anonymized MT-Judge` (`mt_judge_client`): frozen executor `VLLMMethod1ADecisionClient(tier)`
    (`model_family == 'vllm_method1a'`, `model_slug == executor_slug`).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
for _p in (str(EXP_DIR), str(T050_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m04_v2_3_split_judge_controller import M04V23SplitJudgeNoE3Controller  # type: ignore  # noqa: E402
from t052_frozen_guard import (  # noqa: E402
    FROZEN_JEV_FAMILY,
    FROZEN_JEV_SLUG,
    FROZEN_M1A_FAMILY,
    FROZEN_M_MAX,
    T052_ARM,
    get_executor_spec,
    validate_arm,
)


class M04V23JevExam1SelfMTNoE3Controller(M04V23SplitJudgeNoE3Controller):
    """Inherits 100% of `M04V23SplitJudgeNoE3Controller` step routing with `(Jev Exam I, Self MT-Judge)`."""

    def __init__(
        self,
        *,
        arm: str = T052_ARM,
        executor_slug: str,
        action_judge_client: Any,
        action_calibration_profile: Mapping[str, Any],
        mt_judge_client: Any,
        mt_calibration_profile: Mapping[str, Any],
        m_max: int = FROZEN_M_MAX,
        capture_wire: bool = False,
        slot_id: str = "",
        ledger_slot_id: str = "",
        parallel_microtree_regen: bool = True,
    ) -> None:
        validate_arm(arm)
        get_executor_spec(executor_slug)
        if action_judge_client is None or mt_judge_client is None:
            raise ValueError(f"arm={arm} requires non-None action_judge_client and mt_judge_client")
        if not action_calibration_profile or not mt_calibration_profile:
            raise ValueError(f"arm={arm} requires non-empty action and mt calibration profiles")

        if getattr(action_judge_client, "model_family", None) != FROZEN_JEV_FAMILY:
            raise ValueError(
                f"{arm} requires action_judge_client.model_family == {FROZEN_JEV_FAMILY!r}, "
                f"got {getattr(action_judge_client, 'model_family', None)!r}"
            )
        if getattr(action_judge_client, "model_slug", None) != FROZEN_JEV_SLUG:
            raise ValueError(
                f"{arm} requires action_judge_client.model_slug == {FROZEN_JEV_SLUG!r}, "
                f"got {getattr(action_judge_client, 'model_slug', None)!r}"
            )
        if getattr(mt_judge_client, "model_family", None) != FROZEN_M1A_FAMILY:
            raise ValueError(
                f"{arm} requires mt_judge_client.model_family == {FROZEN_M1A_FAMILY!r}, "
                f"got {getattr(mt_judge_client, 'model_family', None)!r}"
            )
        if getattr(mt_judge_client, "model_slug", None) != executor_slug:
            raise ValueError(
                f"{arm} requires mt_judge_client.model_slug == {executor_slug!r}, "
                f"got {getattr(mt_judge_client, 'model_slug', None)!r}"
            )
        if not ledger_slot_id or ledger_slot_id == "none":
            raise ValueError(f"{arm} requires a non-empty namespaced ledger_slot_id")
        if int(m_max) != FROZEN_M_MAX:
            raise ValueError(f"m_max must be {FROZEN_M_MAX}, got {m_max}")

        self.arm = str(arm)
        self.executor_slug = str(executor_slug)
        self.action_judge_client = action_judge_client
        self.action_profile = dict(action_calibration_profile)
        self.mt_judge_client = mt_judge_client
        self.mt_profile = dict(mt_calibration_profile)
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.ledger_slot_id = str(ledger_slot_id)
        self.parallel_microtree_regen = bool(parallel_microtree_regen)
