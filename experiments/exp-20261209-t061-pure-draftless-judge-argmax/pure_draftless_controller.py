"""Pure Draftless Judge-Argmax -> Constrained Frozen 4B Controller for T-061.

Strictly enforces S1.5 approved_design_spec.md (4788cfcc...) WB-01..WB-05:
- Zero `draft_a0` generations (`tool_choice="auto"` is never invoked).
- Exactly 1 draftless 3-section `Blind Exam I` call per step (`m04_v2_renderer.render_base_state`).
- Zero probability thresholds, zero cliff gates, zero microtrees, zero `MT-Judge`, zero `Exam III`, zero sandbox probes.
- Deterministic `top1 = deterministic_argmax(ordered_probs)` (monotone-invariant under temperature scaling;
  exact ties break by first key order in `req_act.criteria`).
- Fail-closed `model_contract_error` abort on any rare non-allowed `top1` action (zero `draft_a0` fallback).
- 100% Judge-driven single constrained execution (`gen_idx=0`):
  1. Allowed parameterized tool -> untouched `base_messages` + named `tool_choice`.
  2. Allowed zero-parameter tool -> `selected-empty-direct-v1` (`try_empty_param_direct_response`).
  3. `COMPLETE` or `ASK` -> ephemeral `messages[0]` `role="system"` verbatim directive + `tool_choice="none"`.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from t061_frozen_guard import build_ledger_slot_id, validate_arm

T047_DIR = Path(__file__).resolve().parents[1] / "exp-20261129-t047-executor-scaling-jev"
if str(T047_DIR) not in sys.path:
    sys.path.insert(0, str(T047_DIR))

from m04_v2_3_jev_noe3_controller import M04V23JevNoE3Controller, _extract_usage_summary  # type: ignore  # noqa: E402
import state_renderer as sr  # type: ignore  # noqa: E402
from decision_client import DecisionRequest, DecisionResponse, deterministic_argmax  # type: ignore  # noqa: E402
from m04_core import (  # type: ignore  # noqa: E402
    SandboxProbeOutcome,
    append_ephemeral_system_guidance,
    build_action_directive_guidance,
    canonical_action_signature,
    extract_draft_action_from_response,
    try_empty_param_direct_response,
)
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_core_t041 import TERMINAL_ACTIONS  # type: ignore  # noqa: E402
from m04_v2_renderer import render_base_state  # type: ignore  # noqa: E402


def _vm_infer_sec(resp: Any) -> float | None:
    if isinstance(resp, Mapping) and isinstance((u := resp.get("usage")), Mapping) and u.get("_vm_infer_ms") is not None:
        return float(u["_vm_infer_ms"]) / 1000.0
    return None


def _assert_zero_fake_user_injection(
    base_messages: Sequence[Mapping[str, Any]],
    req_msgs: Sequence[Mapping[str, Any]],
) -> None:
    b = [dict(m) for m in base_messages]
    r = [dict(m) for m in req_msgs]
    if not (
        r == b
        or (
            len(r) == len(b)
            and len(b) >= 1
            and str(b[0].get("role") or "").lower() == "system"
            and str(r[0].get("role") or "").lower() == "system"
            and r[1:] == b[1:]
        )
        or (
            len(r) == len(b) + 1
            and str(r[0].get("role") or "").lower() == "system"
            and r[1:] == b
        )
    ):
        raise RuntimeError("FAKE_USER_INJECTION_FORBIDDEN")


class PureDraftlessTop1Controller(M04V23JevNoE3Controller):
    """Pure factorized Judge-Argmax -> Constrained Frozen 4B controller (`0` `draft_a0`, `0` microtree)."""

    def __init__(
        self,
        *,
        arm: str,
        decision_client: Any,
        calibration_profile: Mapping[str, Any],
        capture_wire: bool = False,
        slot_id: str = "",
        ledger_slot_id: str | None = None,
    ) -> None:
        spec = validate_arm(arm)
        if spec["variant"] != "Pure-Draftless-Top1":
            raise ValueError(f"Unsupported variant for {arm!r}: {spec['variant']!r}")
        if decision_client is None or not calibration_profile:
            raise ValueError("PureDraftlessTop1Controller requires decision_client and calibration_profile")
        expected = ("typesafe_jev", "jev-1.14.0") if spec["judge_kind"] == "jev" else ("clef", "cloudflare-clef-27b")
        if (decision_client.model_family, decision_client.model_slug) != expected:
            raise ValueError(
                f"Invalid judge for {arm!r}: expected {expected}, got "
                f"({decision_client.model_family!r}, {decision_client.model_slug!r})"
            )
        self.arm = arm
        self.variant = spec["variant"]
        self.decision_client = decision_client
        self.profile = dict(calibration_profile)
        self.m_max = 1
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.ledger_slot_id = (
            str(ledger_slot_id)
            if ledger_slot_id is not None
            else (build_ledger_slot_id(arm, slot_id) if slot_id else "")
        )
        self.parallel_microtree_regen = False

    def _format_judge_log(
        self,
        req: DecisionRequest,
        resp: DecisionResponse,
        *,
        level_key: str,
        temp: float,
    ) -> tuple[dict[str, float] | None, dict[str, Any]]:
        cal_probs, log_entry = super()._format_judge_log(
            req, resp, level_key=level_key, temp=temp
        )
        if self.capture_wire and isinstance(log_entry.get("request_wire"), dict):
            log_entry["request_wire"]["state_text"] = req.state_text
        if isinstance(resp.native_wire, Mapping):
            if resp.native_wire.get("server_infer_ms") is not None:
                log_entry["server_infer_ms"] = float(resp.native_wire["server_infer_ms"])
            if resp.native_wire.get("queue_wait_ms") is not None:
                log_entry["queue_wait_ms"] = float(resp.native_wire["queue_wait_ms"])
        return cal_probs, log_entry

    @staticmethod
    def _classify_judge_abort_status(resp_status: str) -> str:
        if resp_status in ("unknown_hold", "model_contract_error"):
            return resp_status
        return "judge_error"

    def _run_step_core(
        self,
        *,
        env: str,
        step_idx: int,
        system_instructions: str,
        tools: Sequence[Mapping[str, Any]],
        messages: Sequence[Mapping[str, Any]],
        allowed_actions: Sequence[str],
        action_descriptions: Mapping[str, str] | None,
        admissible_commands: Sequence[str] | None,
        executor_generate_fn: Callable[..., dict[str, Any]],
        sandbox_probe_fn: Callable[[dict[str, Any]], SandboxProbeOutcome],
        sandbox_probe_batch_fn: Callable[[Sequence[dict[str, Any]]], list[SandboxProbeOutcome]] | None = None,
        alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
        turn_has_prior_tool_success: bool = False,
    ) -> dict[str, Any]:
        del sandbox_probe_fn, sandbox_probe_batch_fn  # strictly unused: 0 sandbox probes
        if env != "bfcl":
            raise ValueError("T-061 requires env='bfcl'")
        base_messages = [deepcopy(dict(m)) for m in messages]
        allowed_list = [str(a) for a in allowed_actions]
        allowed_actions_set = set(allowed_list)
        tool_schema_names = {str(sr.extract_tool_spec(t)["name"]) for t in tools}

        def _invoke_exec(
            req_msgs: list[dict[str, Any]],
            tag: str,
            g_idx: int,
            tc_override: str | Mapping[str, Any],
        ) -> dict[str, Any]:
            _assert_zero_fake_user_injection(base_messages, req_msgs)
            if tc_override is None or tc_override == "auto":
                raise RuntimeError("PURE_DRAFTLESS_AUTO_TOOL_CHOICE_FORBIDDEN")
            if isinstance(tc_override, Mapping) and tc_override.get("type") == "function":
                fn_name = str((tc_override.get("function") or {}).get("name") or "")
                if fn_name not in allowed_actions_set:
                    raise RuntimeError(
                        f"V23_WHITELIST_INVARIANT_BREACH: attempted named tool_choice={fn_name!r} "
                        f"not in allowed_actions={sorted(allowed_actions_set)}"
                    )
            return executor_generate_fn(req_msgs, tag, gen_idx=g_idx, tool_choice_override=tc_override)

        # ---- Step Entry: 3-section draftless `base_state` + Single `Blind Exam I` (0 `draft_a0`) ----
        base_state = render_base_state(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            admissible_commands=admissible_commands,
            env=env,
        )
        if "### Current 4B Draft" in base_state or "### Current Draft" in base_state:
            raise RuntimeError("BASE_STATE_DRAFT_LEAK")

        q_act = sr.build_exam1_question(
            allowed_actions=allowed_list,
            action_descriptions=action_descriptions,
            env=env,
        )
        req_act = DecisionRequest(
            state_text=base_state,
            instructions=q_act["instructions"],
            criteria=q_act["criteria"],
            metadata={"stage": "pure_draftless_blind_exam1", "env": env},
        )

        t_e1 = time.perf_counter()
        act_probs_opt, e1_log, e1_resp, e1_stage = self._call_judge_raw(
            req_act, level_key="action", step_idx=step_idx
        )
        entry_wall_sec = time.perf_counter() - t_e1

        u_turn_cnt = sum(1 for m in base_messages if str(m.get("role") or "").lower() == "user")
        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "step_idx": step_idx,
            "user_turn_count": u_turn_cnt,
            "allowed_actions": allowed_list,
            "turn_has_prior_tool_success": bool(turn_has_prior_tool_success),
            "draft_a0_calls": 0,
            "draft_a0_kind": None,
            "draft_a0_tool": None,
            "draft_a0_cmd": None,
            "draft_a0_sig": None,
            "draft_a0_usage": None,
            "draft_a0_wall_sec": 0.0,
            "entry_parallel_wall_sec": round(entry_wall_sec, 4),
            "regen_wall_sec": 0.0,
            "judge_calls": [e1_log],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": True,
            "execution_mode": "pending",
            "route_path": "pending",
        }

        if e1_resp.status != "ok":
            abort_status = self._classify_judge_abort_status(e1_resp.status)
            trace["route_path"] = f"{e1_stage}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(e1_resp.error or f"judge_status_{e1_resp.status}"),
                stage=e1_stage,
                trace=trace,
            )

        if act_probs_opt is None or not e1_resp.probabilities:
            trace["route_path"] = "pure_draftless__empty_probabilities_abort"
            raise JudgeFatalAbort(
                status="model_contract_error",
                error=str(e1_resp.error or "EMPTY_PROBABILITIES_MAP"),
                stage=e1_stage,
                trace=trace,
            )

        # Strict WB-02 contract: exact criteria key set only (missing or unexpected keys fail-closed).
        raw_probs_map = e1_resp.probabilities
        missing_keys = [k for k in req_act.criteria.keys() if k not in raw_probs_map]
        if missing_keys:
            trace["route_path"] = "pure_draftless__missing_criteria_probs_abort"
            raise JudgeFatalAbort(
                status="model_contract_error",
                error=f"MISSING_CRITERIA_PROBS:{missing_keys}",
                stage=e1_stage,
                trace=trace,
            )
        unexpected_keys = [k for k in raw_probs_map.keys() if k not in req_act.criteria]
        if unexpected_keys:
            trace["skipped_non_allowed_elites"] = [str(k) for k in unexpected_keys]
            trace["route_path"] = "pure_draftless__non_allowed_top1_abort"
            raise JudgeFatalAbort(
                status="model_contract_error",
                error=f"NON_ALLOWED_TOP1_ACTION:{unexpected_keys}",
                stage=e1_stage,
                trace=trace,
            )
        ordered_probs: dict[str, float] = {k: float(raw_probs_map[k]) for k in req_act.criteria.keys()}
        ordered_cal_probs: dict[str, float] = {k: float(act_probs_opt[k]) for k in req_act.criteria.keys()}

        try:
            top1_raw, norm_raw_probs = deterministic_argmax(ordered_probs)
            cal_top1_raw, _ = deterministic_argmax(ordered_cal_probs)
        except ValueError as exc:
            trace["route_path"] = "pure_draftless__invalid_probabilities_abort"
            raise JudgeFatalAbort(
                status="model_contract_error",
                error=f"INVALID_PROBABILITIES:{exc}",
                stage=e1_stage,
                trace=trace,
            ) from exc

        top1_act = str(top1_raw)
        cal_top1 = str(cal_top1_raw)
        trace["action_routing"] = {
            "mode": "pure_draftless_argmax",
            "top1_act": top1_act,
            "top1_raw_prob": float(norm_raw_probs[top1_raw]),
            "top1_cal_prob": float(act_probs_opt.get(top1_raw, 0.0)),
            "temp_monotone_order_identical": top1_act == cal_top1,
            "active_elites": [top1_act],
        }

        # ---- Fail-Closed Whitelist & Tool Schema Check (WB-02.2, zero `draft_a0` fallback) ----
        is_terminal = top1_act in TERMINAL_ACTIONS
        if not is_terminal and (top1_act not in allowed_actions_set or top1_act not in tool_schema_names):
            trace["skipped_non_allowed_elites"] = [top1_act]
            trace["route_path"] = "pure_draftless__non_allowed_top1_abort"
            raise JudgeFatalAbort(
                status="model_contract_error",
                error=f"NON_ALLOWED_TOP1_ACTION:{top1_act}",
                stage=e1_stage,
                trace=trace,
            )

        # ---- 100% Judge-Driven Single Constrained Execution (WB-01.3, gen_idx=0) ----
        if is_terminal:
            guidance = build_action_directive_guidance(top1_act, env=env)
            regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
            tag = f"pure_top1_{top1_act.lower()}"
            t_rg0 = time.perf_counter()
            try:
                resp_g = _invoke_exec(regen_msgs, tag, 0, "none")
            except BaseException as rg_exc:
                setattr(rg_exc, "_partial_step_trace", trace)
                raise
            trace["regen_wall_sec"] = round(time.perf_counter() - t_rg0, 4)
            if (rg_inf := _vm_infer_sec(resp_g)) is not None:
                trace["regen_infer_sec"] = round(rg_inf, 4)
            act_g = extract_draft_action_from_response(
                resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            rlog: dict[str, Any] = {
                "tag": tag,
                "mode": "system_directive",
                "target": top1_act,
                "tool_choice": "none",
                "sig": canonical_action_signature(act_g, env=env),
                "usage": _extract_usage_summary(resp_g),
            }
            if self.capture_wire:
                rlog["guidance"] = guidance
                rlog["request_wire"] = resp_g.get("_request_wire")
            execution_mode = f"system_directive_{top1_act.lower()}"
            route_path = f"pure_draftless__terminal_{top1_act.lower()}"
        else:
            empty_direct = try_empty_param_direct_response(top1_act, tools)
            if empty_direct is not None:
                resp_g = empty_direct
                act_g = extract_draft_action_from_response(
                    resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                )
                rlog = {
                    "tag": "pure_top1_empty_direct",
                    "mode": "empty_param_direct",
                    "target": top1_act,
                    "tool_choice": "empty_param_direct",
                    "sig": canonical_action_signature(act_g, env=env),
                }
                execution_mode = "empty_param_direct"
                route_path = "pure_draftless__empty_param_direct"
            else:
                tc_ov: dict[str, Any] = {"type": "function", "function": {"name": top1_act}}
                regen_msgs = [deepcopy(dict(m)) for m in base_messages]
                tag = "pure_top1_named_tc"
                t_rg0 = time.perf_counter()
                try:
                    resp_g = _invoke_exec(regen_msgs, tag, 0, tc_ov)
                except BaseException as rg_exc:
                    setattr(rg_exc, "_partial_step_trace", trace)
                    raise
                trace["regen_wall_sec"] = round(time.perf_counter() - t_rg0, 4)
                if (rg_inf := _vm_infer_sec(resp_g)) is not None:
                    trace["regen_infer_sec"] = round(rg_inf, 4)
                act_g = extract_draft_action_from_response(
                    resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                )
                rlog = {
                    "tag": tag,
                    "mode": "pure_named_tool_choice",
                    "target": top1_act,
                    "tool_choice": tc_ov,
                    "sig": canonical_action_signature(act_g, env=env),
                    "usage": _extract_usage_summary(resp_g),
                }
                if self.capture_wire:
                    rlog["guidance"] = ""
                    rlog["request_wire"] = resp_g.get("_request_wire")
                execution_mode = "pure_named_tool_choice"
                route_path = "pure_draftless__named_tool_choice"

        trace["regen_calls"].append(rlog)
        trace["execution_mode"] = execution_mode
        trace["route_path"] = route_path
        trace["intervened"] = True

        # ---- Hard Pure-Draftless Runtime Invariant Assertions ----
        if (
            trace["draft_a0_calls"] != 0
            or trace["draft_a0_kind"] is not None
            or trace["draft_a0_sig"] is not None
            or "draft_a0_wire" in trace
        ):
            raise RuntimeError("PURE_DRAFTLESS_DRAFT_A0_LEAK")
        if len(trace["judge_calls"]) != 1 or trace["judge_calls"][0].get("level") != "action":
            raise RuntimeError("PURE_DRAFTLESS_JUDGE_CALL_COUNT_BREACH")
        if trace["sandbox_probes"]:
            raise RuntimeError("PURE_DRAFTLESS_SANDBOX_PROBE_FORBIDDEN")
        if len(trace["regen_calls"]) != 1:
            raise RuntimeError("PURE_DRAFTLESS_REGEN_COUNT_BREACH")

        return {
            "chosen_response": resp_g,
            "chosen_action": act_g,
            "trace": trace,
        }
