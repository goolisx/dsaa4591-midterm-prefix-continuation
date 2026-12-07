from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from t057_frozen_guard import build_ledger_slot_id, validate_arm

T047_DIR = Path(__file__).resolve().parents[1] / "exp-20261129-t047-executor-scaling-jev"
if str(T047_DIR) not in sys.path:
    sys.path.insert(0, str(T047_DIR))

from m04_v2_3_jev_noe3_controller import M04V23JevNoE3Controller, _extract_usage_summary
import state_renderer as sr  # type: ignore  # noqa: E402
from calibrate_m04_thresholds import (  # type: ignore  # noqa: E402
    route_action_state,
    scale_probs_temp,
    sorted_distribution,
)
from decision_client import DecisionRequest, DecisionResponse  # type: ignore  # noqa: E402
from m04_core import (  # type: ignore  # noqa: E402
    SandboxProbeOutcome,
    append_ephemeral_system_guidance,
    build_action_directive_guidance,
    canonical_action_signature,
    extract_draft_action_from_response,
    is_same_action_as_draft,
    try_empty_param_direct_response,
)
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_core_t041 import TERMINAL_ACTIONS  # type: ignore  # noqa: E402
from m04_v2_renderer import (  # type: ignore  # noqa: E402
    FORBIDDEN_MT_IDENTITY_TOKENS,
    build_anonymized_mt_judge_request,
    render_base_state,
)


COMPONENT_VARIANTS: tuple[str, ...] = ('Clean-NoMT', 'Clean-MT-NoSandbox', 'v2.3-DraftExposed', 'v2.3-AutoToolChoice', 'v2.3-ArgmaxNoCliff')


def _vm_infer_sec(resp: Any) -> float | None:
    if isinstance(resp, Mapping) and isinstance((u := resp.get("usage")), Mapping) and u.get("_vm_infer_ms") is not None:
        return float(u["_vm_infer_ms"]) / 1000.0
    return None


def _assert_zero_fake_user_injection(
    base_messages: Sequence[Mapping[str, Any]], req_msgs: Sequence[Mapping[str, Any]]
) -> None:
    b = [dict(m) for m in base_messages]
    r = [dict(m) for m in req_msgs]
    if not (
        r == b
        or (
            len(r) == len(b) and len(b) >= 1
            and str(b[0].get("role") or "").lower() == "system"
            and str(r[0].get("role") or "").lower() == "system"
            and r[1:] == b[1:]
        )
        or (
            len(r) == len(b) + 1 and str(r[0].get("role") or "").lower() == "system"
            and r[1:] == b
        )
    ):
        raise RuntimeError("FAKE_USER_INJECTION_FORBIDDEN")


def build_nosandbox_anonymized_mt_judge_request(
    *, base_state: str, env: str, dedup_branches: Sequence[Mapping[str, Any]], slot_id: str, step_idx: int
) -> tuple[DecisionRequest, dict[str, dict[str, Any]], list[str]]:
    if len(dedup_branches) < 2:
        raise ValueError("MT-Judge requires at least two branches")
    seed_int = int(hashlib.sha256(f"{slot_id}:{step_idx}".encode("utf-8")).hexdigest()[:16], 16)
    order = list(range(len(dedup_branches)))
    random.Random(seed_int).shuffle(order)
    cand_map = {}
    perm_trace = []
    branch_blocks = []
    criteria = {}
    for rank_idx, orig_idx in enumerate(order, start=1):
        cid = f"cand_{rank_idx}"
        br = dict(dedup_branches[orig_idx])
        cand_map[cid] = br
        perm_trace.append(f"{cid}<-{br.get('internal_tag', f'idx_{orig_idx}')}")
        action = br["action"]
        action_summary = sr.format_draft_action(action)
        header_line = f"#### {cid}"
        act_short = str(action.get("tool_name") or "DIRECT_MESSAGE") if action.get("kind") == "tool_call" else "DIRECT_MESSAGE"
        crit_desc = f"Select candidate `{cid}` (action={act_short}) as the best step to advance the task."
        for token in FORBIDDEN_MT_IDENTITY_TOKENS:
            if token in header_line.lower() or token in crit_desc.lower():
                raise RuntimeError(f"MT_JUDGE_IDENTITY_LEAK: {token}")
        branch_blocks.append(f"{header_line}\n{action_summary}")
        criteria[cid] = crit_desc

    state_text = base_state + "\n\n### Candidate Actions for Current Step\n" + "\n\n".join(branch_blocks)
    instructions = (
        "Compare the candidate actions above (including their tool names and argument values, or direct message "
        "content) against the system instructions, tool schemas, and conversation history. Choose the single "
        "candidate action that most effectively and safely advances the user's task without introducing errors "
        "or unnecessary side effects."
    )
    if "Sandbox Status:" in state_text or "Sandbox Public Observation:" in state_text or "sandbox_status=" in json.dumps(criteria):
        raise RuntimeError("NOSANDBOX_FIELD_LEAK")
    req = DecisionRequest(
        state_text=state_text, instructions=instructions, criteria=criteria,
        question_id="decision", question_type="choice", metadata={"stage": "uprog_mt_judge_nosandbox", "env": env},
    )
    return req, cand_map, perm_trace


def _deduplicate(branches):
    by_sig = {}
    for branch in branches:
        sig = branch["sig"]
        if sig in by_sig:
            by_sig[sig]["merged_tags"].append(branch["internal_tag"])
        else:
            by_sig[sig] = {
                **branch,
                "contains_a0": branch["is_a0"],
                "merged_tags": [branch["internal_tag"]],
            }
    return list(by_sig.values())


def _ensure_probed(branches, trace, sandbox_probe_fn, sandbox_probe_batch_fn):
    actions = [branch["action"] for branch in branches]
    if sandbox_probe_batch_fn is None:
        probes = [sandbox_probe_fn(action) for action in actions]
    else:
        probes = sandbox_probe_batch_fn(actions)
        if len(probes) != len(actions):
            raise RuntimeError("SANDBOX_PROBE_BATCH_MISMATCH")
    for branch, p in zip(branches, probes):
        branch["probe"] = p
        trace["sandbox_probes"].append({
            "internal_tag": branch["internal_tag"], "action_sig": p.action_sig,
            "had_error": p.had_error, "won": p.won, "is_direct_reply": p.is_direct_reply,
            "obs_text": p.obs_text, "obs_text_preview": p.obs_text[:400], "obs_text_chars": len(p.obs_text),
        })


class _Controller(M04V23JevNoE3Controller):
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

    def _call_judge(
        self,
        req: DecisionRequest,
        *,
        level_key: str,
        step_idx: int,
        trace: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        cal_probs, log_entry, resp, stage_name = self._call_judge_raw(
            req, level_key=level_key, step_idx=step_idx
        )
        trace["judge_calls"].append(log_entry)
        if cal_probs is None:
            abort_status = self._classify_judge_abort_status(resp.status)
            trace["route_path"] = f"{stage_name}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(resp.error or f"judge_status_{resp.status}"),
                stage=stage_name,
                trace=trace,
            )
        return cal_probs, log_entry

    def _run_anonymized_mt_judge(
        self, branches, *, base_state, env, step_idx, trace, sig_a0, route_prefix, builder, judge_type
    ):
        req_mt, cand_map, perm_trace = builder(
            base_state=base_state, env=env, dedup_branches=branches, slot_id=self.slot_id, step_idx=step_idx
        )
        mt_probs, _ = self._call_judge(req_mt, level_key="mt_judge", step_idx=step_idx, trace=trace)
        mt_ranked = sorted_distribution(mt_probs)
        top_cid, top_p = mt_ranked[0]
        second_p = mt_ranked[1][1] if len(mt_ranked) > 1 else 0.0
        if (top_p - second_p) < 1e-6:
            chosen_cid = next(cid for cid, branch in cand_map.items() if branch["contains_a0"])
            mt_reason = "mt_judge_tie_fallback_a0"
        else:
            chosen_cid = top_cid
            mt_reason = "mt_judge_selected"

        chosen_br = cand_map[chosen_cid]
        trace["mt_arbitrator"] = {
            "type": judge_type,
            "permutation": perm_trace,
            "chosen_cand_id": chosen_cid,
            "chosen_internal_tag": chosen_br.get("internal_tag"),
            "reason": mt_reason,
            "calibrated_probabilities": mt_probs,
        }
        trace["route_path"] = f"{route_prefix}__{mt_reason}"
        trace["intervened"] = chosen_br["sig"] != sig_a0
        return {
            "chosen_response": chosen_br["response"],
            "chosen_action": chosen_br["action"],
            "trace": trace,
        }

class M04V23ComponentAblationController(_Controller):
    def __init__(
        self, *, arm: str, variant: str, decision_client: Any, calibration_profile: Mapping[str, Any],
        m_max: int = 3, capture_wire: bool = False, slot_id: str = "", ledger_slot_id: str | None = None,
        parallel_microtree_regen: bool = True,
    ) -> None:
        spec = validate_arm(arm)
        if spec["variant"] != variant or variant not in COMPONENT_VARIANTS:
            raise ValueError(f"Invalid component variant {variant!r} for {arm!r}")
        if decision_client is None or not calibration_profile or int(m_max) != 3:
            raise ValueError("Component arms require a calibrated judge and m_max=3")
        expected = ("typesafe_jev", "jev-1.14.0") if spec["judge_kind"] == "jev" else ("clef", "cloudflare-clef-27b")
        if (decision_client.model_family, decision_client.model_slug) != expected:
            raise ValueError(f"Invalid judge for {arm!r}")
        self.arm = arm
        self.variant = variant
        self.decision_client = decision_client
        self.profile = dict(calibration_profile)
        self.m_max = int(m_max)
        self.capture_wire = capture_wire
        self.slot_id = slot_id
        self.ledger_slot_id = ledger_slot_id if ledger_slot_id is not None else (build_ledger_slot_id(arm, slot_id) if slot_id else "")
        self.parallel_microtree_regen = parallel_microtree_regen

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
        if env != "bfcl":
            raise ValueError("T-057 requires bfcl")
        base_messages = [deepcopy(dict(m)) for m in messages]
        allowed_actions_set = {str(a) for a in allowed_actions}
        next_gen_idx = 0

        def _invoke_exec(
            req_msgs: list[dict[str, Any]],
            tag: str,
            g_idx: int,
            tc_override: str | Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            _assert_zero_fake_user_injection(base_messages, req_msgs)
            if isinstance(tc_override, Mapping) and tc_override.get("type") == "function":
                fn_name = str((tc_override.get("function") or {}).get("name") or "")
                if fn_name not in allowed_actions_set:
                    raise RuntimeError(
                        f"V23_WHITELIST_INVARIANT_BREACH: attempted named tool_choice={fn_name!r} "
                        f"not in allowed_actions={sorted(allowed_actions_set)}"
                    )
            return executor_generate_fn(req_msgs, tag, gen_idx=g_idx, tool_choice_override=tc_override)

        base_state = render_base_state(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            admissible_commands=admissible_commands,
            env=env,
        )
        if "### Current 4B Draft" in base_state:
            raise RuntimeError("BASE_STATE_DRAFT_LEAK")
        q_act = sr.build_exam1_question(
            allowed_actions=allowed_actions,
            action_descriptions=action_descriptions,
            env=env,
        )
        a0_gen_idx = next_gen_idx
        next_gen_idx += 1

        def _task_a0() -> tuple[dict[str, Any], float]:
            t0 = time.perf_counter()
            r = _invoke_exec(base_messages, "draft_a0", a0_gen_idx, None)
            return r, time.perf_counter() - t0

        a0_exc = None
        action_a0 = None
        sig_a0 = None
        if self.variant == "v2.3-DraftExposed":
            resp_a0, draft_a0_wall_sec = _task_a0()
            action_a0 = extract_draft_action_from_response(resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer)
            sig_a0 = canonical_action_signature(action_a0, env=env)
            exam1_state = sr.render_clean_state(
                system_instructions=system_instructions, tools=tools, messages=base_messages,
                draft_action=action_a0, admissible_commands=admissible_commands, env=env,
            )
            if "### Current 4B Draft (a_0)" not in exam1_state:
                raise RuntimeError("DRAFT_EXPOSED_SECTION_MISSING")
            req_act = DecisionRequest(
                state_text=exam1_state, instructions=q_act["instructions"], criteria=q_act["criteria"],
                metadata={"stage": "uprog_draft_exposed_exam1", "env": env},
            )
            act_probs_opt, e1_log, e1_resp, e1_stage = self._call_judge_raw(req_act, level_key="action", step_idx=step_idx)
            entry_parallel_wall_sec = draft_a0_wall_sec + float(e1_resp.latency_ms or 0.0) / 1000.0
        else:
            req_act = DecisionRequest(
                state_text=base_state,
                instructions=q_act["instructions"],
                criteria=q_act["criteria"],
                metadata={"stage": "uprog_blind_exam1", "env": env},
            )

            t_entry0 = time.perf_counter()
            resp_a0: dict[str, Any] | None = None
            draft_a0_wall_sec = 0.0
            with ThreadPoolExecutor(max_workers=2) as entry_pool:
                fut_a0 = entry_pool.submit(_task_a0)
                fut_e1 = entry_pool.submit(
                    self._call_judge_raw, req_act, level_key="action", step_idx=step_idx
                )
                try:
                    resp_a0, draft_a0_wall_sec = fut_a0.result()
                except BaseException as exc:
                    a0_exc = exc
                act_probs_opt, e1_log, e1_resp, e1_stage = fut_e1.result()
            entry_parallel_wall_sec = time.perf_counter() - t_entry0

            if resp_a0 is not None:
                action_a0 = extract_draft_action_from_response(
                    resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                )
                sig_a0 = canonical_action_signature(action_a0, env=env)

        u_turn_cnt = sum(1 for m in base_messages if str(m.get("role") or "").lower() == "user")
        allowed_list = [str(a) for a in allowed_actions]
        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "step_idx": step_idx,
            "user_turn_count": u_turn_cnt,
            "allowed_actions": allowed_list,
            "turn_has_prior_tool_success": bool(turn_has_prior_tool_success),
            "draft_a0_kind": action_a0["kind"] if action_a0 is not None else None,
            "draft_a0_tool": action_a0.get("tool_name") if action_a0 is not None else None,
            "draft_a0_cmd": action_a0.get("command_text") if action_a0 is not None else None,
            "draft_a0_sig": sig_a0,
            "draft_a0_usage": _extract_usage_summary(resp_a0) if resp_a0 is not None else None,
            "draft_a0_wall_sec": round(draft_a0_wall_sec, 4),
            "entry_parallel_wall_sec": round(entry_parallel_wall_sec, 4),
            "regen_wall_sec": 0.0,
            "judge_calls": [e1_log],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": False,
            "route_path": "pending",
        }
        if (d_inf := _vm_infer_sec(resp_a0)) is not None:
            trace["draft_a0_infer_sec"] = round(d_inf, 4)
        if self.capture_wire and resp_a0 is not None and action_a0 is not None:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages),
                "request_wire": resp_a0.get("_request_wire"),
                "draft_action": action_a0,
            }

        if act_probs_opt is None:
            if e1_resp.status == "unknown_hold":
                trace["route_path"] = f"{e1_stage}__unknown_hold_abort"
                raise JudgeFatalAbort(
                    status="unknown_hold",
                    error=str(e1_resp.error or "judge_status_unknown_hold"),
                    stage=e1_stage,
                    trace=trace,
                )
            abort_status = self._classify_judge_abort_status(e1_resp.status)
            trace["route_path"] = f"{e1_stage}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(e1_resp.error or f"judge_status_{e1_resp.status}"),
                stage=e1_stage,
                trace=trace,
            )
        if a0_exc is not None:
            setattr(a0_exc, "_partial_step_trace", trace)
            raise a0_exc
        if resp_a0 is None or action_a0 is None or sig_a0 is None:
            raise RuntimeError("CONTROLLER_INVARIANT_BREACH: draft_a0 missing after Exam I guard")

        act_probs = act_probs_opt
        ranked_act = sorted_distribution(act_probs)
        top1_act = str(ranked_act[0][0]).strip()
        a0_result = {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}
        terminal_draft = action_a0["kind"] == "direct_message" and not action_a0.get("tool_name")
        if self.variant == "v2.3-ArgmaxNoCliff":
            trace["action_routing"] = {
                "mode": "argmax_nocliff", "top1_act": top1_act,
                "top1_prob": float(ranked_act[0][1]), "active_elites": [top1_act],
            }
            route_prefix_base = "argmax_nocliff"
            if is_same_action_as_draft(action_a0, top1_act, env=env):
                trace["route_path"] = "argmax_agree_pass_a0"
                return a0_result
            if terminal_draft and top1_act in TERMINAL_ACTIONS:
                trace["route_path"] = "argmax_terminal_agree_pass_a0"
                return a0_result
            if top1_act not in TERMINAL_ACTIONS and top1_act not in allowed_actions_set:
                trace["skipped_non_allowed_elites"] = [top1_act]
                trace["route_path"] = "argmax_non_allowed_pass_a0"
                return a0_result
            filtered_elites = [top1_act]
        else:
            act_cfg = self.profile["action_routing"]
            rt = route_action_state(
                act_probs,
                tau_abs_top1=float(act_cfg["tau_abs_top1"]),
                tau_abs_gap=float(act_cfg["tau_abs_gap"]),
                tau_mass=float(act_cfg["tau_mass"]),
                tau_cliff=float(act_cfg["tau_cliff"]),
                m_max=self.m_max,
            )
            regime = str(rt["regime"])
            if regime in ("2-3_force", "2-2_mt_m1_hard_soft"):
                active_elites = [top1_act]
            elif regime == "2-2_mt_multi_elite":
                active_elites = [str(e).strip() for e in rt["elites"]]
            else:
                active_elites = []
            rt["active_elites"] = list(active_elites)
            trace["action_routing"] = rt
            route_prefix_base = regime
            if regime == "2-1_pass":
                trace["route_path"] = "action_21_flat_pass_a0"
                return a0_result
            elites = [top1_act] if self.variant == "Clean-NoMT" else active_elites
            if terminal_draft and elites and all(e in TERMINAL_ACTIONS for e in elites):
                trace["route_path"] = "action_terminal_agree_pass_a0"
                return a0_result
            if is_same_action_as_draft(action_a0, top1_act, env=env):
                trace["route_path"] = "action_agree_pass_a0"
                return a0_result
            post_gt_zero_arg_guard = (
                self.variant != "Clean-NoMT"
                and action_a0["kind"] == "direct_message"
                and not action_a0.get("tool_name")
                and bool(turn_has_prior_tool_success)
                and top1_act in TERMINAL_ACTIONS
            )
            filtered_elites: list[str] = []
            skipped_zero_arg: list[str] = []
            skipped_non_allowed_elites: list[str] = []
            for elite_act in elites:
                if elite_act not in TERMINAL_ACTIONS and elite_act not in allowed_actions_set:
                    skipped_non_allowed_elites.append(elite_act)
                    continue
                if (
                    post_gt_zero_arg_guard
                    and elite_act not in TERMINAL_ACTIONS
                    and try_empty_param_direct_response(elite_act, tools) is not None
                ):
                    skipped_zero_arg.append(elite_act)
                    continue
                filtered_elites.append(elite_act)
            if skipped_non_allowed_elites:
                trace["skipped_non_allowed_elites"] = skipped_non_allowed_elites
            if skipped_zero_arg:
                trace["filtered_post_gt_zero_arg_elites"] = skipped_zero_arg

            if not filtered_elites or (
                action_a0["kind"] == "direct_message"
                and not action_a0.get("tool_name")
                and all(e in TERMINAL_ACTIONS for e in filtered_elites)
            ):
                trace["route_path"] = (
                    "action_non_allowed_elites_filtered_pass_a0"
                    if (skipped_non_allowed_elites and not skipped_zero_arg)
                    else "action_post_gt_zero_arg_guard_pass_a0"
                )
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        guided_specs: list[dict[str, Any]] = []
        for idx, elite_act in enumerate(filtered_elites, start=1):
            tag = "nomt_top1" if self.variant == "Clean-NoMT" else f"mt_init_{idx}"
            if self.variant == "v2.3-AutoToolChoice" or elite_act in TERMINAL_ACTIONS:
                guidance = build_action_directive_guidance(elite_act, env=env)
                tc_ov: str | Mapping[str, Any] | None = None if self.variant == "v2.3-AutoToolChoice" else "none"
                regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                g_idx = next_gen_idx
                next_gen_idx += 1
                guided_specs.append(
                    {
                        "direct": False,
                        "tag": tag,
                        "mode": "auto_system_directive" if self.variant == "v2.3-AutoToolChoice" else "system_directive",
                        "target": elite_act,
                        "tool_choice": tc_ov,
                        "guidance": guidance,
                        "regen_msgs": regen_msgs,
                        "gen_idx": g_idx,
                    }
                )
            else:
                empty_direct = try_empty_param_direct_response(elite_act, tools)
                if empty_direct is not None:
                    act_ed = extract_draft_action_from_response(
                        empty_direct, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                    )
                    guided_specs.append(
                        {
                            "direct": True,
                            "tag": tag,
                            "target": elite_act,
                            "response": empty_direct,
                            "action": act_ed,
                            "rlog": {
                                "tag": tag,
                                "mode": "empty_param_direct",
                                "target": elite_act,
                                "tool_choice": "empty_param_direct",
                                "sig": canonical_action_signature(act_ed, env=env),
                            },
                        }
                    )
                else:
                    tc_ov = {"type": "function", "function": {"name": elite_act}}
                    regen_msgs = [deepcopy(dict(m)) for m in base_messages]
                    g_idx = next_gen_idx
                    next_gen_idx += 1
                    guided_specs.append(
                        {
                            "direct": False,
                            "tag": tag,
                            "mode": "pure_named_tool_choice",
                            "target": elite_act,
                            "tool_choice": tc_ov,
                            "guidance": "",
                            "regen_msgs": regen_msgs,
                            "gen_idx": g_idx,
                        }
                    )

        def _exec_guided_spec(sp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            if sp["direct"]:
                return sp["response"], sp["action"], sp["rlog"]
            resp_g = _invoke_exec(sp["regen_msgs"], sp["tag"], sp["gen_idx"], sp["tool_choice"])
            act_g = extract_draft_action_from_response(
                resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            rlog: dict[str, Any] = {
                "tag": sp["tag"],
                "mode": sp["mode"],
                "target": sp["target"],
                "tool_choice": sp["tool_choice"],
                "sig": canonical_action_signature(act_g, env=env),
                "usage": _extract_usage_summary(resp_g),
            }
            if self.capture_wire:
                rlog["guidance"] = sp["guidance"]
                rlog["request_wire"] = resp_g.get("_request_wire")
            return resp_g, act_g, rlog

        llm_spec_indices = [i for i, sp in enumerate(guided_specs) if not sp["direct"]]
        init_results: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        for i, sp in enumerate(guided_specs):
            if sp["direct"]:
                init_results[i] = _exec_guided_spec(sp)

        t_rg0 = time.perf_counter()
        try:
            if self.parallel_microtree_regen and len(llm_spec_indices) > 1:
                with ThreadPoolExecutor(max_workers=len(llm_spec_indices)) as pool:
                    futs_g = {pool.submit(_exec_guided_spec, guided_specs[i]): i for i in llm_spec_indices}
                    for fut, i in futs_g.items():
                        init_results[i] = fut.result()
            else:
                for i in llm_spec_indices:
                    init_results[i] = _exec_guided_spec(guided_specs[i])
        except BaseException as rg_exc:
            setattr(rg_exc, "_partial_step_trace", trace)
            raise
        if llm_spec_indices:
            trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rg0), 4)
            rg_infs = [v for i in llm_spec_indices if (v := _vm_infer_sec(init_results[i][0])) is not None]
            if rg_infs:
                rg_inf = max(rg_infs) if self.parallel_microtree_regen and len(rg_infs) > 1 else sum(rg_infs)
                trace["regen_infer_sec"] = round(rg_inf, 4)

        if self.variant == "Clean-NoMT":
            resp_g, act_g, rlog = init_results[0]
            trace["regen_calls"].append(rlog)
            if trace["sandbox_probes"]:
                raise RuntimeError("NOMT_SANDBOX_PROBE")
            trace["route_path"] = f"{regime}__nomt_direct_commit"
            trace["intervened"] = rlog["sig"] != sig_a0
            return {"chosen_response": resp_g, "chosen_action": act_g, "trace": trace}

        raw_init = [
            {
                "internal_tag": "orig_a0",
                "response": resp_a0,
                "action": action_a0,
                "sig": sig_a0,
                "is_a0": True,
            }
        ]
        for i in range(len(guided_specs)):
            resp_b, act_b, rlog_b = init_results[i]
            trace["regen_calls"].append(rlog_b)
            raw_init.append(
                {
                    "internal_tag": guided_specs[i]["tag"],
                    "response": resp_b,
                    "action": act_b,
                    "sig": canonical_action_signature(act_b, env=env),
                    "is_a0": False,
                }
            )

        dedup_final = _deduplicate(raw_init)
        if len(dedup_final) == 1:
            only = dedup_final[0]
            trace["route_path"] = (
                f"{route_prefix_base}_all_converged_to_a0"
                if only["sig"] == sig_a0
                else f"{route_prefix_base}_single_unique_branch_pass"
            )
            trace["intervened"] = only["sig"] != sig_a0
            return {"chosen_response": only["response"], "chosen_action": only["action"], "trace": trace}

        if self.variant == "Clean-MT-NoSandbox":
            if trace["sandbox_probes"]:
                raise RuntimeError("NOSANDBOX_PROBE")
            builder = build_nosandbox_anonymized_mt_judge_request
            route = f"{route_prefix_base}__uprog_mt_judge_nosandbox"
            judge_type = "Anonymized-MT-Judge-NoSandbox"
        else:
            _ensure_probed(dedup_final, trace, sandbox_probe_fn, sandbox_probe_batch_fn)
            builder = build_anonymized_mt_judge_request
            route = f"{route_prefix_base}__uprog_mt_judge"
            judge_type = "Anonymized-MT-Judge"
        return self._run_anonymized_mt_judge(
            dedup_final, base_state=base_state, env=env, step_idx=step_idx, trace=trace, sig_a0=sig_a0,
            route_prefix=route, builder=builder, judge_type=judge_type,
        )


class Bo4SandboxController(_Controller):
    def __init__(
        self, *, arm: str = "4B-Bo4-Sandbox", mt_judge_client: Any, mt_calibration_profile: Mapping[str, Any],
        num_samples: int = 4, capture_wire: bool = False, slot_id: str = "", ledger_slot_id: str | None = None,
        parallel_sampling: bool = True,
    ) -> None:
        if arm != "4B-Bo4-Sandbox" or int(num_samples) != 4:
            raise ValueError("Bo4 requires 4 samples and the 4B-Bo4-Sandbox arm")
        if mt_judge_client is None or (mt_judge_client.model_family, mt_judge_client.model_slug) != ("vllm_method1a", "qwen3.5-4b"):
            raise ValueError("Bo4 requires the 4B Method 1A judge")
        if float(mt_calibration_profile["temperatures"]["mt_judge"]) != 2.0351:
            raise ValueError("Bo4 requires MT temperature 2.0351")
        self.arm = arm
        self.mt_profile = dict(mt_calibration_profile)
        self.profile = self.mt_profile
        self.decision_client = mt_judge_client
        self.slot_id = slot_id
        self.ledger_slot_id = ledger_slot_id if ledger_slot_id is not None else (build_ledger_slot_id(arm, slot_id) if slot_id else "")
        self.capture_wire = capture_wire
        self.parallel_sampling = parallel_sampling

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
        if env != "bfcl":
            raise ValueError("T-057 requires bfcl")
        base_messages = [deepcopy(dict(m)) for m in messages]
        base_state = render_base_state(
            system_instructions=system_instructions, tools=tools, messages=base_messages,
            admissible_commands=admissible_commands, env=env,
        )

        def sample(idx):
            tag = "draft_a0" if idx == 0 else f"bok_sample_{idx}"
            start = time.perf_counter()
            req_msgs = deepcopy(base_messages)
            _assert_zero_fake_user_injection(base_messages, req_msgs)
            response = executor_generate_fn(req_msgs, tag, gen_idx=idx, tool_choice_override=None)
            elapsed = time.perf_counter() - start
            action = extract_draft_action_from_response(response, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer)
            return {
                "internal_tag": "orig_a0" if idx == 0 else tag,
                "response": response, "action": action, "sig": canonical_action_signature(action, env=env),
                "is_a0": idx == 0,
            }, elapsed

        start = time.perf_counter()
        if self.parallel_sampling:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(sample, range(4)))
        else:
            results = [sample(idx) for idx in range(4)]
        entry_wall = time.perf_counter() - start
        branches = [branch for branch, _ in results]
        a0, a0_wall = results[0]
        trace = {
            "arm": self.arm, "env": env, "step_idx": step_idx,
            "turn_has_prior_tool_success": turn_has_prior_tool_success,
            "draft_a0_kind": a0["action"]["kind"], "draft_a0_tool": a0["action"].get("tool_name"),
            "draft_a0_cmd": a0["action"].get("command_text"), "draft_a0_sig": a0["sig"],
            "draft_a0_usage": _extract_usage_summary(a0["response"]), "draft_a0_wall_sec": round(a0_wall, 4),
            "entry_parallel_wall_sec": round(entry_wall, 4), "regen_calls": [], "judge_calls": [],
            "sandbox_probes": [], "intervened": False,
        }
        b_infs = [v for b in branches if (v := _vm_infer_sec(b["response"])) is not None]
        if b_infs:
            trace["entry_infer_sec"] = round(max(b_infs) if self.parallel_sampling else sum(b_infs), 4)
        if self.capture_wire:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages), "request_wire": a0["response"].get("_request_wire"),
                "draft_action": a0["action"],
            }
        for branch in branches[1:]:
            rlog = {
                "tag": branch["internal_tag"], "mode": "bo4_unconstrained_sample", "target": "auto_sample",
                "tool_choice": None, "sig": branch["sig"], "usage": _extract_usage_summary(branch["response"]),
            }
            if self.capture_wire:
                rlog["request_wire"] = branch["response"].get("_request_wire")
            trace["regen_calls"].append(rlog)
        unique = _deduplicate(branches)
        if len(unique) == 1:
            trace["route_path"] = "bo4_all_converged_pass_a0"
            if trace["sandbox_probes"] or trace["judge_calls"]:
                raise RuntimeError("BO4_FAST_PASS_INVARIANT_BREACH")
            return {"chosen_response": a0["response"], "chosen_action": a0["action"], "trace": trace}
        _ensure_probed(unique, trace, sandbox_probe_fn, sandbox_probe_batch_fn)
        return self._run_anonymized_mt_judge(
            unique, base_state=base_state, env=env, step_idx=step_idx, trace=trace, sig_a0=a0["sig"],
            route_prefix="bo4_sandbox__self_mt_judge", builder=build_anonymized_mt_judge_request,
            judge_type="Self-Method1A-Bo4-MT-Judge",
        )
