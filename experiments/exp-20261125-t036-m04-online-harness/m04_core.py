"""Core environment-agnostic M04 Conceived Baseline Harness Engine (T-036).

Strictly implements S1.5 approved_design_spec.md (SHA-256 pinned):
- 5 strictly orthogonal arms: `N0`, `A1+MT-Judge`, `A1+MT-Obj`, `A2+MT-Judge`, `A1-NoMT`.
- Clean 4-section English state rendering reused verbatim from T-035 `state_renderer.py`.
- A1 3-level diagnosis (L1 -> L2A P2 no-microtree param fix / L2B action routing) vs A2 single-level.
- Temperature-calibrated (P1=Y) mutually exclusive M04 §3 3-state cliff routing
  (`2-3_force` / `2-1_pass` / `2-2_mt_m1_hard_soft` / `2-2_mt_multi_elite`), with `2-2` strictly Action-only.
- Ephemeral `[Runtime Guidance]` appended ONLY to the end of the `system` message on clean `s_t`
  (never mutates persistent `messages`, never locks `tool_choice`).
- Cloned-sandbox 1-step microtree with signature deduplication and parallel `MT-Judge` vs zero-privilege `MT-Obj`.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

# Reuse Stage 1 (T-035) verified state_renderer verbatim (zero divergence)
_EXP_DIR = Path(__file__).resolve().parent
_WORKTREE_ROOT = _EXP_DIR.parents[1]
_T035_DIR = _WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
for _p in (str(_EXP_DIR), str(_T035_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from calibrate_m04_thresholds import compute_m_star, route_action_state, scale_probs_temp, sorted_distribution
from decision_client import BaseDecisionClient, DecisionRequest
import state_renderer as sr


VALID_ARMS = ("N0", "A1+MT-Judge", "A1+MT-Obj", "A2+MT-Judge", "A1-NoMT")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class SandboxProbeOutcome:
    had_error: bool
    obs_text: str
    won: bool
    action_sig: str
    is_direct_reply: bool = False


def extract_draft_action_from_response(
    response: Mapping[str, Any],
    *,
    env: str = "",
    alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Normalize an executor response dict `{message: {content, tool_calls}}` into draft_action."""
    msg = response.get("message") if isinstance(response.get("message"), Mapping) else response
    tcs = msg.get("tool_calls") or []
    content = str(msg.get("content") or "")
    if tcs:
        tc0 = tcs[0]
        fn = tc0.get("function") if isinstance(tc0.get("function"), Mapping) else tc0
        tname = str(fn.get("name") or "")
        args = sr._parse_tool_arguments(fn.get("arguments"))
        out: dict[str, Any] = {
            "kind": "tool_call",
            "tool_name": tname,
            "arguments": args,
            "all_tool_calls": deepcopy(list(tcs)),
            "content": content,
        }
        if env == "alfworld" and alfworld_cmd_renderer is not None:
            cmd_seq: list[str] = []
            for tc in tcs:
                fn_i = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                cmd_seq.append(
                    alfworld_cmd_renderer(
                        str(fn_i.get("name") or ""),
                        sr._parse_tool_arguments(fn_i.get("arguments")),
                    )
                )
            out["command_text"] = cmd_seq[0]
            out["command_sequence"] = cmd_seq
        return out
    return {
        "kind": "direct_message",
        "content": content,
    }


def canonical_action_signature(action: Mapping[str, Any], *, env: str = "") -> str:
    """Deterministic normalized signature for branch deduplication and loop detection."""
    kind = str(action.get("kind") or "")
    if kind == "tool_call" or action.get("tool_name"):
        if env == "alfworld":
            cmd_seq = action.get("command_sequence")
            if isinstance(cmd_seq, list) and len(cmd_seq) > 1:
                return json.dumps({"alf_cmds": [str(c).strip() for c in cmd_seq]}, sort_keys=True, ensure_ascii=False)
            if isinstance(cmd_seq, list) and len(cmd_seq) == 1:
                return json.dumps({"alf_cmd": str(cmd_seq[0]).strip()}, sort_keys=True, ensure_ascii=False)
            tcs_alf = action.get("all_tool_calls")
            if isinstance(tcs_alf, list) and len(tcs_alf) > 1:
                norm_alf = [
                    {
                        "tool": str((tc.get("function") if isinstance(tc.get("function"), Mapping) else tc).get("name") or ""),
                        "args": sr._parse_tool_arguments((tc.get("function") if isinstance(tc.get("function"), Mapping) else tc).get("arguments")),
                    }
                    for tc in tcs_alf
                ]
                return json.dumps({"alf_tool_calls": norm_alf}, sort_keys=True, ensure_ascii=False)
            if action.get("command_text"):
                return json.dumps({"alf_cmd": str(action["command_text"]).strip()}, sort_keys=True, ensure_ascii=False)
        tcs = action.get("all_tool_calls")
        if isinstance(tcs, list) and len(tcs) > 1:
            norm_list = []
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                norm_list.append(
                    {
                        "tool": str(fn.get("name") or ""),
                        "args": sr._parse_tool_arguments(fn.get("arguments")),
                    }
                )
            return json.dumps({"tool_calls": norm_list}, sort_keys=True, ensure_ascii=False)
        return json.dumps(
            {
                "tool": str(action.get("tool_name") or ""),
                "args": sr._parse_tool_arguments(action.get("arguments")),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
    return json.dumps({"direct_message": str(action.get("content") or "").strip()}, sort_keys=True, ensure_ascii=False)


def is_same_action_as_draft(draft_action: Mapping[str, Any], judge_top1: str, *, env: str = "") -> bool:
    """Per approved_design_spec.md §3.2: exact action match for tool calls; direct_message never regex-guessed."""
    if str(draft_action.get("kind") or "") != "tool_call" and not draft_action.get("tool_name"):
        return False
    if env == "alfworld" and draft_action.get("command_text"):
        return str(draft_action["command_text"]).strip() == str(judge_top1).strip()
    return str(draft_action.get("tool_name") or "").strip() == str(judge_top1).strip()


# ==============================================================================
# Exact §4 [Runtime Guidance] English Prompt Builders (word-for-word per S1.5)
# ==============================================================================

def _action_advisory_phrase(target_action: str, *, env: str) -> str:
    if target_action == "COMPLETE":
        return "answering the user directly to report task completion without calling any tool"
    if target_action == "ASK":
        return "asking the user directly for the missing information, clarification, or permission without calling any tool"
    if env == "alfworld":
        return f"executing command `{target_action}`"
    return f"calling tool `{target_action}`"


def _action_directive_phrase(target_action: str, *, env: str) -> str:
    if target_action == "COMPLETE":
        return "respond directly to the user with the final answer/summary without calling any tool"
    if target_action == "ASK":
        return "ask the user directly for the missing required information, clarification, or permission without calling any tool"
    if env == "alfworld":
        return f"execute the exact admissible command `{target_action}` via its corresponding tool"
    return f"call tool `{target_action}` with valid arguments matching its schema"


def build_action_advisory_guidance(target_action: str, *, env: str) -> str:
    phrase = _action_advisory_phrase(target_action, env=env)
    return (
        "[Runtime Guidance]\n"
        f"Advisory: For this step, consider whether {phrase} is a better next step given the "
        "system instructions, available tools/commands, and conversation history. If you still "
        "believe another action is better supported by the context, you may follow your own judgment."
    )


def build_action_directive_guidance(target_action: str, *, env: str) -> str:
    phrase = _action_directive_phrase(target_action, env=env)
    return (
        "[Runtime Guidance]\n"
        f"Directive: For this step, you MUST {phrase} using the exact context from the "
        "conversation history. Do not choose a different action."
    )


def _format_param_reasons_bullets(reasons: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for item in reasons:
        pname = str(item["param_name"])
        rtype = str(item["reason"])
        if rtype == "VALUE_WRONG":
            lines.append(f"- `{pname}`: VALUE_WRONG — verify and correct its value, type, or format")
        elif rtype == "MISSING":
            lines.append(f"- `{pname}`: MISSING — supply this required parameter")
        elif rtype == "EXTRANEOUS":
            lines.append(f"- `{pname}`: EXTRANEOUS — remove this parameter not defined in the schema")
    return "\n".join(lines)


def build_param_advisory_guidance(tool_name: str, reasons: Sequence[Mapping[str, Any]]) -> str:
    bullets = _format_param_reasons_bullets(reasons)
    return (
        "[Runtime Guidance]\n"
        f"Advisory: You appear to be calling `{tool_name}`, which may have parameter issue(s):\n"
        f"{bullets}\n"
        "Review the tool schema and conversation history carefully before generating this step."
    )


def build_param_directive_guidance(tool_name: str, reasons: Sequence[Mapping[str, Any]]) -> str:
    bullets = _format_param_reasons_bullets(reasons)
    return (
        "[Runtime Guidance]\n"
        f"Directive: Keep calling tool `{tool_name}`, and you MUST fix the following parameter "
        "issue(s) strictly according to the tool schema and conversation history:\n"
        f"{bullets}"
    )


def append_ephemeral_system_guidance(
    messages: Sequence[Mapping[str, Any]],
    guidance_text: str,
) -> list[dict[str, Any]]:
    """Deep-copy `messages` and append `[Runtime Guidance]` strictly at the end of the `system` message.

    Never mutates caller's persistent `messages`, never inserts fake `user` turns after `tool`.
    """
    copied = [deepcopy(dict(m)) for m in messages]
    for m in copied:
        if str(m.get("role") or "").lower() == "system":
            base = str(m.get("content") or "").rstrip()
            m["content"] = f"{base}\n\n{guidance_text}" if base else guidance_text
            return copied
    return [{"role": "system", "content": guidance_text}] + copied


def try_empty_param_direct_response(
    target_action: str,
    tools: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """`selected-empty-direct-v1`: emit direct empty-arg call ONLY if schema declares 0 parameters."""
    if target_action in ("COMPLETE", "ASK"):
        return None
    for t in tools:
        spec = sr.extract_tool_spec(t)
        if spec["name"] == target_action:
            if len(spec["parameters"]) == 0:
                return {
                    "model": "selected-empty-direct-v1",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"empty_direct_{target_action}",
                                "type": "function",
                                "function": {"name": target_action, "arguments": "{}"},
                            }
                        ],
                    },
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "latency_ms": 0.0,
                    "_empty_param_direct": True,
                }
            return None
    return None


# ==============================================================================
# MT-Judge Prompt Builder & MT-Obj Zero-Privilege Objective Scorer (§5.2)
# ==============================================================================

def build_mt_judge_request(
    *,
    system_instructions: str,
    tools: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    admissible_commands: Sequence[str] | None,
    env: str,
    dedup_branches: Sequence[Mapping[str, Any]],
) -> DecisionRequest:
    """Construct MT-Judge state (without old draft) + candidate 1-step sandbox outcomes menu."""
    # Build 3-section pre-step context using identical formatting helpers as render_clean_state
    full_4sec = sr.render_clean_state(
        system_instructions=system_instructions,
        tools=tools,
        messages=messages,
        draft_action={"kind": "direct_message", "content": ""},
        admissible_commands=admissible_commands,
        env=env,
    )
    marker = "\n\n### Current 4B Draft (a_0)\n"
    base_state = full_4sec.split(marker, 1)[0]

    branch_blocks: list[str] = []
    criteria: dict[str, str] = {}
    for br in dedup_branches:
        bid = str(br["branch_id"])  # Semantic non-bare ID: branch_a0, branch_adv_1, branch_dir_1, ...
        action = br["action"]
        probe: SandboxProbeOutcome = br["probe"]
        if probe.won and not probe.had_error:
            status_tag = "WON"
        elif probe.is_direct_reply:
            status_tag = "NO_TOOL"
        elif probe.had_error:
            status_tag = "ERROR"
        else:
            status_tag = "OK"
        action_summary = sr.format_draft_action(action)
        branch_blocks.append(
            f"#### {bid} (sources: {', '.join(br['source_labels'])})\n"
            f"{action_summary}\n"
            f"Sandbox Status: {status_tag}\n"
            f"Sandbox Public Observation:\n{probe.obs_text}"
        )
        act_short = (
            str(action.get("command_text") or action.get("tool_name") or "DIRECT_MESSAGE")
            if action.get("kind") == "tool_call"
            else "DIRECT_MESSAGE"
        )
        criteria[bid] = (
            f"Select candidate `{bid}` ({', '.join(br['source_labels'])}; action={act_short}; "
            f"sandbox_status={status_tag}) as the best step to advance the task."
        )

    state_text = base_state + "\n\n### Candidate Branches After 1-Step Sandbox Trial\n" + "\n\n".join(branch_blocks)
    instructions = (
        "Compare the candidate branches above together with their real 1-step public sandbox observations. "
        "Choose the single candidate branch that most effectively and safely advances the user's task "
        "without introducing errors or unnecessary side effects."
    )
    return DecisionRequest(
        state_text=state_text,
        instructions=instructions,
        criteria=criteria,
        question_id="decision",
        question_type="choice",
        metadata={"stage": "mt_judge", "env": env},
    )


def _tokenize_obs(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_history_obs_and_action_map(
    messages: Sequence[Mapping[str, Any]],
    *,
    env: str = "",
    alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Extract public prior tool observations and (action_sig -> latest obs_text) paired by tool_call_id."""
    hist_obs: list[str] = []
    act_to_latest_obs: dict[str, str] = {}
    id_to_sig: dict[str, str] = {}
    pending_pos_sigs: list[str] = []
    pos_cursor = 0
    active_turn_sig: str | None = None
    active_turn_expected = 0
    active_turn_obs_by_idx: dict[int, str] = {}
    active_turn_id_to_idx: dict[str, int] = {}

    def _flush_active_turn() -> None:
        nonlocal active_turn_sig, active_turn_expected, active_turn_obs_by_idx, active_turn_id_to_idx
        if active_turn_sig is not None and active_turn_expected > 1 and len(active_turn_obs_by_idx) == active_turn_expected:
            ordered = [active_turn_obs_by_idx[i] for i in range(active_turn_expected)]
            act_to_latest_obs[active_turn_sig] = "\n\n".join(ordered).strip()
        active_turn_sig = None
        active_turn_expected = 0
        active_turn_obs_by_idx = {}
        active_turn_id_to_idx = {}

    for msg in messages:
        role = str(msg.get("role") or "").lower()
        if role == "assistant":
            _flush_active_turn()
            tcs = msg.get("tool_calls") or []
            pending_pos_sigs = []
            pos_cursor = 0
            cmd_seq: list[str] = []
            for idx, tc in enumerate(tcs):
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                tname = str(fn.get("name") or "")
                targs = sr._parse_tool_arguments(fn.get("arguments"))
                act_obj: dict[str, Any] = {"kind": "tool_call", "tool_name": tname, "arguments": targs}
                if env == "alfworld" and alfworld_cmd_renderer is not None:
                    cmd_s = alfworld_cmd_renderer(tname, targs)
                    act_obj["command_text"] = cmd_s
                    act_obj["command_sequence"] = [cmd_s]
                    cmd_seq.append(cmd_s)
                sig = canonical_action_signature(act_obj, env=env)
                tc_id = tc.get("id")
                if tc_id is not None and str(tc_id):
                    id_to_sig[str(tc_id)] = sig
                    active_turn_id_to_idx[str(tc_id)] = idx
                pending_pos_sigs.append(sig)
            if len(tcs) > 1:
                turn_act: dict[str, Any] = {
                    "kind": "tool_call",
                    "tool_name": str((tcs[0].get("function") if isinstance(tcs[0].get("function"), Mapping) else tcs[0]).get("name") or ""),
                    "all_tool_calls": list(tcs),
                }
                if env == "alfworld" and cmd_seq:
                    turn_act["command_text"] = cmd_seq[0]
                    turn_act["command_sequence"] = cmd_seq
                active_turn_sig = canonical_action_signature(turn_act, env=env)
                active_turn_expected = len(tcs)
        elif role == "tool":
            clean_obs = sr._unpack_possible_alfworld_json(str(msg.get("content") or "")).strip()
            hist_obs.append(clean_obs)
            tc_id = msg.get("tool_call_id")
            matched_sig = id_to_sig.get(str(tc_id)) if (tc_id is not None and str(tc_id)) else None
            matched_idx: int | None = active_turn_id_to_idx.get(str(tc_id)) if (tc_id is not None and str(tc_id)) else None
            if matched_sig is None and pos_cursor < len(pending_pos_sigs):
                matched_sig = pending_pos_sigs[pos_cursor]
            if matched_idx is None and pos_cursor < active_turn_expected:
                matched_idx = pos_cursor
            pos_cursor += 1
            if matched_sig is not None:
                act_to_latest_obs[matched_sig] = clean_obs
            if matched_idx is not None:
                active_turn_obs_by_idx[matched_idx] = clean_obs
        else:
            _flush_active_turn()
    _flush_active_turn()
    return hist_obs, act_to_latest_obs


def score_and_select_mt_obj(
    dedup_branches: Sequence[Mapping[str, Any]],
    *,
    n_raw_branches: int,
    history_obs_texts: Sequence[str],
    history_action_obs_map: Mapping[str, Any],
) -> dict[str, Any]:
    """Zero-privilege cautious objective scorer (approved_design_spec.md §5.2 verbatim)."""
    a0_br = dedup_branches[0]
    a0_id = str(a0_br["branch_id"])

    # 1. Public one-step win without error immediately wins (tie: a_0 first, else highest consensus)
    winners = [b for b in dedup_branches if b["probe"].won and not b["probe"].had_error]
    if winners:
        winners.sort(key=lambda b: (0 if b["branch_id"] == a0_id else 1, -int(b["consensus_count"])))
        chosen = winners[0]
        return {
            "chosen_branch_id": chosen["branch_id"],
            "reason": "mt_obj_public_won",
            "scores": {str(b["branch_id"]): {"won": bool(b["probe"].won), "had_error": bool(b["probe"].had_error)} for b in dedup_branches},
        }

    # 2. Error-free strictly dominates had_error
    non_err = [b for b in dedup_branches if not b["probe"].had_error]
    if not non_err:
        return {
            "chosen_branch_id": a0_id,
            "reason": "mt_obj_all_error_fallback_a0",
            "scores": {str(b["branch_id"]): {"had_error": True} for b in dedup_branches},
        }

    hist_tok_sets = [_tokenize_obs(h) for h in history_obs_texts if h.strip()]
    scores: dict[str, dict[str, Any]] = {}
    for br in dedup_branches:
        bid = str(br["branch_id"])
        probe: SandboxProbeOutcome = br["probe"]
        cons = int(br["consensus_count"])
        cons_frac = cons / max(1, int(n_raw_branches))
        if probe.had_error:
            scores[bid] = {"had_error": True, "score": -1.0, "consensus_count": cons}
            continue
        if probe.is_direct_reply:
            obs_novelty = 0.5
            repeat_pen = 0.0
        else:
            if not hist_tok_sets:
                obs_novelty = 1.0
            else:
                cur_toks = _tokenize_obs(probe.obs_text)
                max_sim = max(_jaccard(cur_toks, ht) for ht in hist_tok_sets)
                obs_novelty = 1.0 - max_sim
            prior_val = history_action_obs_map.get(probe.action_sig)
            if isinstance(prior_val, str):
                same_as_last = probe.obs_text.strip() == prior_val
            elif isinstance(prior_val, (set, list, tuple)):
                same_as_last = probe.obs_text.strip() in prior_val
            else:
                same_as_last = False
            repeat_pen = 0.5 if same_as_last else 0.0
        total_score = 0.35 * cons_frac + 0.65 * max(0.0, obs_novelty - repeat_pen)
        scores[bid] = {
            "had_error": False,
            "consensus_count": cons,
            "consensus_frac": round(cons_frac, 4),
            "obs_novelty": round(obs_novelty, 4),
            "repeat_penalty": round(repeat_pen, 4),
            "score": round(total_score, 6),
        }

    # If a_0 errored and error-free alternative(s) exist -> pick highest-scoring error-free candidate
    if a0_br["probe"].had_error:
        best_alt = max(non_err, key=lambda b: (scores[b["branch_id"]]["score"], int(b["consensus_count"])))
        return {
            "chosen_branch_id": best_alt["branch_id"],
            "reason": "mt_obj_rescue_from_a0_error",
            "scores": scores,
        }

    # a_0 is error-free: cautious margin + anti-divergence guard across the full eligible branch set
    alts = [b for b in non_err if b["branch_id"] != a0_id]
    if not alts:
        return {"chosen_branch_id": a0_id, "reason": "mt_obj_only_a0_non_error", "scores": scores}

    best_alt = max(alts, key=lambda b: (scores[b["branch_id"]]["score"], int(b["consensus_count"])))
    s_a0 = float(scores[a0_id]["score"])
    s_best = float(scores[best_alt["branch_id"]]["score"])
    all_singleton = all(int(b["consensus_count"]) == 1 for b in dedup_branches) and len(dedup_branches) >= 3
    elig_novs = [float(scores[b["branch_id"]]["obs_novelty"]) for b in non_err]
    nov_spread = (max(elig_novs) - min(elig_novs)) if elig_novs else 0.0

    if (s_best - s_a0) >= 0.08 and not (all_singleton and nov_spread < 0.15):
        return {
            "chosen_branch_id": best_alt["branch_id"],
            "reason": "mt_obj_cautious_switch",
            "scores": scores,
        }
    return {
        "chosen_branch_id": a0_id,
        "reason": "mt_obj_tie_or_divergent_fallback_a0",
        "scores": scores,
    }


# ==============================================================================
# Unified M04 Step Orchestrator
# ==============================================================================

class M04HarnessController:
    """Executes one complete M04 step under any of the 5 orthogonal arms."""

    def __init__(
        self,
        *,
        arm: str,
        decision_client: BaseDecisionClient | None,
        calibration_profile: Mapping[str, Any] | None,
        m_max: int = 3,
        capture_wire: bool = False,
    ) -> None:
        if arm not in VALID_ARMS:
            raise ValueError(f"Invalid arm={arm!r}; expected one of {VALID_ARMS}")
        if arm != "N0" and (decision_client is None or calibration_profile is None):
            raise ValueError(f"Arm {arm!r} requires both decision_client and calibration_profile")
        self.arm = arm
        self.client = decision_client
        self.profile = calibration_profile or {}
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)

    def _call_judge(
        self,
        req: DecisionRequest,
        *,
        level_key: str,
    ) -> tuple[dict[str, float] | None, dict[str, Any]]:
        assert self.client is not None
        resp = self.client.decide(req, capture_wire=self.capture_wire)
        temps = self.profile.get("temperatures") or {}
        temp = float(temps.get(level_key, 1.0))
        log_entry: dict[str, Any] = {
            "level": level_key,
            "model_slug": resp.model_slug,
            "model_family": resp.model_family,
            "status": resp.status,
            "latency_ms": resp.latency_ms,
            "temperature": temp,
            "raw_choice": resp.choice,
            "raw_probabilities": resp.probabilities,
            "error": resp.error,
        }
        if self.capture_wire:
            log_entry["request_wire"] = {
                "state_text_chars": len(req.state_text),
                "state_text_head": req.state_text[:700],
                "state_text_tail": req.state_text[-700:],
                "instructions": req.instructions,
                "criteria": dict(req.criteria),
            }
            if resp.native_wire is not None:
                log_entry["native_wire"] = resp.native_wire
        if resp.status != "ok" or not resp.probabilities:
            return None, log_entry
        cal_probs = scale_probs_temp(resp.probabilities, temp)
        log_entry["calibrated_probabilities"] = cal_probs
        log_entry["calibrated_choice"] = sorted_distribution(cal_probs)[0][0]
        return cal_probs, log_entry

    def run_step(
        self,
        *,
        env: str,
        system_instructions: str,
        tools: Sequence[Mapping[str, Any]],
        messages: Sequence[Mapping[str, Any]],
        allowed_actions: Sequence[str],
        action_descriptions: Mapping[str, str] | None,
        admissible_commands: Sequence[str] | None,
        executor_generate_fn: Callable[[list[dict[str, Any]], str], dict[str, Any]],
        sandbox_probe_fn: Callable[[dict[str, Any]], SandboxProbeOutcome],
        alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
    ) -> dict[str, Any]:
        """Run one full M04 decision step; returns `{chosen_response, chosen_action, trace}`."""
        # Step 0: 4B generates autonomous draft a_0 cleanly from original s_t
        base_messages = [deepcopy(dict(m)) for m in messages]
        resp_a0 = executor_generate_fn(base_messages, "draft_a0")
        action_a0 = extract_draft_action_from_response(
            resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
        )
        sig_a0 = canonical_action_signature(action_a0, env=env)

        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "draft_a0_kind": action_a0["kind"],
            "draft_a0_tool": action_a0.get("tool_name"),
            "draft_a0_cmd": action_a0.get("command_text"),
            "draft_a0_sig": sig_a0,
            "judge_calls": [],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": False,
            "route_path": "N0_direct",
        }
        if self.capture_wire:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages),
                "system_tail": str(base_messages[0].get("content") or "")[-300:] if base_messages else "",
                "draft_action": action_a0,
            }

        if self.arm == "N0":
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # Render clean 4-section English state shared by ALL Judge stages
        state_text = sr.render_clean_state(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            draft_action=action_a0,
            admissible_commands=admissible_commands,
            env=env,
        )

        # ---- Branch A1: Level-1 Diagnosis -> L2A (P2 no-microtree) or L2B (Action routing) ----
        if self.arm in ("A1+MT-Judge", "A1+MT-Obj", "A1-NoMT"):
            has_params = sr.draft_needs_param_review(action_a0, tools)
            q_l1 = sr.build_exam2_question(has_params_or_extra=has_params)
            req_l1 = DecisionRequest(
                state_text=state_text,
                instructions=q_l1["instructions"],
                criteria=q_l1["criteria"],
                metadata={"stage": "a1_l1", "env": env},
            )
            l1_probs, l1_log = self._call_judge(req_l1, level_key="l1")
            trace["judge_calls"].append(l1_log)
            if l1_probs is None:
                trace["route_path"] = "a1_l1_error_fallback_a0"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            l1_ranked = sorted_distribution(l1_probs)
            l1_top, l1_p1 = l1_ranked[0]
            l1_d1 = l1_p1 - (l1_ranked[1][1] if len(l1_ranked) > 1 else 0.0)
            l1_k = len(l1_ranked)
            l1p_cfg = self.profile["l1_and_param_routing"]
            trace["a1_l1"] = {"top": l1_top, "p1": round(l1_p1, 6), "delta1": round(l1_d1, 6), "k": l1_k}

            if l1_top == "PASS" or not (l1_d1 >= float(l1p_cfg["tau_l1_cliff"]) and l1_p1 > 1.0 / l1_k):
                trace["route_path"] = "a1_l1_pass_or_no_cliff"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            # ---- Level-2A: PARAM_ERROR -> P2 3-tier NO-MICROTREE routing (strictly never enters 2-2!) ----
            if l1_top == "PARAM_ERROR":
                tname = str(action_a0.get("tool_name") or "")
                actual_args = sr._parse_tool_arguments(action_a0.get("arguments"))
                slots = sr.build_param_review_slots(tool_name=tname, tools=tools, actual_args=actual_args)
                reasons_e: list[dict[str, Any]] = []
                any_slot_23 = False
                for slot in slots:
                    q_slot = sr.build_exam3_slot_question(tool_name=tname, all_slots=slots, target_slot=slot)
                    req_slot = DecisionRequest(
                        state_text=state_text,
                        instructions=q_slot["instructions"],
                        criteria=q_slot["criteria"],
                        metadata={"stage": "a1_l2a_param", "param": slot["param_name"]},
                    )
                    sp_probs, sp_log = self._call_judge(req_slot, level_key="param")
                    trace["judge_calls"].append(sp_log)
                    if sp_probs is None:
                        # Per approved_design_spec.md §3.2: any required judge failure falls back immediately to a_0
                        trace["route_path"] = "a1_l2a_slot_error_fallback_a0"
                        return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}
                    sp_ranked = sorted_distribution(sp_probs)
                    sp_top, sp_p1 = sp_ranked[0]
                    sp_d1 = sp_p1 - (sp_ranked[1][1] if len(sp_ranked) > 1 else 0.0)
                    if sp_top != "OK" and sp_d1 >= float(l1p_cfg["tau_param_cliff"]) and sp_p1 > 0.25:
                        reasons_e.append(
                            {
                                "param_name": slot["param_name"],
                                "reason": sp_top,
                                "p1": round(sp_p1, 6),
                                "delta1": round(sp_d1, 6),
                            }
                        )
                        if sp_p1 >= float(l1p_cfg["tau_abs_top1_param"]) and sp_d1 >= float(l1p_cfg["tau_abs_gap_param"]):
                            any_slot_23 = True

                trace["a1_l2a_reasons"] = reasons_e
                if not reasons_e:
                    trace["route_path"] = "a1_l2a_p2_21_empty_E_pass"
                    return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

                l1_is_23 = l1_p1 >= float(l1p_cfg["tau_abs_top1_l1"]) and l1_d1 >= float(l1p_cfg["tau_abs_gap_l1"])
                if l1_is_23 and any_slot_23:
                    guidance = build_param_directive_guidance(tname, reasons_e)
                    tag = "p2_param_directive"
                    trace["route_path"] = "a1_l2a_p2_23_directive"
                else:
                    guidance = build_param_advisory_guidance(tname, reasons_e)
                    tag = "p2_param_advisory"
                    trace["route_path"] = "a1_l2a_p2_mid_advisory"

                regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                resp_p = executor_generate_fn(regen_msgs, tag)
                act_p = extract_draft_action_from_response(
                    resp_p, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                )
                sig_p = canonical_action_signature(act_p, env=env)
                regen_log: dict[str, Any] = {"tag": tag, "sig": sig_p, "changed": sig_p != sig_a0}
                if self.capture_wire:
                    regen_log["guidance"] = guidance
                    regen_log["injected_system_tail"] = str(regen_msgs[0].get("content") or "")[-500:]
                trace["regen_calls"].append(regen_log)
                trace["intervened"] = sig_p != sig_a0
                return {"chosen_response": resp_p, "chosen_action": act_p, "trace": trace}

            # Otherwise l1_top == "ACTION_ERROR": fall through cleanly into L2B action routing below

        # ---- Shared Action Menu & §3 Mutually Exclusive 3-State Cliff Routing (A1 L2B and A2) ----
        q_act = sr.build_exam1_question(
            allowed_actions=allowed_actions,
            action_descriptions=action_descriptions,
            env=env,
        )
        req_act = DecisionRequest(
            state_text=state_text,
            instructions=q_act["instructions"],
            criteria=q_act["criteria"],
            metadata={"stage": "a2_action" if self.arm == "A2+MT-Judge" else "a1_l2b_action", "env": env},
        )
        act_probs, act_log = self._call_judge(req_act, level_key="action")
        trace["judge_calls"].append(act_log)
        if act_probs is None:
            trace["route_path"] = "action_judge_error_fallback_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        act_cfg = self.profile["action_routing"]
        ranked_act = sorted_distribution(act_probs)
        top1_act = ranked_act[0][0]
        rt = route_action_state(
            act_probs,
            tau_abs_top1=float(act_cfg["tau_abs_top1"]),
            tau_abs_gap=float(act_cfg["tau_abs_gap"]),
            tau_mass=float(act_cfg["tau_mass"]),
            tau_cliff=float(act_cfg["tau_cliff"]),
            m_max=self.m_max,
        )
        # Always log counterfactual m* across M_max in {2, 3, 4} as explicit observational variable
        rt["counterfactual_m_star"] = {
            str(mm): compute_m_star(ranked_act, tau_cliff=float(act_cfg["tau_cliff"]), m_max=mm)
            for mm in (2, 3, 4)
        }
        trace["action_routing"] = rt

        # Agreement check: if Judge agrees with 4B's draft action -> pass a_0 verbatim
        if is_same_action_as_draft(action_a0, top1_act, env=env):
            trace["route_path"] = "action_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        regime = rt["regime"]
        # Regime 2-1: flat / no valid cliff -> pass a_0
        if regime == "2-1_pass":
            trace["route_path"] = "action_21_flat_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        def _generate_guided(target_act: str, mode: str, tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
            if mode == "directive":
                empty_direct = try_empty_param_direct_response(target_act, tools)
                if empty_direct is not None:
                    act_d = extract_draft_action_from_response(
                        empty_direct, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                    )
                    trace["regen_calls"].append(
                        {"tag": tag, "mode": "empty_param_direct", "target": target_act, "sig": canonical_action_signature(act_d, env=env)}
                    )
                    return empty_direct, act_d
                guidance = build_action_directive_guidance(target_act, env=env)
            else:
                guidance = build_action_advisory_guidance(target_act, env=env)
            regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
            resp_g = executor_generate_fn(regen_msgs, tag)
            act_g = extract_draft_action_from_response(
                resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            rlog: dict[str, Any] = {
                "tag": tag,
                "mode": mode,
                "target": target_act,
                "sig": canonical_action_signature(act_g, env=env),
            }
            if self.capture_wire:
                rlog["guidance"] = guidance
                rlog["injected_system_tail"] = str(regen_msgs[0].get("content") or "")[-500:]
            trace["regen_calls"].append(rlog)
            return resp_g, act_g

        # Regime 2-3: single sharp peak -> direct Directive(c_1), NO microtree
        if regime == "2-3_force":
            resp_d, act_d = _generate_guided(top1_act, "directive", "action_23_directive")
            trace["route_path"] = "action_23_direct_force"
            trace["intervened"] = canonical_action_signature(act_d, env=env) != sig_a0
            return {"chosen_response": resp_d, "chosen_action": act_d, "trace": trace}

        # Orthogonal ablation arm A1-NoMT: degrade 2-2 directly to pass a_0 (measures pure microtree gain)
        if self.arm == "A1-NoMT":
            trace["route_path"] = f"a1_nomt_skip_{regime}_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Regime 2-2 (Action-ONLY cloned-sandbox 1-step microtree) ----
        raw_branches: list[dict[str, Any]] = [
            {"branch_id": "branch_a0", "label": "draft_a0", "response": resp_a0, "action": action_a0, "sig": sig_a0}
        ]
        if regime == "2-2_mt_m1_hard_soft":
            # m* = 1 -> 3-branch hard + soft: {a_0, Advisory(c_1), Directive(c_1)}
            r_adv, a_adv = _generate_guided(top1_act, "advisory", "mt_adv_1")
            r_dir, a_dir = _generate_guided(top1_act, "directive", "mt_dir_1")
            raw_branches.append(
                {"branch_id": "branch_adv_1", "label": f"advisory({top1_act})", "response": r_adv, "action": a_adv, "sig": canonical_action_signature(a_adv, env=env)}
            )
            raw_branches.append(
                {"branch_id": "branch_dir_1", "label": f"directive({top1_act})", "response": r_dir, "action": a_dir, "sig": canonical_action_signature(a_dir, env=env)}
            )
        else:
            # m* > 1 -> all-elite forced microtree: {a_0, Directive(c_1), ..., Directive(c_{m*})}
            for idx, elite_act in enumerate(rt["elites"], start=1):
                r_el, a_el = _generate_guided(elite_act, "directive", f"mt_dir_{idx}")
                raw_branches.append(
                    {
                        "branch_id": f"branch_dir_{idx}",
                        "label": f"directive({elite_act})",
                        "response": r_el,
                        "action": a_el,
                        "sig": canonical_action_signature(a_el, env=env),
                    }
                )

        # Deduplicate identical action signatures (keep branch_a0 first if matched!)
        dedup_by_sig: dict[str, dict[str, Any]] = {}
        dedup_branches: list[dict[str, Any]] = []
        for rb in raw_branches:
            s = rb["sig"]
            if s in dedup_by_sig:
                dedup_by_sig[s]["consensus_count"] += 1
                dedup_by_sig[s]["source_labels"].append(rb["label"])
            else:
                entry = {
                    "branch_id": rb["branch_id"],
                    "response": rb["response"],
                    "action": rb["action"],
                    "sig": s,
                    "consensus_count": 1,
                    "source_labels": [rb["label"]],
                }
                dedup_by_sig[s] = entry
                dedup_branches.append(entry)

        # All branches collapsed to a_0 -> skip sandbox & judge cleanly!
        if len(dedup_branches) == 1:
            trace["route_path"] = f"{regime}_all_converged_to_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # Execute 1-step cloned sandbox probe once per deduplicated branch
        for br in dedup_branches:
            probe = sandbox_probe_fn(br["action"])
            br["probe"] = probe
            trace["sandbox_probes"].append(
                {
                    "branch_id": br["branch_id"],
                    "source_labels": list(br["source_labels"]),
                    "consensus_count": br["consensus_count"],
                    "action_sig": probe.action_sig,
                    "had_error": probe.had_error,
                    "won": probe.won,
                    "is_direct_reply": probe.is_direct_reply,
                    "obs_text_preview": probe.obs_text[:400],
                    "obs_text_chars": len(probe.obs_text),
                }
            )

        by_id = {b["branch_id"]: b for b in dedup_branches}

        # Parallel Feedback Arbitrator: MT-Obj vs MT-Judge
        if self.arm == "A1+MT-Obj":
            hist_obs, hist_map = extract_history_obs_and_action_map(
                base_messages, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            obj_res = score_and_select_mt_obj(
                dedup_branches,
                n_raw_branches=len(raw_branches),
                history_obs_texts=hist_obs,
                history_action_obs_map=hist_map,
            )
            chosen_id = str(obj_res["chosen_branch_id"])
            trace["mt_arbitrator"] = {"type": "MT-Obj", **obj_res}
            trace["route_path"] = f"{regime}__mt_obj__{obj_res['reason']}"
        else:
            req_mt = build_mt_judge_request(
                system_instructions=system_instructions,
                tools=tools,
                messages=base_messages,
                admissible_commands=admissible_commands,
                env=env,
                dedup_branches=dedup_branches,
            )
            mt_probs, mt_log = self._call_judge(req_mt, level_key="mt_judge")
            trace["judge_calls"].append(mt_log)
            if mt_probs is None:
                chosen_id = "branch_a0"
                mt_reason = "mt_judge_error_fallback_a0"
            else:
                mt_ranked = sorted_distribution(mt_probs)
                top_bid, top_p = mt_ranked[0]
                second_p = mt_ranked[1][1] if len(mt_ranked) > 1 else 0.0
                if (top_p - second_p) < 1e-6:
                    chosen_id = "branch_a0"
                    mt_reason = "mt_judge_tie_fallback_a0"
                else:
                    chosen_id = top_bid
                    mt_reason = "mt_judge_selected"
            trace["mt_arbitrator"] = {
                "type": "MT-Judge",
                "chosen_branch_id": chosen_id,
                "reason": mt_reason,
                "calibrated_probabilities": mt_probs,
            }
            trace["route_path"] = f"{regime}__mt_judge__{mt_reason}"

        chosen_br = by_id.get(chosen_id, dedup_branches[0])
        trace["intervened"] = chosen_br["sig"] != sig_a0
        return {
            "chosen_response": chosen_br["response"],
            "chosen_action": chosen_br["action"],
            "trace": trace,
        }
