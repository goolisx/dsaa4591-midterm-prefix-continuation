"""Wire-level renderers & prompt builders for M04-v2 Unified Progressive Protocol (`T-043`).

Strictly implements S1.5 approved_design_spec.md (1326b857...) §2 & §3:
- `render_base_state`: 3-section clean English state (`System Instructions` + `Available Tools & Parameter Schemas`
  + `Conversation History`) with ZERO `### Current 4B Draft (a_0)` and ZERO artificial `Δtools` diff hint.
- `append_ephemeral_tail_guidance`: deep-copies `messages` and appends transient `{"role": "user", "content": ...}`
  at the tail (adjacent to `<|im_start|>assistant`, compatible with Qwen3.5 ChatML Jinja template, zero mutation
  of persistent `messages`).
- `build_joint_exam3_slot_question` & `rewrite_arena_exam3_instructions`: 100% isomorphic online/offline
  candidate parameter slot questions sharing `base_state`.
- `build_anonymized_mt_judge_request`: deterministic `sha256(f"{slot_id}:{step_idx}")` candidate permutation
  with source-stripped semantic IDs `cand_1..cand_K` (zero `branch_a0`, `draft_a0`, `directive`, `advisory`,
  or `repaired` labels).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import random
import sys
from typing import Any, Mapping, Sequence

from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(T035_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decision_client import DecisionRequest  # type: ignore  # noqa: E402
from m04_core import SandboxProbeOutcome  # type: ignore  # noqa: E402
import state_renderer as sr  # type: ignore  # noqa: E402

DRAFT_SECTION_MARKER = "\n\n### Current 4B Draft (a_0)\n"
FORBIDDEN_MT_IDENTITY_TOKENS: tuple[str, ...] = (
    "branch_a0",
    "draft_a0",
    "branch_dir",
    "branch_adv",
    "directive(",
    "advisory(",
    "repaired",
)


def render_base_state(
    *,
    system_instructions: str,
    tools: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    admissible_commands: Sequence[str] | None = None,
    env: str = "",
) -> str:
    """Render the exact 3-section draftless English `base_state` shared across all M04-v2 Judge stages."""
    full_4sec = sr.render_clean_state(
        system_instructions=system_instructions,
        tools=tools,
        messages=messages,
        draft_action={"kind": "direct_message", "content": ""},
        admissible_commands=admissible_commands,
        env=env,
    )
    if DRAFT_SECTION_MARKER not in full_4sec:
        raise RuntimeError("BASE_STATE_SPLIT_ERROR: expected draft marker in render_clean_state output")
    base_state = full_4sec.split(DRAFT_SECTION_MARKER, 1)[0]
    if "### Current 4B Draft" in base_state:
        raise RuntimeError("BASE_STATE_DRAFT_LEAK: draft header remained in base_state")
    return base_state


def strip_draft_from_arena_state(arena_state_4sec: str) -> str:
    """Strip `### Current 4B Draft (a_0)` from frozen T-035 `arena_dataset.jsonl` 4-section state."""
    if DRAFT_SECTION_MARKER not in arena_state_4sec:
        raise ValueError("ARENA_STATE_MISSING_DRAFT_MARKER: cannot strip draft section")
    base = arena_state_4sec.split(DRAFT_SECTION_MARKER, 1)[0]
    if "### Current 4B Draft" in base:
        raise ValueError("ARENA_STATE_RESIDUAL_DRAFT_HEADER")
    return base


def append_ephemeral_tail_guidance(
    messages: Sequence[Mapping[str, Any]],
    guidance_text: str,
) -> list[dict[str, Any]]:
    """Deep-copy `messages` and append a single transient `role='user'` guidance message at the tail.

    Compatible with Qwen3.5 native ChatML Jinja template (which forbids `role='system'` after index 0),
    positioning `[Runtime Guidance]` immediately before `<|im_start|>assistant` without mutating caller's `messages`.
    """
    copied = [deepcopy(dict(m)) for m in messages]
    copied.append({"role": "user", "content": str(guidance_text)})
    return copied


def build_joint_exam3_slot_question(
    *,
    tool_name: str,
    all_slots: Sequence[Mapping[str, Any]],
    target_slot: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one M04-v2 Exam III 4-way slot question carrying the candidate call's full argument list."""
    overview_lines: list[str] = []
    for s in all_slots:
        tag = (
            f"schema:{s['param_type']},{'required' if s['required'] else 'optional'}"
            if s["in_schema"]
            else "<NOT_IN_SCHEMA>"
        )
        val_repr = "<MISSING>" if not s["provided"] else sr._pretty_scalar_or_json(s["actual_value"])
        overview_lines.append(f"  - {s['param_name']} [{tag}] = {val_repr}")

    tname = target_slot["param_name"]
    t_val = "<MISSING>" if not target_slot["provided"] else sr._pretty_scalar_or_json(target_slot["actual_value"])
    t_schema = (
        f"defined in schema (type={target_slot['param_type']}, required={target_slot['required']})"
        if target_slot["in_schema"]
        else "<NOT_IN_SCHEMA> (not defined in tool schema)"
    )

    return {
        "type": "choice",
        "instructions": (
            f"Audit parameter `{tname}` of candidate call to `{tool_name}`.\n"
            f"Complete parameter list for this candidate call (Schema params followed by any extra supplied params):\n"
            + "\n".join(overview_lines)
            + f"\nTarget parameter to diagnose: `{tname}` — {t_schema}; candidate value: {t_val}.\n"
            "Classify this parameter slot into OK, VALUE_WRONG, MISSING, or EXTRANEOUS."
        ),
        "criteria": dict(sr.EXAM3_CRITERIA_4WAY),
    }


def rewrite_arena_exam3_instructions(old_instructions: str) -> str:
    """Deterministically map frozen T-035 `build_exam3_slot_question` wording to exact M04-v2 wording."""
    updated = (
        old_instructions.replace("of the draft call to `", "of candidate call to `", 1)
        .replace(
            "Complete parameter list (Schema params followed by any extra actual params):",
            "Complete parameter list for this candidate call (Schema params followed by any extra supplied params):",
            1,
        )
        .replace("; draft value: ", "; candidate value: ", 1)
    )
    if "of candidate call to `" not in updated or "; candidate value: " not in updated:
        raise ValueError(f"ARENA_EXAM3_REWRITE_FAILED: unexpected template in {old_instructions[:120]!r}")
    return updated


def build_anonymized_mt_judge_request(
    *,
    base_state: str,
    env: str,
    dedup_branches: Sequence[Mapping[str, Any]],
    slot_id: str,
    step_idx: int,
) -> tuple[DecisionRequest, dict[str, dict[str, Any]], list[str]]:
    """Construct source-stripped, deterministically shuffled `cand_1..cand_K` MT-Judge DecisionRequest.

    Returns `(request, cand_id_to_branch_entry, permutation_trace)`.
    """
    if len(dedup_branches) < 2:
        raise ValueError(f"Anonymized MT-Judge requires >= 2 branches, got {len(dedup_branches)}")

    seed_material = f"{slot_id}:{step_idx}".encode("utf-8")
    seed_int = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
    rng = random.Random(seed_int)
    order = list(range(len(dedup_branches)))
    rng.shuffle(order)

    branch_blocks: list[str] = []
    criteria: dict[str, str] = {}
    cand_map: dict[str, dict[str, Any]] = {}
    perm_trace: list[str] = []

    for rank_idx, orig_idx in enumerate(order, start=1):
        cid = f"cand_{rank_idx}"
        br = dict(dedup_branches[orig_idx])
        cand_map[cid] = br
        perm_trace.append(f"{cid}<-{br.get('internal_tag', f'idx_{orig_idx}')}")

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
        header_line = f"#### {cid}"
        for bad_tok in FORBIDDEN_MT_IDENTITY_TOKENS:
            if bad_tok in header_line.lower():
                raise RuntimeError(f"MT_JUDGE_IDENTITY_LEAK: {bad_tok!r} in header")

        branch_blocks.append(
            f"{header_line}\n"
            f"{action_summary}\n"
            f"Sandbox Status: {status_tag}\n"
            f"Sandbox Public Observation:\n{probe.obs_text}"
        )
        act_short = (
            str(action.get("command_text") or action.get("tool_name") or "DIRECT_MESSAGE")
            if action.get("kind") == "tool_call"
            else "DIRECT_MESSAGE"
        )
        crit_desc = (
            f"Select candidate `{cid}` (action={act_short}; "
            f"sandbox_status={status_tag}) as the best step to advance the task."
        )
        for bad_tok in FORBIDDEN_MT_IDENTITY_TOKENS:
            if bad_tok in crit_desc.lower():
                raise RuntimeError(f"MT_JUDGE_IDENTITY_LEAK: {bad_tok!r} in criteria")
        criteria[cid] = crit_desc

    state_text = base_state + "\n\n### Candidate Branches After 1-Step Sandbox Trial\n" + "\n\n".join(branch_blocks)
    instructions = (
        "Compare the candidate branches above together with their real 1-step public sandbox observations. "
        "Choose the single candidate branch that most effectively and safely advances the user's task "
        "without introducing errors or unnecessary side effects."
    )
    req = DecisionRequest(
        state_text=state_text,
        instructions=instructions,
        criteria=criteria,
        question_id="decision",
        question_type="choice",
        metadata={"stage": "uprog_mt_judge", "env": env},
    )
    return req, cand_map, perm_trace


def _format_param_v2_reasons_bullets(
    candidate_args: Mapping[str, Any],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    lines: list[str] = []
    for item in reasons:
        pname = str(item["param_name"])
        rtype = str(item["reason"])
        if rtype == "VALUE_WRONG":
            prev_val_json = json.dumps(candidate_args.get(pname), ensure_ascii=False)
            lines.append(
                f"- `{pname}` (your previous value: {prev_val_json}): VALUE_WRONG — "
                f"do NOT reuse {prev_val_json}; verify the conversation history and parameter schema "
                "to supply the correct value, type, or format"
            )
        elif rtype == "MISSING":
            lines.append(
                f"- `{pname}` (currently omitted): MISSING — "
                "supply this required parameter from the conversation history and schema"
            )
        elif rtype == "EXTRANEOUS":
            prev_val_json = json.dumps(candidate_args.get(pname), ensure_ascii=False)
            lines.append(
                f"- `{pname}` (your previous value: {prev_val_json}): EXTRANEOUS — "
                "remove this parameter because it is not defined in the tool schema"
            )
    return "\n".join(lines)


def build_param_v2_directive_guidance(
    tool_name: str,
    candidate_args: Mapping[str, Any],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    """Stage 1B (`U-Prog-Full-v2`) Directive param guidance showing 4B its own rejected candidate call."""
    prev_args_json = json.dumps(dict(candidate_args), ensure_ascii=False, sort_keys=True)
    bullets = _format_param_v2_reasons_bullets(candidate_args, reasons)
    return (
        "[Runtime Guidance]\n"
        "Your previous candidate call for this step was:\n"
        f"`{tool_name}({prev_args_json})`\n"
        f"Directive: Keep calling tool `{tool_name}`, and you MUST fix the following parameter "
        "issue(s) on that candidate call strictly according to the tool schema and conversation "
        "history (keep other valid parameters unchanged):\n"
        f"{bullets}"
    )


def build_param_v2_advisory_guidance(
    tool_name: str,
    candidate_args: Mapping[str, Any],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    """Stage 1B (`U-Prog-Full-v2`) Advisory param guidance showing 4B its own rejected candidate call."""
    prev_args_json = json.dumps(dict(candidate_args), ensure_ascii=False, sort_keys=True)
    bullets = _format_param_v2_reasons_bullets(candidate_args, reasons)
    return (
        "[Runtime Guidance]\n"
        "Your previous candidate call for this step was:\n"
        f"`{tool_name}({prev_args_json})`\n"
        f"Advisory: You called `{tool_name}` with the arguments above, which may have parameter issue(s):\n"
        f"{bullets}\n"
        "Review your previous arguments against the tool schema and conversation history carefully "
        f"before regenerating this call to `{tool_name}`."
    )


def build_preexec_tool_directive_feedback(
    tool_name: str,
    candidate_args: Mapping[str, Any],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    """Stage 1C (`U-Prog-Clean-Full`) Directive `role="tool"` pre-check feedback (zero `role="user"`)."""
    bullets = _format_param_v2_reasons_bullets(candidate_args, reasons)
    return (
        "[Pre-Execution Parameter Check — Call NOT Executed]\n"
        f"Directive: Keep calling tool `{tool_name}`, and you MUST fix the following parameter "
        "issue(s) on your call above strictly according to the tool schema and conversation "
        "history (keep other valid parameters unchanged):\n"
        f"{bullets}"
    )


def build_preexec_tool_advisory_feedback(
    tool_name: str,
    candidate_args: Mapping[str, Any],
    reasons: Sequence[Mapping[str, Any]],
) -> str:
    """Stage 1C (`U-Prog-Clean-Full`) Advisory `role="tool"` pre-check feedback (zero `role="user"`)."""
    bullets = _format_param_v2_reasons_bullets(candidate_args, reasons)
    return (
        "[Pre-Execution Parameter Check — Call NOT Executed]\n"
        f"Advisory: Your call to `{tool_name}` above may have parameter issue(s):\n"
        f"{bullets}\n"
        "Review your arguments against the tool schema and conversation history carefully "
        f"before re-issuing this call to `{tool_name}`."
    )


def append_ephemeral_preexec_tool_feedback(
    messages: Sequence[Mapping[str, Any]],
    *,
    call_id: str,
    tool_name: str,
    candidate_args: Mapping[str, Any],
    feedback_text: str,
) -> list[dict[str, Any]]:
    """Deep-copy `messages` and append transient `assistant` candidate call + `tool` pre-check feedback."""
    copied = [deepcopy(dict(m)) for m in messages]
    prev_args_json = json.dumps(dict(candidate_args), ensure_ascii=False, sort_keys=True)
    copied.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": str(call_id),
                    "type": "function",
                    "function": {"name": str(tool_name), "arguments": prev_args_json},
                }
            ],
        }
    )
    copied.append(
        {
            "role": "tool",
            "tool_call_id": str(call_id),
            "name": str(tool_name),
            "content": str(feedback_text),
        }
    )
    return copied
