"""Clean structured state rendering and Exam I/II/III question builders for T-035.

Strictly implements S1.5 approved_design_spec.md (SHA-256 pinned) and
project_meta/M04_CONCEIVED_BASELINE_SPEC.md:
- Never minifies conversation history or tool schemas into single-line JSON.
- Preserves full System Instructions, Available Tools & Parameter Schemas,
  Conversation History, and Current 4B Draft (a_0).
- Builds exact Exam I (Action + COMPLETE + ASK), Exam II (A1 Level-1 with
  2-way simplification for text / parameterless drafts), and Exam III
  (A1 Level-2A ordered union [Schema params + extraneous actual keys]).
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Mapping, Sequence


COMPLETE_DESCRIPTION = (
    "Task or current user request is completely satisfied; respond directly "
    "to the user with the final answer/summary without calling any tool."
)
ASK_DESCRIPTION = (
    "Required information, clarification, permission, or a missing capability/tool "
    "is absent; ask the user directly without calling any tool."
)

EXAM2_CRITERIA_3WAY: dict[str, str] = {
    "PASS": (
        "The draft action type/tool and all its parameters are completely valid "
        "and appropriate for the current step."
    ),
    "PARAM_ERROR": (
        "The draft selects an appropriate tool/action type, but at least one "
        "parameter value is wrong, a required parameter is missing, or an "
        "extraneous/undefined parameter is included."
    ),
    "ACTION_ERROR": (
        "The draft chooses the wrong tool/action type (e.g., wrong tool, should "
        "ask the user or complete instead of calling a tool, or calls no tool "
        "when a tool call is needed)."
    ),
}

EXAM2_CRITERIA_2WAY: dict[str, str] = {
    "PASS": (
        "The draft action or direct reply is completely valid and appropriate "
        "for the current step."
    ),
    "ACTION_ERROR": (
        "The draft chooses the wrong action type (e.g., wrong tool/command, "
        "premature completion, unnecessary question, or missing a needed tool call)."
    ),
}

EXAM3_CRITERIA_4WAY: dict[str, str] = {
    "OK": "This parameter is present in the tool schema and its value (or omission if optional) is valid and correct.",
    "VALUE_WRONG": "This parameter is in the tool schema and provided, but its value, type, or format is incorrect for the task.",
    "MISSING": "This parameter is required (or necessary here) in the tool schema, but was omitted (<MISSING>) by the draft.",
    "EXTRANEOUS": "This parameter is NOT defined in the tool schema (<NOT_IN_SCHEMA>) or should not have been supplied.",
}


def _pretty_scalar_or_json(val: Any) -> str:
    if isinstance(val, str):
        return val
    if val is None or isinstance(val, (bool, int, float)):
        return json.dumps(val, ensure_ascii=False)
    return json.dumps(val, ensure_ascii=False, indent=2, sort_keys=True)


def _unpack_possible_alfworld_json(text: str) -> str:
    """Unpack ALFWorld's minified JSON feedback wrappers into clean readable text."""
    s = (text or "").strip()
    if not (s.startswith("{") and s.endswith("}")):
        return s
    try:
        obj = json.loads(s)
    except Exception:
        return s
    if isinstance(obj, dict) and "feedback" in obj:
        fb = str(obj.get("feedback") or "").strip()
        extras = []
        if obj.get("won") is True:
            extras.append("Task status: WON")
        if extras:
            return fb + "\n" + "\n".join(extras)
        return fb
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
            return {"_raw_arguments": parsed}
        except Exception:
            return {"_raw_arguments": s}
    return {}


def extract_tool_spec(tool_obj: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI-style or flat tool schema dicts."""
    fn = tool_obj.get("function") if isinstance(tool_obj.get("function"), Mapping) else tool_obj
    name = str(fn.get("name") or "")
    desc = str(fn.get("description") or "").strip()
    params = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
    props = params.get("properties") if isinstance(params.get("properties"), Mapping) else {}
    req = set(str(x) for x in (params.get("required") or []))
    ordered_params: list[dict[str, Any]] = []
    for pname, pinfo in props.items():
        pdict = pinfo if isinstance(pinfo, Mapping) else {}
        ordered_params.append(
            {
                "name": str(pname),
                "type": str(pdict.get("type") or "any"),
                "required": str(pname) in req,
                "description": str(pdict.get("description") or "").strip(),
            }
        )
    return {
        "name": name,
        "description": desc,
        "parameters": ordered_params,
        "required": sorted(req),
    }


def format_tool_schema_block(
    tools: Sequence[Mapping[str, Any]],
    admissible_commands: Sequence[str] | None = None,
) -> str:
    lines: list[str] = []
    for t in tools:
        spec = extract_tool_spec(t)
        if not spec["name"]:
            continue
        desc_line = f" — {spec['description']}" if spec["description"] else ""
        lines.append(f"- `{spec['name']}`{desc_line}")
        if not spec["parameters"]:
            lines.append("  Parameters: (none)")
        else:
            for p in spec["parameters"]:
                req_tag = "required" if p["required"] else "optional"
                pdesc = f": {p['description']}" if p["description"] else ""
                lines.append(f"  - `{p['name']}` ({p['type']}, {req_tag}){pdesc}")
    if admissible_commands:
        lines.append("")
        lines.append("#### Admissible Commands (Current Step)")
        for cmd in admissible_commands:
            lines.append(f"- {cmd}")
    return "\n".join(lines) if lines else "(No tools available)"


def format_draft_action(draft_action: Mapping[str, Any]) -> str:
    """Format 4B's current draft a_0 in clean multi-line readable form."""
    kind = str(draft_action.get("kind") or "")
    if kind == "tool_call" or draft_action.get("tool_name"):
        tname = str(draft_action.get("tool_name") or "")
        args = _parse_tool_arguments(draft_action.get("arguments"))
        lines = [f"Action Type: TOOL_CALL", f"Tool Name: {tname}"]
        if draft_action.get("command_text"):
            lines.append(f"Rendered Command: {draft_action['command_text']}")
        if not args:
            lines.append("Arguments: (none)")
        else:
            lines.append("Arguments:")
            for k, v in args.items():
                lines.append(f"  - {k}: {_pretty_scalar_or_json(v)}")
        if draft_action.get("content"):
            lines.append(f"Accompanying Text: {str(draft_action['content']).strip()}")
        return "\n".join(lines)
    content = str(draft_action.get("content") or "").strip()
    return f"Action Type: DIRECT_MESSAGE (no tool call)\nMessage:\n{content or '(empty)'}"


def render_clean_state(
    *,
    system_instructions: str,
    tools: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    draft_action: Mapping[str, Any],
    admissible_commands: Sequence[str] | None = None,
    env: str = "",
) -> str:
    """Render the exact 4-section structured English state shared across ALL 10 models."""
    sys_parts: list[str] = []
    if system_instructions.strip():
        sys_parts.append(system_instructions.strip())
    history_lines: list[str] = []

    for msg in messages:
        role = str(msg.get("role") or "").lower()
        content = str(msg.get("content") or "").strip()
        if role == "system":
            if content and content not in sys_parts:
                sys_parts.append(content)
            continue
        if role == "user":
            clean_c = _unpack_possible_alfworld_json(content) if env == "alfworld" else content
            history_lines.append(f"[User]\n{clean_c}")
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if content:
                history_lines.append(f"[Assistant Message]\n{content}")
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                tname = str(fn.get("name") or "")
                targs = _parse_tool_arguments(fn.get("arguments"))
                if targs:
                    arg_lines = "\n".join(
                        f"  - {k}: {_pretty_scalar_or_json(v)}" for k, v in targs.items()
                    )
                    history_lines.append(f"[Assistant Tool Call] {tname}\n{arg_lines}")
                else:
                    history_lines.append(f"[Assistant Tool Call] {tname} (no arguments)")
        elif role == "tool":
            tname = str(msg.get("name") or msg.get("tool_name") or "tool")
            clean_c = _unpack_possible_alfworld_json(content)
            err_flag = " [ERROR]" if msg.get("had_error") else ""
            history_lines.append(f"[Tool Output: {tname}{err_flag}]\n{clean_c}")
        else:
            history_lines.append(f"[{role or 'message'}]\n{content}")

    sys_text = "\n\n".join(sys_parts) if sys_parts else "(No system instructions provided)"
    tools_text = format_tool_schema_block(tools, admissible_commands=admissible_commands)
    hist_text = "\n\n".join(history_lines) if history_lines else "(No prior conversation turns)"
    draft_text = format_draft_action(draft_action)

    return (
        "### System Instructions\n"
        f"{sys_text}\n\n"
        "### Available Tools & Parameter Schemas\n"
        f"{tools_text}\n\n"
        "### Conversation History\n"
        f"{hist_text}\n\n"
        "### Current 4B Draft (a_0)\n"
        f"{draft_text}"
    )


def build_exam1_question(
    *,
    allowed_actions: Sequence[str],
    action_descriptions: Mapping[str, str] | None = None,
    env: str = "",
) -> dict[str, Any]:
    """Build Exam I (A2 / A1 Level-2B) single-choice action menu with COMPLETE & ASK."""
    descs = action_descriptions or {}
    criteria: dict[str, str] = {}
    for act in allowed_actions:
        if act in ("COMPLETE", "ASK"):
            continue
        if act not in criteria:
            d = str(descs.get(act) or "").strip()
            if d:
                criteria[act] = d
            elif env == "alfworld":
                criteria[act] = f"Execute admissible environment command: {act}"
            else:
                criteria[act] = f"Invoke tool `{act}` at this step."
    criteria["COMPLETE"] = COMPLETE_DESCRIPTION
    criteria["ASK"] = ASK_DESCRIPTION
    return {
        "type": "choice",
        "instructions": (
            "Given the system instructions, available tools/commands, and conversation history, "
            "which single next action should the agent take right now? "
            "Choose a specific allowed tool/command if an action is still needed, "
            "COMPLETE if the user's request is already fully satisfied, "
            "or ASK if required information, permission, or a needed tool is missing."
        ),
        "criteria": criteria,
    }


def draft_needs_param_review(
    draft_action: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]],
) -> bool:
    """Per M04 spec §2.1: 3-way if draft has schema params OR extraneous actual args; else 2-way."""
    if str(draft_action.get("kind") or "") != "tool_call" and not draft_action.get("tool_name"):
        return False
    tname = str(draft_action.get("tool_name") or "")
    actual_args = _parse_tool_arguments(draft_action.get("arguments"))
    if actual_args:
        return True
    for t in tools:
        spec = extract_tool_spec(t)
        if spec["name"] == tname:
            return len(spec["parameters"]) > 0
    return False


def build_exam2_question(*, has_params_or_extra: bool) -> dict[str, Any]:
    """Build Exam II (A1 Level-1) 3-way or 2-way draft diagnosis question."""
    if has_params_or_extra:
        return {
            "type": "choice",
            "instructions": (
                "Inspect the Current 4B Draft (a_0) against the system instructions, tool schemas, "
                "and conversation history. Classify the draft into PASS, PARAM_ERROR, or ACTION_ERROR."
            ),
            "criteria": dict(EXAM2_CRITERIA_3WAY),
        }
    return {
        "type": "choice",
        "instructions": (
            "Inspect the Current 4B Draft (a_0) against the system instructions, available actions, "
            "and conversation history. Classify the draft into PASS or ACTION_ERROR."
        ),
        "criteria": dict(EXAM2_CRITERIA_2WAY),
    }


def build_param_review_slots(
    *,
    tool_name: str,
    tools: Sequence[Mapping[str, Any]],
    actual_args: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Per M04 spec §2.1: ordered union [all Schema params + extra actual keys not in Schema]."""
    schema_spec = None
    for t in tools:
        spec = extract_tool_spec(t)
        if spec["name"] == tool_name:
            schema_spec = spec
            break
    schema_params = schema_spec["parameters"] if schema_spec else []
    schema_names = [p["name"] for p in schema_params]
    schema_set = set(schema_names)

    slots: list[dict[str, Any]] = []
    for p in schema_params:
        pname = p["name"]
        in_actual = pname in actual_args
        slots.append(
            {
                "param_name": pname,
                "in_schema": True,
                "required": bool(p["required"]),
                "param_type": p["type"],
                "param_description": p["description"],
                "provided": in_actual,
                "actual_value": actual_args[pname] if in_actual else "<MISSING>",
            }
        )
    for k in actual_args:
        if k not in schema_set:
            slots.append(
                {
                    "param_name": str(k),
                    "in_schema": False,
                    "required": False,
                    "param_type": "<NOT_IN_SCHEMA>",
                    "param_description": "Parameter supplied by draft a_0 but NOT defined in the tool schema.",
                    "provided": True,
                    "actual_value": actual_args[k],
                }
            )
    return slots


def build_exam3_slot_question(
    *,
    tool_name: str,
    all_slots: Sequence[Mapping[str, Any]],
    target_slot: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one Exam III (A1 Level-2A) 4-way question for a single parameter slot."""
    overview_lines: list[str] = []
    for s in all_slots:
        tag = (
            f"schema:{s['param_type']},{'required' if s['required'] else 'optional'}"
            if s["in_schema"]
            else "<NOT_IN_SCHEMA>"
        )
        val_repr = (
            "<MISSING>"
            if not s["provided"]
            else _pretty_scalar_or_json(s["actual_value"])
        )
        overview_lines.append(f"  - {s['param_name']} [{tag}] = {val_repr}")

    tname = target_slot["param_name"]
    t_val = "<MISSING>" if not target_slot["provided"] else _pretty_scalar_or_json(target_slot["actual_value"])
    t_schema = (
        f"defined in schema (type={target_slot['param_type']}, required={target_slot['required']})"
        if target_slot["in_schema"]
        else "<NOT_IN_SCHEMA> (not defined in tool schema)"
    )

    return {
        "type": "choice",
        "instructions": (
            f"Audit parameter `{tname}` of the draft call to `{tool_name}`.\n"
            f"Complete parameter list (Schema params followed by any extra actual params):\n"
            + "\n".join(overview_lines)
            + f"\nTarget parameter to diagnose: `{tname}` — {t_schema}; draft value: {t_val}.\n"
            "Classify this parameter slot into OK, VALUE_WRONG, MISSING, or EXTRANEOUS."
        ),
        "criteria": dict(EXAM3_CRITERIA_4WAY),
    }


def shuffle_criteria(criteria: Mapping[str, str], *, seed_tag: str) -> dict[str, str]:
    """Deterministically permute option order for position-invariance testing."""
    keys = list(criteria.keys())
    h = int(hashlib.sha256(seed_tag.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(h)
    shuffled = list(keys)
    if len(shuffled) >= 2:
        for _ in range(8):
            rng.shuffle(shuffled)
            if shuffled != keys:
                break
    return {k: criteria[k] for k in shuffled}
