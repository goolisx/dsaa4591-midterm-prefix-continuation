"""Exact extractive construction, transparent hard commit, and nonbinding cards."""
from __future__ import annotations

from copy import deepcopy

from fyp_pilot.protocol import canonical_json, validate_schema
from .context_protocol import require, tool_parameters, validate_pool
from .source_store import digest


def assemble_value(pool, parameter, atom_ids):
    slots = {s["parameter"]: s for s in pool["slots"]}
    require(parameter in slots and isinstance(atom_ids, list) and atom_ids and
            len(atom_ids) == len(set(atom_ids)), "BINDING_INVALID")
    slot = slots[parameter]
    require(all(aid in slot["candidate_atom_ids"] for aid in atom_ids), "BINDING_INVALID")
    atoms = {a["atom_id"]: a for a in pool["atoms"]}
    values = [deepcopy(atoms[aid]["value"]) for aid in atom_ids]
    if slot["assembler"] == "join_text":
        require(all(isinstance(v, str) for v in values), "BINDING_INVALID")
        value = " ".join(values)
    elif slot["assembler"] == "array":
        value = values
    else:
        require(False, "BINDING_INVALID")
    try:
        validate_schema(value, slot["schema"])
    except Exception:
        require(False, "BINDING_INVALID")
    return value


def render_card(pool, plan=None, *, soft=False):
    """Return derived annotations; callers append without editing source messages."""
    if plan is None:
        return canonical_json({"kind": "source_pool_preparation_only", "tool_name": pool["tool_name"],
            "pool_sha256": digest(pool), "slots": pool["slots"], "atoms": pool["atoms"],
            "instruction": "Source alternatives are unjudged. Determine parameter scope from the original public conversation."})
    require(plan.get("pool_sha256") == digest(pool), "BINDING_INVALID")
    annotations = []
    for name, mapping in plan["fields"].items():
        if soft:
            for aid, label in mapping["labels"].items():
                annotations.append({"parameter": name, "atom_id": aid,
                    "use": {"INCLUDE": "direct_content_candidate", "EXCLUDE": "other_purpose_context",
                            "UNKNOWN": "uncertain_scope"}[label]})
        else:
            annotations.append({"parameter": name, "omit": mapping["omit"],
                "atom_ids": mapping["atom_ids"],
                "bound_value": None if mapping["omit"] else assemble_value(pool, name, mapping["atom_ids"])})
    return canonical_json({"kind": "parameter_use_annotations" if soft else "program_parameter_bindings",
        "pool_sha256": digest(pool), "tool_name": pool["tool_name"], "status": plan["status"],
        "annotations": annotations, "failure_reasons": plan["failure_reasons"],
        "instruction": "These are fallible derived annotations. Original messages and their instruction priority remain authoritative. "
            "An excluded source may remain relevant for another parameter or execution constraint." if soft else
            "The program will bind the listed managed parameters; fill the selected tool and all unmanaged fields using the original conversation."})


def commit_parameters(pool, plan, model_arguments, *, soft=False, snapshot=None):
    """Retain the model proposal. Soft mode never rewrites or semantically rejects."""
    require(isinstance(model_arguments, dict), "BINDING_INVALID")
    require(plan.get("protocol") == "parameter-plan-v1" and plan.get("pool_sha256") == digest(pool)
            and plan.get("tool_name") == pool["tool_name"], "BINDING_INVALID")
    if snapshot is not None:
        validate_pool(pool, snapshot)
        require(plan.get("snapshot_sha256") == digest(snapshot), "BINDING_INVALID")
    original = deepcopy(model_arguments)
    if soft:
        require(plan["status"] in {"READY", "SOFT_UNRESOLVED"}, "BINDING_INVALID")
        arguments = deepcopy(original)
    else:
        require(plan["status"] == "READY" and not plan["failure_reasons"], "BINDING_INVALID")
        require(set(plan["fields"]) == {s["parameter"] for s in pool["slots"]}, "BINDING_INVALID")
        arguments = deepcopy(original)
        required = set(tool_parameters(snapshot).get("required", [])) if snapshot is not None else set()
        for name, mapping in plan["fields"].items():
            require(set(mapping) >= {"op", "atom_ids", "omit", "labels"}, "BINDING_INVALID")
            if mapping["omit"]:
                require(name not in required, "BINDING_INVALID")
                arguments.pop(name, None)
            else:
                slot = next(s for s in pool["slots"] if s["parameter"] == name)
                require(mapping["op"] == slot["assembler"], "BINDING_INVALID")
                arguments[name] = assemble_value(pool, name, mapping["atom_ids"])
    if snapshot is not None:
        try:
            validate_schema(arguments, tool_parameters(snapshot))
        except Exception:
            require(False, "BINDING_INVALID")
    changes = [{"parameter": name, "before_present": name in original,
                "before": original.get(name), "after_present": name in arguments, "after": arguments.get(name),
                "changed": (name in original) != (name in arguments) or original.get(name) != arguments.get(name),
                "binding": deepcopy(plan["fields"][name])} for name in plan["fields"]]
    return {"arguments": arguments, "provenance": {
        "source": "model_fill_with_labels" if soft else "program_bound_parameters",
        "arguments_rewritten": not soft, "value_changed": arguments != original,
        "binding_applied": not soft, "original_model_arguments": original,
        "managed_fields": sorted(plan["fields"]), "field_changes": changes,
        "snapshot_sha256": plan.get("snapshot_sha256"), "pool_sha256": digest(pool),
        "soft_unresolved": bool(plan.get("soft_unresolved")), "annotation_followed": None}}
