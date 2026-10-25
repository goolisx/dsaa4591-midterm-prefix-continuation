"""Strict parameter-source contracts. Hashes bind original public inputs."""
from __future__ import annotations

from copy import deepcopy
import re

from fyp_pilot.protocol import canonical_json, validate_schema
from .source_store import SourceError, SourceStore, digest


class ContextProtocolError(SourceError):
    pass


def require(condition, code):
    if not condition:
        raise ContextProtocolError(code)


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is not None


def validate_snapshot(snapshot):
    require(isinstance(snapshot, dict) and {"snapshot_id", "source_messages", "selected_tool", "tools"}
            <= set(snapshot) and set(snapshot) <= {"snapshot_id", "source_messages", "selected_tool", "tools",
                                                  "tool_schema_annotations"}, "SOURCE_INVALID")
    require("tool_schema_annotations" not in snapshot or isinstance(snapshot["tool_schema_annotations"], dict),
            "SOURCE_INVALID")
    require(identifier(snapshot["snapshot_id"]), "SOURCE_INVALID")
    require(isinstance(snapshot["source_messages"], list), "SOURCE_INVALID")
    SourceStore.from_messages(snapshot["source_messages"])
    require(isinstance(snapshot["tools"], list), "SOURCE_INVALID")
    names = []
    for tool in snapshot["tools"]:
        require(isinstance(tool, dict) and set(tool) == {"type", "function"} and
                tool["type"] == "function", "SOURCE_INVALID")
        fn = tool["function"]
        require(isinstance(fn, dict) and set(fn) <= {"name", "description", "parameters", "strict"}
                and {"name", "parameters"} <= set(fn) and identifier(fn["name"]), "SOURCE_INVALID")
        require(isinstance(fn["parameters"], dict) and fn["parameters"].get("type") == "object",
                "SOURCE_INVALID")
        names.append(fn["name"])
    require(len(names) == len(set(names)) and snapshot["selected_tool"] in names, "SOURCE_INVALID")
    canonical_json(snapshot).encode("utf-8")
    return deepcopy(snapshot)


def make_snapshot(snapshot_id, messages, tools, selected_tool, *, tool_schema_annotations=None):
    snapshot = {"snapshot_id": snapshot_id, "source_messages": deepcopy(messages),
                "tools": deepcopy(tools), "selected_tool": selected_tool}
    if tool_schema_annotations is not None:
        snapshot["tool_schema_annotations"] = deepcopy(tool_schema_annotations)
    return validate_snapshot(snapshot)


def tool_parameters(snapshot):
    return next(t["function"]["parameters"] for t in snapshot["tools"]
                if t["function"]["name"] == snapshot["selected_tool"])


def validate_pool(pool, snapshot):
    snapshot = validate_snapshot(snapshot)
    require(isinstance(pool, dict) and set(pool) == {"protocol", "snapshot_id", "tool_name",
            "sources", "atoms", "slots", "unmanaged_fields"}, "SOURCE_INVALID")
    require(pool["protocol"] == "source-pool-v1" and pool["snapshot_id"] == snapshot["snapshot_id"]
            and pool["tool_name"] == snapshot["selected_tool"], "SOURCE_INVALID")
    store = SourceStore.from_messages(snapshot["source_messages"])
    require(pool["sources"] == store.records(), "SOURCE_INVALID")
    require(isinstance(pool["atoms"], list) and isinstance(pool["slots"], list), "SOURCE_INVALID")
    require(len(pool["atoms"]) <= 32 and len(pool["slots"]) <= 4, "SIZE_EXCEEDED")
    atoms = {}
    for atom in pool["atoms"]:
        require(isinstance(atom, dict) and identifier(atom.get("atom_id")) and
                atom["atom_id"] not in atoms, "SOURCE_INVALID")
        expected = store.slice_atom(atom["source_id"], atom_id=atom["atom_id"],
            start=atom.get("start"), end=atom.get("end"), pointer=atom.get("json_pointer"))
        require(atom == expected, "SOURCE_INVALID")
        atoms[atom["atom_id"]] = atom
    schema = tool_parameters(snapshot)
    properties = schema.get("properties", {})
    fields, relation_count = set(), 0
    for slot in pool["slots"]:
        require(isinstance(slot, dict) and set(slot) == {"parameter", "schema", "managed",
                "assembler", "candidate_atom_ids"}, "SOURCE_INVALID")
        name = slot["parameter"]
        require(name in properties and name not in fields and slot["managed"] is True
                and slot["schema"] == properties[name], "SOURCE_INVALID")
        fields.add(name)
        ids = slot["candidate_atom_ids"]
        require(isinstance(ids, list) and len(ids) == len(set(ids)) and all(i in atoms for i in ids),
                "SOURCE_INVALID")
        relation_count += len(ids)
        if slot["assembler"] == "join_text":
            require(slot["schema"].get("type") == "string" and
                    all(isinstance(atoms[i]["value"], str) for i in ids), "SOURCE_INVALID")
        elif slot["assembler"] == "array":
            require(slot["schema"].get("type") == "array", "SOURCE_INVALID")
            for i in ids:
                require(not isinstance(atoms[i]["value"], (list, dict)), "SOURCE_INVALID")
                try:
                    validate_schema(atoms[i]["value"], slot["schema"].get("items", {}))
                except Exception:
                    raise ContextProtocolError("SOURCE_INVALID") from None
        else:
            raise ContextProtocolError("SOURCE_INVALID")
    require(relation_count <= 32, "SIZE_EXCEEDED")
    require(isinstance(pool["unmanaged_fields"], list) and len(pool["unmanaged_fields"]) ==
            len(set(pool["unmanaged_fields"])) and set(pool["unmanaged_fields"]) == set(properties) - fields,
            "SOURCE_INVALID")
    return deepcopy(pool)


def binding_for(snapshot, pool):
    validate_pool(pool, snapshot)
    return {"snapshot_id": snapshot["snapshot_id"], "snapshot_sha256": digest(snapshot),
            "pool_sha256": digest(pool), "tool_name": snapshot["selected_tool"]}


def validate_judgment(judgment, request):
    envelope = request["decision_payload"]
    require(isinstance(judgment, dict) and judgment.get("protocol") == "context-judgment-v1" and
            judgment.get("binding") == envelope["binding"] and
            judgment.get("payload_hash") == request["payload_hash"], "JUDGE_INVALID")
    answers = judgment.get("answers")
    require(isinstance(answers, dict) and set(answers) == set(envelope["questions"]), "JUDGE_INVALID")
    for qid, answer in answers.items():
        require(isinstance(answer, dict) and set(answer) == {"type", "choice"} and
                answer["type"] == "choice" and answer["choice"] in
                envelope["questions"][qid]["criteria"], "JUDGE_INVALID")
    return deepcopy(judgment)


def build_interpretation_pool(snapshot, pool, proposal):
    """Validate 2..3 complete, distinct extractive mappings without semantic repair."""
    from .parameter_render import assemble_value
    binding = binding_for(snapshot, pool)
    require(isinstance(proposal, dict) and set(proposal) == {"candidates"}, "CANDIDATE_INVALID")
    candidates = proposal["candidates"]
    require(isinstance(candidates, list) and 2 <= len(candidates) <= 3, "CANDIDATE_INVALID")
    slots = {s["parameter"]: s for s in pool["slots"]}
    required = set(tool_parameters(snapshot).get("required", []))
    seen_ids, seen_actions = set(), set()
    for candidate in candidates:
        require(isinstance(candidate, dict) and set(candidate) ==
                {"candidate_id", "bindings", "unmanaged_fields"}, "CANDIDATE_INVALID")
        cid = candidate["candidate_id"]
        require(identifier(cid) and cid not in seen_ids and cid not in
                {"NONE_SUITABLE", "NEEDS_INFORMATION"}, "CANDIDATE_INVALID")
        seen_ids.add(cid)
        require(isinstance(candidate["bindings"], dict) and set(candidate["bindings"]) == set(slots)
                and candidate["unmanaged_fields"] == pool["unmanaged_fields"], "CANDIDATE_INVALID")
        action = {}
        for name, mapping in candidate["bindings"].items():
            require(isinstance(mapping, dict), "CANDIDATE_INVALID")
            if mapping.get("op") == "omit":
                require(set(mapping) == {"op"} and name not in required, "CANDIDATE_INVALID")
                action[name] = {"omit": True}
            else:
                require(set(mapping) == {"op", "atom_ids"} and
                        mapping["op"] == slots[name]["assembler"], "CANDIDATE_INVALID")
                ids = mapping["atom_ids"]
                require(isinstance(ids, list) and ids and len(ids) == len(set(ids)) and
                        all(i in slots[name]["candidate_atom_ids"] for i in ids), "CANDIDATE_INVALID")
                action[name] = assemble_value(pool, name, ids)
        key = canonical_json(action)
        require(key not in seen_actions, "CANDIDATE_INVALID")
        seen_actions.add(key)
    return {"protocol": "parameter-interpretation-v1", "binding": binding,
            "candidates": deepcopy(candidates),
            "reserved_choices": ["NONE_SUITABLE", "NEEDS_INFORMATION"]}


SOURCE_PROPOSAL_INSTRUCTION = (
    "Propose sources for ONE already selected business tool using only the full public snapshot. "
    "Use submit_source_pool once; do not execute business tools. Each atom must copy an exact "
    "nonempty substring of a listed source content using zero-based Unicode code-point half-open "
    "start/end offsets, OR select a scalar JSON leaf from a JSON source content with RFC6901 "
    "json_pointer. Do not invent/rewrite values. Sources have program-assigned source_id. "
    "Manage at most four string or scalar-array parameters, using join_text (one space separator) "
    "or array. Include plausible alternative boundaries and context snippets that might belong "
    "to another purpose; do not silently decide relevance. At most 32 atom-parameter relations. "
    "List all other schema properties in unmanaged_fields. Numeric computations and paths remain "
    "unmanaged. Empty managed coverage is permitted and must be reported, not hidden."
)

SOURCE_PROPOSAL_TOOL = {"type": "function", "function": {"name": "submit_source_pool",
    "description": "Submit exact public source atoms and managed-parameter alternatives.",
    "parameters": {"type": "object", "properties": {
        "atoms": {"type": "array", "items": {"type": "object", "properties": {
            "atom_id": {"type": "string"}, "source_id": {"type": "string"},
            "start": {"type": "integer"}, "end": {"type": "integer"},
            "json_pointer": {"type": "string"}}, "required": ["atom_id", "source_id"],
            "additionalProperties": False}},
        "slots": {"type": "array", "items": {"type": "object", "properties": {
            "parameter": {"type": "string"}, "assembler": {"type": "string", "enum": ["join_text", "array"]},
            "candidate_atom_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["parameter", "assembler", "candidate_atom_ids"], "additionalProperties": False}},
        "unmanaged_fields": {"type": "array", "items": {"type": "string"}}},
        "required": ["atoms", "slots", "unmanaged_fields"], "additionalProperties": False}}}


def source_proposal_state(snapshot):
    return {"snapshot": validate_snapshot(snapshot),
            "sources": SourceStore.from_messages(snapshot["source_messages"]).records()}


INTERPRETATION_INSTRUCTION = (
    "Generate 2 or 3 distinct complete parameter interpretations of the selected tool. "
    "Use submit_interpretations once, never a business tool. All managed slots must be mapped "
    "to {op: join_text|array, atom_ids: ordered source atom IDs} or {op: omit} for an optional "
    "field. Sources must come from that slot's candidate_atom_ids. List exactly the supplied "
    "unmanaged_fields. Include plausible competing meanings rather than duplicate mappings; "
    "do not choose or rate a candidate. No invented text or facts, no reference answers."
)

INTERPRETATION_TOOL = {"type": "function", "function": {"name": "submit_interpretations",
    "description": "Submit complete alternatives for the managed parameter mappings.",
    "parameters": {"type": "object", "properties": {"candidates": {"type": "array",
        "items": {"type": "object", "properties": {"candidate_id": {"type": "string"},
            "bindings": {"type": "object"}, "unmanaged_fields": {"type": "array", "items": {"type": "string"}}},
            "required": ["candidate_id", "bindings", "unmanaged_fields"], "additionalProperties": False}}},
        "required": ["candidates"], "additionalProperties": False}}}
