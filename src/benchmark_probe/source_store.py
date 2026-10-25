"""Immutable, public-message sources and exact Unicode/JSON-pointer extraction.

This module never loads task files or reference answers. Callers must supply the
already-public request. Copies prevent a generated proposal from changing its
own evidence after hashing.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from fyp_pilot.protocol import canonical_json


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class SourceError(ValueError):
    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(code + (": " + detail if detail else ""))


def _require(condition, code="SOURCE_INVALID"):
    if not condition:
        raise SourceError(code)


def json_pointer(value, pointer):
    """RFC6901 pointer; array indices are canonical and never negative."""
    _require(isinstance(pointer, str) and (not pointer or pointer.startswith("/")))
    current = value
    for token in pointer.split("/")[1:] if pointer else []:
        _require("~" not in token.replace("~0", "").replace("~1", ""))
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            _require(token.isdigit() and (token == "0" or not token.startswith("0")))
            index = int(token)
            _require(index < len(current))
            current = current[index]
        elif isinstance(current, dict):
            _require(token in current)
            current = current[token]
        else:
            raise SourceError("SOURCE_INVALID")
    return deepcopy(current)


class SourceStore:
    def __init__(self):
        self._messages = []
        self._blocks = {}

    @classmethod
    def from_messages(cls, messages):
        result = cls()
        for message in messages:
            result.append_message(message)
        return result

    def append_message(self, message):
        _require(isinstance(message, dict))
        _require(set(message) <= {"role", "content", "name", "tool_call_id", "tool_calls"})
        _require(message.get("role") in {"system", "developer", "user", "assistant", "tool"})
        _require("content" in message and (message["content"] is None or
            isinstance(message["content"], str)))
        # Finite JSON and UTF-8 are checked before accepting the immutable copy.
        canonical_json(message).encode("utf-8")
        source_id = f"M{len(self._messages) + 1:03d}"
        self._messages.append(deepcopy(message))
        return source_id

    @property
    def messages(self):
        return deepcopy(self._messages)

    def records(self):
        return [{"source_id": f"M{i + 1:03d}", "role": m["role"],
                 "content": m["content"], "sha256": text_hash(m["content"])
                 if isinstance(m["content"], str) else digest(m["content"])}
                for i, m in enumerate(self._messages)]

    def slice_atom(self, source_id, *, atom_id, start=None, end=None, pointer=None):
        records = {r["source_id"]: r for r in self.records()}
        _require(source_id in records and isinstance(atom_id, str) and bool(atom_id))
        source = records[source_id]
        if pointer is not None:
            _require(start is None and end is None and isinstance(source["content"], str))
            try:
                def pairs(items):
                    result = {}
                    for key, item in items:
                        _require(key not in result)
                        result[key] = item
                    return result
                parsed = json.loads(source["content"], object_pairs_hook=pairs,
                    parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            except (ValueError, TypeError):
                raise SourceError("SOURCE_INVALID") from None
            value = json_pointer(parsed, pointer)
            _require(not isinstance(value, (dict, list)))
            return {"atom_id": atom_id, "source_id": source_id, "json_pointer": pointer,
                    "value": value, "sha256": digest(value)}
        _require(isinstance(source["content"], str) and type(start) is int and type(end) is int)
        _require(0 <= start < end <= len(source["content"]))
        value = source["content"][start:end]
        return {"atom_id": atom_id, "source_id": source_id, "start": start, "end": end,
                "value": value, "sha256": text_hash(value)}

    def archive_turn(self, turn_index, source_ids):
        """Archive a complete user/assistant/tool chain; no partial messages."""
        records = self.records()
        ids = [r["source_id"] for r in records]
        _require(type(turn_index) is int and turn_index >= 0 and source_ids)
        indices = [ids.index(s) if s in ids else -1 for s in source_ids]
        _require(-1 not in indices and indices == list(range(indices[0], indices[-1] + 1)))
        messages = [self._messages[i] for i in indices]
        _require(messages[0]["role"] == "user" and
                 all(m["role"] in {"assistant", "tool"} for m in messages[1:]))
        block_id = f"H{len(self._blocks) + 1:02d}"
        names = sorted({t["function"]["name"] for m in messages
                        for t in m.get("tool_calls", [])})
        block = {"block_id": block_id, "turn_range": [turn_index, turn_index],
                 "source_ids": list(source_ids), "messages": deepcopy(messages),
                 "block_sha256": digest(messages), "message_count": len(messages),
                 "tool_names": names}
        self._blocks[block_id] = block
        return deepcopy(block)

    def restore_block(self, block_id, expected_sha256=None):
        _require(block_id in self._blocks)
        block = self._blocks[block_id]
        _require(expected_sha256 is None or expected_sha256 == block["block_sha256"])
        return deepcopy(block["messages"])


def build_source_pool(snapshot, proposal):
    """Construct all source records in program code, then validate the proposal."""
    from .context_protocol import validate_pool, validate_snapshot
    snapshot = validate_snapshot(snapshot)
    _require(isinstance(proposal, dict) and set(proposal) ==
             {"atoms", "slots", "unmanaged_fields"})
    _require(isinstance(proposal["atoms"], list) and isinstance(proposal["slots"], list))
    store = SourceStore.from_messages(snapshot["source_messages"])
    atoms = []
    for raw in proposal["atoms"]:
        _require(isinstance(raw, dict) and set(raw) <=
                 {"atom_id", "source_id", "start", "end", "json_pointer", "value", "sha256"})
        _require({"atom_id", "source_id"} <= set(raw))
        atom = store.slice_atom(raw["source_id"], atom_id=raw["atom_id"],
            start=raw.get("start"), end=raw.get("end"), pointer=raw.get("json_pointer"))
        _require("value" not in raw or canonical_json(raw["value"]) == canonical_json(atom["value"]))
        _require("sha256" not in raw or raw["sha256"] == atom["sha256"])
        atoms.append(atom)
    tool = next(t["function"] for t in snapshot["tools"]
                if t["function"]["name"] == snapshot["selected_tool"])
    properties = tool["parameters"].get("properties", {})
    slots = []
    for raw in proposal["slots"]:
        _require(isinstance(raw, dict) and set(raw) <=
                 {"parameter", "schema", "managed", "assembler", "candidate_atom_ids"})
        _require({"parameter", "assembler", "candidate_atom_ids"} <= set(raw))
        parameter = raw["parameter"]
        _require(parameter in properties)
        _require("schema" not in raw or raw["schema"] == properties[parameter])
        _require(raw.get("managed", True) is True)
        slots.append({"parameter": parameter, "schema": deepcopy(properties[parameter]),
                      "managed": True, "assembler": raw["assembler"],
                      "candidate_atom_ids": deepcopy(raw["candidate_atom_ids"])})
    pool = {"protocol": "source-pool-v1", "snapshot_id": snapshot["snapshot_id"],
            "tool_name": snapshot["selected_tool"], "sources": store.records(),
            "atoms": atoms, "slots": slots, "unmanaged_fields": proposal["unmanaged_fields"]}
    return validate_pool(pool, snapshot)
