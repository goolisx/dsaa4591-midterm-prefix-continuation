"""Deterministic, recoverable omission of previously public user turns.

No generated summaries, benchmark records, reference answers or truncation enter
this store. A block contains a whole completed user turn and its tool chain.
"""
from __future__ import annotations

from copy import deepcopy

from benchmark_probe.on_demand import digest, require


class ContextHistory:
    def __init__(self):
        self.restored = set()
        self.blocks = {}
        self._last_messages = []

    def update(self, messages):
        require(isinstance(messages, list) and messages, "lookup_invalid_history")
        # The adapter may normalize assistant payload fields between queries;
        # archived complete blocks, rather than an assumed transport prefix,
        # are the immutable boundary.
        starts = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        require(bool(starts), "lookup_user_turn_required")
        for turn, start in enumerate(starts[:-2]):
            stop = starts[turn + 1]
            indices = [i for i in range(start, stop)
                       if messages[i].get("role") not in {"system", "developer"}]
            original = [deepcopy(messages[i]) for i in indices]
            sha = digest(original)
            block_id = f"H{turn:03d}_{sha[:12]}"
            previous = [b for b in self.blocks.values() if b["turn_range"] == [turn, turn]]
            require(not previous or previous[0]["sha256"] == sha, "lookup_archived_history_changed")
            names = []
            for message in original:
                for call in message.get("tool_calls") or []:
                    name = call.get("function", {}).get("name")
                    if isinstance(name, str) and name not in names:
                        names.append(name)
            self.blocks[block_id] = {"block_id": block_id, "turn_range": [turn, turn],
                "message_count": len(original), "tool_names": names,
                "sha256": sha, "indices": indices, "messages": original}
        self._last_messages = deepcopy(messages)

    def directory(self):
        return [{k: deepcopy(block[k]) for k in
                 ("block_id", "turn_range", "message_count", "tool_names")}
                for block in self.blocks.values()]

    def get(self, block_id):
        require(isinstance(block_id, str) and block_id in self.blocks, "lookup_unknown_block")
        return deepcopy(self.blocks[block_id])

    def view(self, *, full=False, additionally_restored=()):
        return [deepcopy(self._last_messages[i]) for i in self.visible_indices(
            full=full, additionally_restored=additionally_restored)]

    def visible_indices(self, *, full=False, additionally_restored=()):
        keep = self.restored | set(additionally_restored)
        omitted = {i for bid, block in self.blocks.items() if bid not in keep
                   for i in block["indices"]}
        return [i for i in range(len(self._last_messages)) if full or i not in omitted]

    def restore(self, block_id):
        self.get(block_id)
        new = block_id not in self.restored
        self.restored.add(block_id)
        return new
