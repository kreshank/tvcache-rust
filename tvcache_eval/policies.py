"""Small reference adapters, replaceable by the team's Rust simulator/policies."""

from heapq import heapify, heappop, heappush

from .evaluator import Decision, entry_sizes


class ReferencePolicy:
    def __init__(self, name="lru", *, snapshots=True):
        if name not in {"none", "lru", "lfu"}:
            raise ValueError(f"unknown reference policy: {name}")
        self.name = name
        self.snapshots = snapshots
        self.cache_enabled = name != "none"
        self.eviction_order = []

    def priority(self, node_id, index, frequency):
        return (frequency if self.name == "lfu" else 0, index, node_id)

    def decide(self, node, event, context):
        node_id = node["node_id"]
        index = event["event_index"]
        if index == 0 or len(self.eviction_order) > 2 * len(context.entries) + 64:
            self.eviction_order = [self.priority(e.node_id, e.last_access, e.frequency)
                                   for e in context.entries.values()]
            heapify(self.eviction_order)
        if node_id in context.entries:
            heappush(self.eviction_order, self.priority(node_id, index, context.entries[node_id].frequency + 1))
            return Decision(index, node_id, hit=True)
        miss = Decision(index, node_id, hit=False)
        if self.name == "none":
            return miss
        store_snapshot = self.snapshots and node["snapshot_candidate"] is not None
        size, external_size = entry_sizes(node, store_snapshot)
        # Decline an oversized snapshot, then still consider caching its value.
        if (context.external_budget_bytes is not None and external_size > context.external_budget_bytes
                or size > context.memory_budget_bytes):
            store_snapshot = False
            size, external_size = entry_sizes(node, False)
        if size > context.memory_budget_bytes:
            return miss
        memory, external = context.memory_bytes, context.external_bytes
        victims = []
        while (memory + size > context.memory_budget_bytes
               or context.external_budget_bytes is not None
               and external + external_size > context.external_budget_bytes):
            _, last_access, victim = heappop(self.eviction_order)
            entry = context.entries.get(victim)
            # An access or an earlier eviction can leave a stale priority in the heap.
            if entry is None or entry.last_access != last_access:
                continue
            victims.append(victim)
            memory -= entry.memory_bytes
            external -= entry.external_bytes
        heappush(self.eviction_order, self.priority(node_id, index, 1))
        return Decision(index, node_id, hit=False, admit=True,
                        evict=tuple(victims), store_snapshot=store_snapshot)
