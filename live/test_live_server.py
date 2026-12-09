"""Integration test: the server runs a live policy behind Find/Insert.

  python3 live/test_live_server.py [path/to/target/release/tvcache]
"""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tvcache_client import TVCacheClient

ROOT = Path(__file__).resolve().parents[1]


async def check(port):
    c = await TVCacheClient(port=port, connections=2).connect()
    # 1 MiB resident budget; 3 MiB snapshot budget. Each value is ~200 KiB.
    big = "x" * 200_000
    assert (await c.find("t", ["a"]))["value"] is None
    r = await c.insert("t", ["a"], value=big, runtime_ms=5, tool="sql")
    assert r["value_inserted"], r
    assert (await c.find("t", ["a"]))["value"] == big
    # child insert needs the parent; a missing parent is refused
    assert not (await c.insert("t", ["zz", "b"], value="v"))["value_inserted"]
    for i in range(8):  # 8 x 200 KiB > 1 MiB: LRU must evict
        await c.insert("t", [f"k{i}"], value=big, runtime_ms=1)
    s = await c.stats()
    assert s["policy"] == "lru" and s["evicted_entries"] >= 3, s
    assert s["used_bytes"] <= s["capacity_bytes"], s
    # "a" was used before k0..k7, so LRU evicted it first
    assert (await c.find("t", ["a"]))["value"] is None
    # snapshots: charged against the external budget, evicted ones are drained for deletion
    await c.insert("s", ["p"], value="obs", runtime_ms=1)
    r = await c.insert("s", ["p"], sandbox_id="snap-p", snapshot=dict(external_bytes=2 << 20, create_ms=10, restore_ms=20))
    assert r["sandbox_inserted"], r
    found = await c.find("s", ["p", "next"])  # LPM: miss on the child, snapshot of the parent
    assert found["value"] is None and found["sandbox_id"] == "snap-p", found
    await c.unref("s", "snap-p")
    await c.insert("s", ["q"], value="o", sandbox_id="snap-q", snapshot=dict(external_bytes=2 << 20, create_ms=1, restore_ms=1))
    s = await c.stats()
    assert s["used_snapshot_bytes"] <= 3 << 20 and s["evicted_snapshots"] >= 1, s
    drained = await c.drain()
    assert ("s", "snap-p") in drained, drained
    print("ok", {k: s[k] for k in ("requests", "result_hits", "snapshot_hits", "misses", "admitted",
                                    "evicted_entries", "evicted_snapshots", "used_bytes", "used_snapshot_bytes")})
    await c.close()


async def check_snapshot_rules(port_paper, port_gdsf):
    """Snapshot requests: the paper rule asks only for calls slower than create+restore
    (prior 2 s + 4 s); GDSF with one combined budget counts the chain since the last snapshot."""
    c = await TVCacheClient(port=port_paper, connections=1).connect()
    slow = await c.insert("t", ["build"], value="ok", runtime_ms=9000, tool="terminal")
    fast = await c.insert("t", ["build", "ls"], value="ok", runtime_ms=50, tool="terminal")
    read = await c.insert("t", ["build", "cat"], value="ok", runtime_ms=9000, tool="terminal", mutates_state=False)
    assert slow["want_snapshot"] and not fast["want_snapshot"] and not read["want_snapshot"], (slow, fast, read)
    await c.close()

    g = await TVCacheClient(port=port_gdsf, connections=1).connect()
    asks = []
    path = []
    for i in range(4):  # 2.5 s calls: none passes alone, the chain does at the third
        path.append(f"step{i}")
        r = await g.insert("t", list(path), value="ok", runtime_ms=2500, tool="terminal")
        asks.append(r["want_snapshot"])
        if r["want_snapshot"]:
            a = await g.insert("t", list(path), sandbox_id=f"snap{i}",
                               snapshot=dict(external_bytes=300_000, create_ms=500, restore_ms=500))
            assert a["sandbox_inserted"], a
    assert asks == [False, False, True, False], asks
    s = await g.stats()
    assert s["combined"] and s["snapshot_rule"] == "policy", s
    assert s["snapshots_requested"] == 1 and s["snapshots_attached"] == 1, s
    assert s["used_bytes"] >= 300_000 and s["used_snapshot_bytes"] == 0, s  # one combined budget
    print("ok snapshot rules", {k: s[k] for k in ("snapshots_requested", "snapshots_attached", "used_bytes")})
    await g.close()


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "target/release/tvcache")
    servers = []

    def start(port, *flags):
        env = dict(os.environ, TVCACHE_BIND=f"127.0.0.1:{port}", RUST_LOG="warn")
        servers.append(subprocess.Popen([binary, *flags], env=env))

    start(17878, "--cache-policy=lru", "--cache-capacity-mib=1", "--snapshot-capacity-mib=3")
    start(17879, "--cache-policy=lru", "--cache-capacity-mib=1", "--snapshot-rule=paper")
    start(17880, "--cache-policy=gdsf", "--cache-capacity-mib=8", "--combined-budget", "--snapshot-rule=policy")
    try:
        import time
        time.sleep(0.5)
        asyncio.run(check(17878))
        asyncio.run(check_snapshot_rules(17879, 17880))
    finally:
        for server in servers:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
