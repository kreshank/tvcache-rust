"""Async client for the Rust TVCache server's binary protocol (src/request_handler.rs).

All integers are big-endian. Strings carry a u16 or u32 byte length; a path is a u16 count of
u16 strings. Requests used here: 1 Insert, 2 Find, 4 UnrefSandbox, 7 DrainReclaimableSandboxes,
11 InsertMeasured (live-policy metadata), 12 PolicyStats.
"""
import asyncio
import json
import struct


def _u8(v): return struct.pack(">B", v)
def _u16(v): return struct.pack(">H", v)
def _u32(v): return struct.pack(">I", v)
def _u64(v): return struct.pack(">Q", v)


def _s16(s):
    b = s.encode()
    if len(b) > 0xFFFF:
        raise ValueError(f"string too long for u16 length ({len(b)} bytes)")
    return _u16(len(b)) + b


def _s32(s):
    b = s.encode()
    return _u32(len(b)) + b


def _path(path):
    return _u16(len(path)) + b"".join(_s16(p) for p in path)


class ServerError(RuntimeError):
    pass


class _Conn:
    def __init__(self, reader, writer):
        self.r, self.w = reader, writer

    async def call(self, payload):
        self.w.write(payload)
        await self.w.drain()
        return await self._response()

    async def _n(self, fmt):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, await self.r.readexactly(size))[0]

    async def _str(self, wide):
        n = await self._n(">I" if wide else ">H")
        return (await self.r.readexactly(n)).decode()

    async def _response(self):
        kind = await self._n(">B")
        if kind == 1:
            return dict(value_inserted=bool(await self._n(">B")), sandbox_inserted=bool(await self._n(">B")))
        if kind == 2:
            value = await self._str(True) if await self._n(">B") else None
            sandbox_path = None
            if await self._n(">B"):
                sandbox_path = [await self._str(False) for _ in range(await self._n(">H"))]
            sandbox_id = await self._str(False) if await self._n(">B") else None
            return dict(value=value, sandbox_path=sandbox_path, sandbox_id=sandbox_id)
        if kind == 3:
            raise ServerError(await self._str(True))
        if kind == 4:
            return json.loads(await self._str(True))
        if kind == 5:
            return dict(remaining_references=await self._n(">I"))
        if kind == 8:
            count = await self._n(">I")
            return [(await self._str(False), await self._str(False)) for _ in range(count)]
        raise ServerError(f"unexpected response type {kind}")


class TVCacheClient:
    """A small pool of persistent connections; each request holds one connection."""

    def __init__(self, host="127.0.0.1", port=7878, connections=16):
        self.host, self.port, self.size = host, port, connections
        self.pool = None

    async def connect(self, retries=100, delay=0.2):
        self.pool = asyncio.Queue()
        for _ in range(self.size):
            for attempt in range(retries):
                try:
                    reader, writer = await asyncio.open_connection(self.host, self.port)
                    break
                except OSError:
                    if attempt == retries - 1:
                        raise
                    await asyncio.sleep(delay)
            self.pool.put_nowait(_Conn(reader, writer))
        return self

    async def close(self):
        while self.pool and not self.pool.empty():
            conn = self.pool.get_nowait()
            conn.w.close()

    async def _call(self, payload):
        conn = await self.pool.get()
        try:
            return await conn.call(payload)
        finally:
            self.pool.put_nowait(conn)

    async def find(self, task_id, path):
        return await self._call(_u8(2) + _s16(task_id) + _path(path))

    async def insert(self, task_id, path, value=None, sandbox_id=None, runtime_ms=0, *, tool="",
                     mutates_state=True, snapshot=None):
        """snapshot: dict(external_bytes, create_ms, restore_ms) when sandbox_id is a snapshot.
        With a policy, the reply also has want_snapshot: snapshot this call's sandbox and attach it."""
        msg = _u8(11) + _s16(task_id) + _path(path) + _u32(min(int(runtime_ms), 2**32 - 1))
        msg += (_u8(1) + _s32(value)) if value is not None else _u8(0)
        msg += (_u8(1) + _s16(sandbox_id)) if sandbox_id is not None else _u8(0)
        msg += _u8(1 if mutates_state else 0) + _s16(tool)
        if snapshot is not None:
            msg += _u8(1) + _u64(int(snapshot["external_bytes"])) + _u32(int(snapshot["create_ms"])) \
                + _u32(int(snapshot["restore_ms"]))
        else:
            msg += _u8(0)
        return await self._call(msg)

    async def unref(self, task_id, sandbox_id):
        return await self._call(_u8(4) + _s16(task_id) + _s16(sandbox_id))

    async def drain(self):
        """Snapshots evicted by the policy and no longer referenced: [(task_id, sandbox_id)]."""
        return await self._call(_u8(7))

    async def stats(self):
        return await self._call(_u8(12))


class NullCache:
    """No-cache baseline with the client's interface: every lookup misses, nothing is stored,
    no snapshot is ever requested. Environments run unchanged and execute every call."""

    async def connect(self):
        return self

    async def find(self, task_id, path):
        return dict(value=None, sandbox_path=None, sandbox_id=None)

    async def insert(self, task_id, path, value=None, sandbox_id=None, runtime_ms=0, **_):
        return dict(value_inserted=False, sandbox_inserted=False, want_snapshot=False)

    async def unref(self, task_id, sandbox_id):
        return dict(remaining_references=0)

    async def drain(self):
        return []

    async def stats(self):
        return {"policy": "none"}

    async def close(self):
        pass

