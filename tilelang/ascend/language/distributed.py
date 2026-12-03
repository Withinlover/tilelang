"""AIN-style peer operations, Hcomm transfer controls and Jetty scheduling.

All lengths and indices are in elements. HCCL handles, physical addresses,
memory ordering implementation and request lowering do not belong in this IR.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

from tvm import arith, ir, tirx
from tvm.script import tirx as _T

from tilelang.language.kernel import kernel_launch_factory

from .kernel import Kernel as LocalKernel, MixedKernel

from tilelang.utils.language import to_buffer_region, to_tile_region

__all__ = ["Kernel", "rank", "world_size", "remote", "put", "get", "wait", "signal", "wait_signal", "hcomm", "jetty"]

_DATA_DTYPES = {"int32", "float32"}


@dataclass(frozen=True)
class _Remote:
    region: tirx.BufferRegion
    peer: tirx.PrimExpr
    is_signal: bool


@dataclass(frozen=True)
class _Channel:
    peer: tirx.PrimExpr


@dataclass(frozen=True)
class _Work:
    token: tirx.Var
    kind: str
    peer: tirx.PrimExpr | None
    destination: _Remote | None = None


def _unwrap(value):
    return value.value if isinstance(value, _T.meta_var) else value


def _call(name, dtype, *args):
    return tirx.Call(dtype, ir.Op.get("tl.distributed." + name), list(args))


def rank():
    """Logical rank in the active world."""
    return _call("rank", "int32")


def world_size():
    """Number of ranks in the active world."""
    return _call("world_size", "int32")


@kernel_launch_factory
@contextmanager
def Kernel(*, mesh, blocks: int, mixed: bool = False, prelude: str | None = None):
    """Bind logical mesh coordinates followed by the local block ID.

    Mesh is a static shape (1 or 2 dimensions). The host establishes
    communicator rank order in row-major mesh order; it may place those
    ranks on arbitrary devices. This does not infer physical topology or
    add any synchronization. mixed=True reuses the one-active-AIV launch.
    """
    if not isinstance(mesh, tuple) or not 1 <= len(mesh) <= 2 or any(type(n) is not int or n <= 0 for n in mesh):
        raise ValueError("mesh must be a tuple of one or two positive static extents")
    if prod(mesh) > 2**31 - 1:
        raise ValueError("mesh size exceeds int32 rank range")
    if type(blocks) is not int or blocks <= 0:
        raise ValueError("blocks must be a positive static integer")
    if type(mixed) is not bool:
        raise TypeError("mixed must be a bool")
    _T.func_attr({"tl.distributed.mesh_shape": list(mesh)})
    frame = MixedKernel(blocks, sids=1, prelude=prelude) if mixed else LocalKernel(blocks, prelude=prelude)
    with frame as binding:
        bx = binding[0] if mixed else binding
        r = rank()
        coords = (r,) if len(mesh) == 1 else (r // mesh[1], r % mesh[1])
        yield (*coords, bx)


def _integer(value, dtype, name, lo, hi):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a scalar integer")
    if isinstance(value, int):
        if not lo <= value <= hi:
            raise ValueError(f"{name} is outside [{lo}, {hi}]")
        if dtype == "uint64" and value >= 2**63:
            return tirx.Cast("uint64", tirx.const(value - 2**64, "int64"))
        return tirx.const(value, dtype)
    if not isinstance(value, tirx.PrimExpr) or not str(value.dtype).startswith(("int", "uint")) or "x" in str(value.dtype):
        raise TypeError(f"{name} must be a scalar integer")
    value = arith.Analyzer().simplify(value)
    if isinstance(value, tirx.IntImm) and not lo <= value.value <= hi:
        raise ValueError(f"{name} is outside [{lo}, {hi}]")
    if dtype == "int32" and value.dtype != "int32":
        raise TypeError(f"{name} must be int32")
    return value if value.dtype == dtype else tirx.Cast(dtype, value)


def _region(value, *, signal):
    r = to_buffer_region(value)
    if r.buffer.scope() != "global":
        raise ValueError("P0 communication requires a GM buffer")
    dtype = str(r.buffer.dtype)
    if signal and dtype != "uint64":
        raise TypeError("A signal slot must be uint64")
    if not signal and dtype not in _DATA_DTYPES:
        raise TypeError("P0 data windows must be int32 or float32")
    analyzer = arith.Analyzer()
    for bound, dim in zip(r.region, r.buffer.shape):
        if any(analyzer.can_prove(c) for c in (bound.min < 0, bound.extent < 0, bound.min + bound.extent > dim)):
            raise ValueError("Communication slice is out of bounds")
    stride = 1
    for dim, actual in reversed(list(zip(r.buffer.shape, r.buffer.strides))):
        if not analyzer.can_prove(actual == stride):
            raise ValueError("P0 requires compact row-major GM storage")
        stride *= dim
    if signal:
        if not all(analyzer.can_prove(b.extent == 1) for b in r.region):
            raise ValueError("Expected exactly one uint64 signal slot")
    else:
        nonempty = not any(analyzer.can_prove(b.extent == 0) for b in r.region)
        if nonempty:
            outer_multi = False
            for b, dim in zip(r.region, r.buffer.shape):
                if outer_multi and not (analyzer.can_prove(b.min == 0) and analyzer.can_prove(b.extent == dim)):
                    raise ValueError("P0 requires a contiguous GM tile")
                outer_multi |= not analyzer.can_prove(b.extent <= 1)
    return r


def remote(region, *, peer):
    """Describe a registered data region or a single signal slot on a peer."""
    p = _integer(peer, "int32", "peer", 0, 2**31 - 1)
    is_signal = str(to_buffer_region(region).buffer.dtype) == "uint64"
    return _T.meta_var(_Remote(_region(region, signal=is_signal), p, is_signal))


def _remote(value, *, signal):
    value = _unwrap(value)
    if not isinstance(value, _Remote) or value.is_signal != signal:
        kind = "signal slot" if signal else "data region"
        raise TypeError(f"Expected TD.remote(...) describing a {kind}")
    return value


def _operand(ref, access):
    return _call("remote", "handle", to_tile_region(ref.region, access), ref.peer)


def _match(a, b):
    if a.buffer.dtype != b.buffer.dtype:
        raise TypeError("Transfer source and destination must have matching dtypes")
    analyzer = arith.Analyzer()

    def shape(r):
        return [x.extent for x in r.region if not analyzer.can_prove(x.extent == 1)]

    lhs, rhs = shape(a), shape(b)
    if len(lhs) != len(rhs) or any(not analyzer.can_prove(x == y) for x, y in zip(lhs, rhs)):
        raise ValueError("Transfer source and destination must have matching tile shapes")


def _submit(name, *args, peer=None, destination=None):
    # Emit once at submission, not on TD.wait or each reuse of a Work.
    return _T.meta_var(_Work(_T.bind(_call(name, "handle", *args)), name, peer, destination))


def _write(name, src, remote_dst):
    src = _region(src, signal=False)
    ref = _remote(remote_dst, signal=False)
    _match(src, ref.region)
    return _submit(name, to_tile_region(src, "r"), _operand(ref, "w"), peer=ref.peer, destination=ref)


def put(src, remote_dst):
    """Submit a write; wait on the returned Work before reusing src."""
    return _write("put", src, remote_dst)


_JETTY_STAGED = {"jetty_write", "jetty_read", "jetty_signal"}


class _Jetty:
    """Experimental Jetty schedule controls; uses the current rank's one SQ."""

    @staticmethod
    def enqueue_write(src, remote_dst):
        """Stage a Write WQE without ringing the doorbell."""
        return _write("jetty_write", src, remote_dst)

    @staticmethod
    def enqueue_read(remote_src, dst):
        """Stage a READ WQE. Commit, wait and acquire before consuming dst."""
        return _read("jetty_read", remote_src, dst)

    @staticmethod
    def enqueue_signal(remote_signal, epoch):
        """Stage an inline uint64 generation write; no implicit release."""
        ref = _remote(remote_signal, signal=True)
        epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
        return _submit("jetty_signal", _operand(ref, "w"), epoch, peer=ref.peer)

    @staticmethod
    def wait(work):
        """Wait for transport completion only; does not acquire payload."""
        work = _unwrap(work)
        if not isinstance(work, _Work) or work.kind not in _JETTY_STAGED:
            raise TypeError("TD.jetty.wait expects a Jetty enqueue request")
        _T.evaluate(_call("jetty_wait_transport", "void", work.token))

    @staticmethod
    def release(remote_signal, *writes):
        """Order committed writes before later publication. Does not signal."""
        ref = _remote(remote_signal, signal=True)
        writes = _write_dependencies(ref, writes)
        if not writes:
            raise ValueError("TD.jetty.release requires at least one write")
        _T.evaluate(_call("jetty_release", "void", _operand(ref, "w"), *(w.token for w in writes)))

    @staticmethod
    def poll(local_signal, epoch):
        """Wait for the exact generation; does not acquire payload."""
        slot = _region(local_signal, signal=True)
        epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
        _T.evaluate(_call("jetty_poll", "void", to_tile_region(slot, "r"), epoch))

    @staticmethod
    def acquire(*regions):
        """Acquire exclusively owned clean cache lines after CQ or poll."""
        if not regions:
            raise ValueError("TD.jetty.acquire requires at least one local data region")
        for value in regions:
            region = _region(_unwrap(value), signal=False)
            _T.evaluate(_call("jetty_acquire", "void", to_tile_region(region, "r")))

    @staticmethod
    def commit(*works):
        """Ring one doorbell for consecutive staged requests, in enqueue order."""
        works = tuple(_unwrap(w) for w in works)
        if not 1 <= len(works) <= 8:
            raise ValueError("TD.jetty.commit expects 1 to 8 staged requests")
        if any(not isinstance(w, _Work) or w.kind not in _JETTY_STAGED for w in works):
            raise TypeError("TD.jetty.commit expects Jetty enqueue requests")
        if len({w.token for w in works}) != len(works):
            raise ValueError("Duplicate TD.jetty.commit request")
        analyzer = arith.Analyzer()
        if any(not analyzer.can_prove(w.peer == works[0].peer) for w in works[1:]):
            raise ValueError("TD.jetty.commit requires requests to the same peer")
        _T.evaluate(_call("jetty_commit_batch", "void", *(w.token for w in works)))


jetty = _Jetty()


def _read(name, remote_src, dst):
    ref = _remote(remote_src, signal=False)
    dst = _region(dst, signal=False)
    _match(ref.region, dst)
    return _submit(name, _operand(ref, "r"), to_tile_region(dst, "w"), peer=ref.peer)


def get(remote_src, dst):
    """Submit a read; wait on the returned Work before consuming dst."""
    return _read("get", remote_src, dst)


def wait(work):
    """Wait for the local completion point (not remote consumption)."""
    work = _unwrap(work)
    if not isinstance(work, _Work):
        raise TypeError("TD.wait expects a Work returned by a TD submission")
    _T.evaluate(_call("wait", "void", work.token))


def _counter(value, *, increment):
    return _integer(value, "uint64", "signal increment" if increment else "signal threshold", int(increment), 2**64 - 1)


def _legacy_put_signal(src, remote_dst, *, signal, value=1):
    """Submit a write followed by a single release publication, even if empty."""
    src = _region(src, signal=False)
    ref, flag = _remote(remote_dst, signal=False), _remote(signal, signal=True)
    _match(src, ref.region)
    if not arith.Analyzer().can_prove(ref.peer == flag.peer):
        raise ValueError("Payload and signal must identify the same peer")
    return _submit("put_signal", to_tile_region(src, "r"), _operand(ref, "w"), _operand(flag, "rw"), _counter(value, increment=True))


def _legacy_signal(remote_signal, *, value=1):
    """Legacy AIN counter increment, for the old diagnostic fixtures."""
    ref = _remote(remote_signal, signal=True)
    return _submit("signal", _operand(ref, "rw"), _counter(value, increment=True))


def _write_dependencies(ref, after):
    after = _unwrap(after)
    works = tuple(_unwrap(w) for w in after) if isinstance(after, tuple) else (_unwrap(after),)
    analyzer = arith.Analyzer()
    for work in works:
        if not isinstance(work, _Work) or work.kind not in {"put", "hcomm_write", "jetty_write"}:
            raise TypeError("TD.signal(after=...) expects TD.put, TD.hcomm.write or TD.jetty.enqueue_write requests")
        if not analyzer.can_prove(work.peer == ref.peer):
            raise ValueError("TD.signal dependencies must target the same rank as the signal")
    if len({w.token for w in works}) != len(works):
        raise ValueError("Duplicate TD.signal dependency")
    return works


def signal(remote_signal, epoch, *, after=()):
    """Publish a generation without moving payload.

    ``after`` is one write Work or a static tuple of write Work to the same
    peer. Explicit Jetty writes must have been committed first.
    All writes must be remotely ordered before this notification. Slot reuse
    requires a separate consumer acknowledgement and is not implied here.
    """
    ref = _remote(remote_signal, signal=True)
    works = _write_dependencies(ref, after)
    epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    return _submit("signal_epoch", _operand(ref, "w"), epoch, *(w.token for w in works), peer=ref.peer)


def wait_signal(local_signal, epoch, *, acquire=()):
    """Wait for an exact generation, then acquire the listed local GM regions.

    An empty tuple waits for the control signal only. The caller must not let
    the producer skip this generation or overwrite data before consumption.
    """
    slot = _region(local_signal, signal=True)
    acquire = _unwrap(acquire)
    payloads = acquire if isinstance(acquire, tuple) else (acquire,)
    regions = [to_tile_region(_region(_unwrap(value), signal=False), "r") for value in payloads]
    epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_call("wait_signal", "void", to_tile_region(slot, "r"), epoch, *regions))


class _Hcomm:
    """CommRW-style channel operations; no physical SQ/CQ or doorbell control.

    For this pilot there is one logical channel per peer. All operations use
    the same Work and registered-region descriptors as the other DSL levels.
    """

    @staticmethod
    def channel(peer):
        """Select the logical channel to peer, not a hardware queue ID."""
        return _T.meta_var(_Channel(_integer(peer, "int32", "peer", 0, 2**31 - 1)))

    @staticmethod
    def remote(region, *, channel):
        """Bind a registered window to a logical channel."""
        channel = _unwrap(channel)
        if not isinstance(channel, _Channel):
            raise TypeError("Expected a TD.hcomm.channel(...)")
        return remote(region, peer=channel.peer)

    @staticmethod
    def write(src, remote_dst):
        """Submit a channel write and return its Work."""
        return _write("hcomm_write", src, remote_dst)

    @staticmethod
    def read(remote_src, dst):
        """Submit a channel read and return its Work."""
        return _read("hcomm_read", remote_src, dst)

    @staticmethod
    def wait(work):
        """Wait for transport completion; a read still requires acquire."""
        work = _unwrap(work)
        if not isinstance(work, _Work):
            raise TypeError("TD.hcomm.wait expects a Work returned by a TD submission")
        _T.evaluate(_call("hcomm_wait_transport", "void", work.token))

    @staticmethod
    def release(remote_signal, *writes):
        """Order writes to this channel before publishing a notification."""
        ref = _remote(remote_signal, signal=True)
        writes = _write_dependencies(ref, writes)
        if not writes:
            raise ValueError("TD.hcomm.release requires at least one write")
        _T.evaluate(_call("hcomm_release", "void", _operand(ref, "w"), *(w.token for w in writes)))

    @staticmethod
    def notify(remote_signal, epoch):
        """Submit an inline generation notification, without implicit release."""
        ref = _remote(remote_signal, signal=True)
        epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
        return _submit("hcomm_notify", _operand(ref, "w"), epoch, peer=ref.peer)

    @staticmethod
    def poll(local_signal, epoch):
        """Wait for an exact generation without acquiring payload."""
        slot = _region(local_signal, signal=True)
        epoch = _integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
        _T.evaluate(_call("hcomm_poll", "void", to_tile_region(slot, "r"), epoch))

    @staticmethod
    def acquire(*regions):
        """Make clean, exclusively owned local data visible after completion."""
        if not regions:
            raise ValueError("TD.hcomm.acquire requires at least one local data region")
        for value in regions:
            region = _region(_unwrap(value), signal=False)
            _T.evaluate(_call("hcomm_acquire", "void", to_tile_region(region, "r")))


hcomm = _Hcomm()


def _legacy_wait_until(signal, *, value):
    """Wait for a local uint64 counter >= value with logical acquire semantics."""
    slot = _region(signal, signal=True)
    _T.evaluate(_call("wait_until", "void", to_tile_region(slot, "r"), _counter(value, increment=False)))
