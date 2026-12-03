"""Public Ascend communication DSL. Semantic levels share the same TIR."""

from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from . import _communication as _impl
from ._communication import get, put, rank, remote, signal, wait_signal, world_size

__all__ = (
    "rank", "world_size", "remote", "get", "put", "wait", "signal",
    "wait_signal", "read_signal", "quiet", "channel", "read", "write", "release", "notify",
    "poll", "acquire", "queue", "enqueue_read", "enqueue_write", "enqueue_signal", "commit",
)


def wait(work):
    """Wait for a Work's completion; only window Get also acquires payload."""
    work = _impl._unwrap(work)
    if not isinstance(work, _impl._Work):
        raise TypeError("T.wait expects an AIV communication Work")
    if work.kind in {"get", "put"}:
        op = "wait"
    elif work.kind in _impl._JETTY_STAGED:
        op = "jetty_wait_transport"
    elif work.kind in {"hcomm_read", "hcomm_write", "hcomm_notify", "signal_epoch"}:
        op = "hcomm_wait_transport"
    else:
        raise TypeError("T.wait does not accept this communication Work kind")
    _T.evaluate(_impl._call(op, "void", work.token))


@dataclass(frozen=True)
class _Queue:
    slot: int
    owner: int


@dataclass(frozen=True)
class _BoundChannel:
    peer: tirx.PrimExpr
    queue: _Queue


def queue(slot, *, owner, exclusive=True):
    """Declare a logical exclusive queue; EP2 v1 supports only AIV 0 / slot 0."""
    if type(slot) is not int or type(owner) is not int or type(exclusive) is not bool:
        raise TypeError("T.queue requires static integer slot and owner, and bool exclusive")
    if (slot, owner, exclusive) != (0, 0, True):
        raise NotImplementedError("EP2 Jetty ABI supports only exclusive slot 0 on AIV 0")
    return _T.meta_var(_Queue(slot, owner))


def channel(peer, *, queue=None):
    """Select a logical peer channel; this does not reserve a physical SQ."""
    ch = _impl._Channel(_impl._integer(peer, "int32", "peer", 0, 2**31 - 1))
    if queue is None:
        return _T.meta_var(ch)
    q = _impl._unwrap(queue)
    if not isinstance(q, _Queue):
        raise TypeError("queue must be a T.queue handle")
    return _T.meta_var(_BoundChannel(ch.peer, q))


def _channel_region(ch, region, *, signal=False, explicit=False):
    ch = _impl._unwrap(ch)
    if not isinstance(ch, (_impl._Channel, _BoundChannel)):
        raise TypeError("expected a T.channel handle")
    if explicit and not isinstance(ch, _BoundChannel):
        raise TypeError("enqueue requires a T.channel bound to a T.queue")
    if not explicit and isinstance(ch, _BoundChannel):
        raise NotImplementedError("a bound T.channel currently supports explicit enqueue only")
    ref = _impl._remote(region, signal=signal)
    if not arith.Analyzer().can_prove(ch.peer == ref.peer):
        raise ValueError("channel peer must match the remote region peer")
    return region


def enqueue_read(ch, remote_src, dst):
    """Stage a read on the channel's queue; issue it with T.commit(q)."""
    return _impl._read("jetty_read", _channel_region(ch, remote_src, explicit=True), dst)


def enqueue_write(ch, src, remote_dst):
    """Stage a write on the channel's queue."""
    return _impl._write("jetty_write", src, _channel_region(ch, remote_dst, explicit=True))


def enqueue_signal(ch, remote_flag, epoch):
    """Stage a notification without implying any payload ordering."""
    return _notify("jetty_signal", _channel_region(ch, remote_flag, signal=True, explicit=True), epoch)


def commit(q):
    """Publish the staged prefix of the single supported logical queue."""
    q = _impl._unwrap(q)
    if not isinstance(q, _Queue):
        raise TypeError("T.commit expects a T.queue handle")
    # The verifier replaces the static slot with the exact SSA Work sequence
    # before lowering to target TIR.
    _T.evaluate(_impl._call("jetty_commit_batch", "void", tirx.const(q.slot, "int32")))


def read(ch, remote_src, dst):
    """Submit a channel read. Wait and acquire before consuming dst."""
    return _impl._read("hcomm_read", _channel_region(ch, remote_src), dst)


def write(ch, src, remote_dst):
    """Submit a channel write."""
    return _impl._write("hcomm_write", src, _channel_region(ch, remote_dst))


def notify(ch, remote_flag, epoch):
    """Submit a channel notification with no implicit write dependency."""
    return _notify("hcomm_notify", _channel_region(ch, remote_flag, signal=True), epoch)


def _notify(name, remote_flag, epoch):
    flag = _impl._remote(remote_flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    return _impl._submit(name, _impl._operand(flag, "w"), epoch, peer=flag.peer)


def release(*, after):
    """Order a write or tuple of writes to one peer, without publishing a signal."""
    after = _impl._unwrap(after)
    writes = after if isinstance(after, tuple) else (after,)
    first = _impl._unwrap(writes[0]) if writes else None
    if not isinstance(first, _impl._Work) or first.destination is None:
        raise TypeError("T.release requires at least one write Work")
    writes = _impl._write_dependencies(first.destination, writes, operation="T.release(after=...)")
    # The release effect uses its first operand only for the target peer;
    # the original TIR takes a remote descriptor, not necessarily a flag.
    _T.evaluate(
        _impl._call("hcomm_release", "void", _impl._operand(first.destination, "w"), *(w.token for w in writes))
    )


def poll(flag, epoch):
    """Wait for an exact epoch without acquiring the payload."""
    slot = _impl._region(flag, signal=True)
    epoch = _impl._integer(epoch, "uint64", "signal epoch", 1, 2**64 - 1)
    _T.evaluate(_impl._call("hcomm_poll", "void", _impl.to_tile_region(slot, "r"), epoch))


def acquire(*regions):
    """Make exclusively owned clean local data visible after completion."""
    if not regions:
        raise ValueError("T.acquire requires at least one local data region")
    for value in regions:
        region = _impl._region(_impl._unwrap(value), signal=False)
        _T.evaluate(_impl._call("hcomm_acquire", "void", _impl.to_tile_region(region, "r")))


def read_signal(flag):
    """Sample a uint64 signal once, without making payload visible."""
    slot = _impl._region(flag, signal=True)
    return _impl._call("hcomm_read_signal", "uint64", _impl.to_tile_region(slot, "r"))


def quiet(*, peer=None):
    """Drain already-published work on the current submitter's queue."""
    if peer is None:
        peer = tirx.const(-1, "int32")
    else:
        peer = _impl._integer(peer, "int32", "peer", 0, 2**31 - 1)
    _T.evaluate(_impl._call("hcomm_quiet", "void", peer))
