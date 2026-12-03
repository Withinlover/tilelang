"""Public Ascend communication DSL. Semantic levels share the same TIR."""

from tvm import arith
from tvm.script import tirx as _T

from . import distributed as _impl
from .distributed import get, put, rank, remote, signal, wait_signal, world_size

__all__ = (
    "rank", "world_size", "remote", "get", "put", "wait", "signal",
    "wait_signal", "channel", "read", "write", "release", "notify",
    "poll", "acquire",
)


def wait(work):
    """Wait for a Work's completion; only window Get also acquires payload."""
    work = _impl._unwrap(work)
    if not isinstance(work, _impl._Work):
        raise TypeError("T.wait expects an AIV communication Work")
    if work.kind in {"get", "put"}:
        # The AIN path uses the legacy wait intrinsic. In the Jetty path
        # WaitCompletion only acquires for Gets and drains for Puts.
        _impl.wait(work)
    elif work.kind in _impl._JETTY_STAGED:
        _impl.jetty.wait(work)
    elif work.kind in {"hcomm_read", "hcomm_write", "hcomm_notify", "signal_epoch"}:
        _impl.hcomm.wait(work)
    else:
        raise TypeError("T.wait does not accept this communication Work kind")


def channel(peer, *, queue=None):
    """Select a logical peer channel; this does not reserve a physical SQ."""
    if queue is not None:
        raise NotImplementedError("explicit queue binding is not available on this backend yet")
    return _impl.hcomm.channel(peer)


def _channel_region(ch, region, *, signal=False):
    ch = _impl._unwrap(ch)
    if not isinstance(ch, _impl._Channel):
        raise TypeError("expected a T.channel handle")
    ref = _impl._remote(region, signal=signal)
    if not arith.Analyzer().can_prove(ch.peer == ref.peer):
        raise ValueError("channel peer must match the remote region peer")
    return region


def read(ch, remote_src, dst):
    """Submit a channel read. Wait and acquire before consuming dst."""
    return _impl.hcomm.read(_channel_region(ch, remote_src), dst)


def write(ch, src, remote_dst):
    """Submit a channel write."""
    return _impl.hcomm.write(src, _channel_region(ch, remote_dst))


def notify(ch, remote_flag, epoch):
    """Submit a channel notification with no implicit write dependency."""
    return _impl.hcomm.notify(_channel_region(ch, remote_flag, signal=True), epoch)


def release(*, after):
    """Order a write or tuple of writes to one peer, without publishing a signal."""
    after = _impl._unwrap(after)
    writes = after if isinstance(after, tuple) else (after,)
    first = _impl._unwrap(writes[0]) if writes else None
    if not isinstance(first, _impl._Work) or first.destination is None:
        raise TypeError("T.release requires at least one write Work")
    writes = _impl._write_dependencies(first.destination, writes)
    # The release effect uses its first operand only for the target peer;
    # the original TIR takes a remote descriptor, not necessarily a flag.
    _T.evaluate(
        _impl._call("hcomm_release", "void", _impl._operand(first.destination, "w"), *(w.token for w in writes))
    )


poll = _impl.hcomm.poll
acquire = _impl.hcomm.acquire
