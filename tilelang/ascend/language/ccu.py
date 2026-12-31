"""CCU communication PrimFuncs and explicit asynchronous operations."""

from contextlib import contextmanager
from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from tilelang.utils.language import to_tile_region
from . import _communication as comm
from . import ccu_raw as raw  # noqa: F401
from .comm_rw import Channel

__all__ = (
    "local_copy",
    "read",
    "write",
    "read_reduce",
    "local_reduce",
    "write_reduce",
    "wait",
    "wait_all",
    "signal",
    "wait_peer",
    "send_value",
    "recv_value",
    "barrier",
)


@contextmanager
def CCU_kernel(*, mesh):
    """Mark a standalone CCU program. No thread bindings or device consumer."""
    if not isinstance(mesh, tuple) or len(mesh) != 1 or type(mesh[0]) is not int or not 2 <= mesh[0] <= 256:
        raise ValueError("CCU_kernel requires a one-dimensional static mesh of 2..256 ranks")
    _T.func_attr({"tl.ccu.program": 1, "tl.distributed.mesh_shape": list(mesh)})
    with _T.sblock("ccu_program"):
        _T.reads()
        _T.writes()
        yield comm.rank()


@dataclass(frozen=True)
class _Task:
    token: tirx.Var


def _peer(ch):
    ch = comm._unwrap(ch)
    if not isinstance(ch, Channel):
        raise ValueError("CCU requires a UB_CTP channel")
    if arith.Analyzer().can_prove(ch.lane == 0):
        return ch.peer
    return comm._call("ccu_route", "int32", ch.peer, ch.lane)


def _issue(name, src, dst, *extra):
    comm._match(src, dst)
    mode = "rw" if name.endswith("_reduce") else "w"
    call = comm._call("ccu_" + name, "int32", to_tile_region(src, "r"), to_tile_region(dst, mode), *extra)
    return _T.meta_var(_Task(_T.bind(call)))


def local_copy(src, dst):
    """Enqueue a local GM copy and return its completion token."""
    return _issue("local_copy", comm._region(src, signal=False), comm._region(dst, signal=False))


def _remote(ch, ref):
    peer = _peer(ch)
    ref = comm._remote(ref, signal=False)
    if not arith.Analyzer().can_prove(comm._unwrap(ch).peer == ref.peer):
        raise ValueError("CCU channel and remote region must agree on peer")
    return ref.region, peer


def read(ch, remote_src, dst):
    """Enqueue a pull from the peer into local GM."""
    src, peer = _remote(ch, remote_src)
    return _issue("read", src, comm._region(dst, signal=False), peer)


def write(ch, src, remote_dst):
    """Enqueue a push to the peer's GM."""
    dst, peer = _remote(ch, remote_dst)
    return _issue("write", comm._region(src, signal=False), dst, peer)


def read_reduce(ch, remote_src, dst, *, op="sum"):
    """Merge peer data into an initialized local destination in place."""
    if op not in ("sum", "min", "max"):
        raise ValueError("CCU read_reduce supports sum, min and max")
    src, peer = _remote(ch, remote_src)
    return _issue("read_reduce", src, comm._region(dst, signal=False), peer, tirx.StringImm(op))


def local_reduce(src, dst, *, op="sum"):
    """Accumulate a local source into an initialized GM destination."""
    if op not in ("sum", "min", "max"):
        raise ValueError("CCU local_reduce supports sum, min and max")
    return _issue("local_reduce", comm._region(src, signal=False), comm._region(dst, signal=False), tirx.StringImm(op))


def write_reduce(ch, src, remote_dst, *, op="sum"):
    """Accumulate into a peer's GM after its initialization is visible."""
    if op not in ("sum", "min", "max"):
        raise ValueError("CCU write_reduce supports sum, min and max")
    dst, peer = _remote(ch, remote_dst)
    return _issue("write_reduce", comm._region(src, signal=False), dst, peer, tirx.StringImm(op))


def barrier():
    """Rendezvous all ranks after explicitly completing outstanding work."""
    _T.evaluate(comm._call("ccu_barrier", "void"))


def _token(task):
    task = comm._unwrap(task)
    if not isinstance(task, _Task):
        raise TypeError("expected a CCU transfer token")
    return task.token


def wait(task):
    """Wait for one local completion."""
    _T.evaluate(comm._call("ccu_wait", "void", _token(task)))


def wait_all(*tasks):
    """Wait for exactly the specified outstanding transfers."""
    if not tasks:
        raise ValueError("empty CCU wait")
    _T.evaluate(comm._call("ccu_wait_all", "void", *map(_token, tasks)))


def _message(name, ch, key, *args):
    if not isinstance(key, str) or not key:
        raise ValueError("expected a nonempty logical CCU message key")
    dtype = "int32" if name == "recv_value" else "void"
    call = comm._call("ccu_" + name, dtype, _peer(ch), tirx.StringImm(key), *args)
    if name == "recv_value":
        return _T.bind(call)
    _T.evaluate(call)


def signal(ch, key):
    """Publish a named notification to a peer."""
    _message("signal", ch, key)


def wait_peer(ch, key):
    """Wait for a matching notification sent by a peer."""
    _message("wait_peer", ch, key)


def send_value(ch, key, value):
    """Send one nonnegative int32 scalar and notify the receiver."""
    _message("send_value", ch, key, comm._integer(value, "int32", "value", 0, 2**31 - 1))


def recv_value(ch, key):
    """Wait for a scalar and return the value published by the peer."""
    return _message("recv_value", ch, key)
