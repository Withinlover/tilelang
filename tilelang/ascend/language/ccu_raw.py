"""One entry per HCOMM CCU data-plane primitive, in native destination-first order.

Lengths are **bytes**. Resource IDs are TIR bindings, never host pointers. Actions
are asynchronous where the SDK takes an event. The caller owns the protocol.
"""

from contextlib import contextmanager
from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from tilelang.utils.language import to_tile_region
from . import _communication as comm
from .comm_rw import Channel

__all__ = (
    "Variable",
    "Address",
    "Event",
    "CcuBuffer",
    "LocalAddr",
    "RemoteAddr",
    "Array",
    "GetResByChannel",
    "LoadArg",
    "Load",
    "Store",
    "LocalCopy",
    "LocalReduce",
    "Read",
    "ReadReduce",
    "Write",
    "WriteReduce",
    "EventRecord",
    "EventWait",
    "LocalNotifyRecord",
    "LocalNotifyWait",
    "NotifyRecord",
    "NotifyWait",
    "WriteVariableWithNotify",
    "CCU_IF",
    "CCU_ELSE",
    "CCU_WHILE",
    "CCU_DO",
    "Loop",
    "LoopGroup",
    "Func",
    "CallFunc",
)


def _arg(value):
    value = comm._unwrap(value)
    if isinstance(value, _Array):
        return value.token
    if isinstance(value, str):
        return tirx.StringImm(value)
    if isinstance(value, int):
        return tirx.const(value, "int32" if -(2**31) <= value < 2**31 else "int64")
    return value


def _call(name, dtype, args):
    return comm._call("ccu_raw_" + name, dtype, *map(_arg, args))


def _bind(name, *args):
    return _T.bind(_call(name, "int32", args))


def _emit(name, *args):
    _T.evaluate(_call(name, "void", args))


def _peer(ch):
    ch = comm._unwrap(ch)
    if not isinstance(ch, Channel) or not arith.Analyzer().can_prove(ch.lane == 0):
        raise ValueError("CCU requires a UB_CTP channel on lane 0")
    return ch.peer


def _region(ref):
    if isinstance(ref, tirx.Var):
        return ref
    return to_tile_region(comm._region(ref, signal=False), "rw")


def Variable(initial=None):
    """Allocate without an assignment for LoadArg, or initialize explicitly."""
    return _bind("Variable") if initial is None else _bind("Variable", initial)


def Address(region):
    return _bind("Address", _region(region))


def Event():
    return _bind("Event")


def CcuBuffer():
    return _bind("CcuBuffer")


def LocalAddr(region):
    return _bind("LocalAddr", _region(region))


def RemoteAddr(region, peer):
    return _bind("RemoteAddr", _region(region), peer)


@dataclass(frozen=True)
class _Array:
    token: tirx.Var

    def __getitem__(self, index):
        return _bind("item", self.token, index)


def Array(kind, count):
    return _T.meta_var(_Array(_bind("Array", kind, count)))


def GetResByChannel(ch, index=0):
    return _bind("GetResByChannel", _peer(ch), index)


def LoadArg(var, index):
    _emit("LoadArg", var, index)


def Load(region, target, count=1):
    _emit("Load", _region(region), target, count)


def Store(region, value, count=1):
    _emit("Store", _region(region), value, count)


def LocalCopy(dst, src, nbytes, event, mask=1):
    _emit("LocalCopy", dst, src, nbytes, event, mask)


def LocalReduce(dst, src, nbytes, event, mask=1, *, op="sum"):
    """Use (dst, src) for GM or (buffer_array, buffer_count) for CCU slices."""
    _emit("LocalReduce", dst, src, nbytes, event, mask, op)


def Read(ch, dst, src, nbytes, event, mask=1):
    _emit("Read", _peer(ch), dst, src, nbytes, event, mask)


def ReadReduce(ch, dst, src, nbytes, event, mask=1, *, op="sum"):
    _emit("ReadReduce", _peer(ch), dst, src, nbytes, event, mask, op)


def Write(ch, dst, src, nbytes, event, mask=1):
    _emit("Write", _peer(ch), dst, src, nbytes, event, mask)


def WriteReduce(ch, dst, src, nbytes, event, mask=1, *, op="sum"):
    _emit("WriteReduce", _peer(ch), dst, src, nbytes, event, mask, op)


def EventRecord(event, mask=1):
    _emit("EventRecord", event, mask)


def EventWait(event, mask=1):
    _emit("EventWait", event, mask)


def LocalNotifyRecord(tag, mask=1):
    _emit("LocalNotifyRecord", tag, mask)


def LocalNotifyWait(tag, mask=1):
    _emit("LocalNotifyWait", tag, mask)


def NotifyRecord(ch, index=0, mask=4):
    _emit("NotifyRecord", _peer(ch), index, mask)


def NotifyWait(ch, index=0, mask=4):
    _emit("NotifyWait", _peer(ch), index, mask)


def WriteVariableWithNotify(ch, value, var_index=0, notify_index=0, mask=4):
    _emit("WriteVariableWithNotify", _peer(ch), value, var_index, notify_index, mask)


@contextmanager
def _scope(name, *args):
    _emit(name, *args)
    yield
    _emit("end")


def CCU_IF(cond):
    return _scope("CCU_IF", cond)


def CCU_ELSE():
    return _scope("CCU_ELSE")


def CCU_WHILE(cond):
    return _scope("CCU_WHILE", cond)


def CCU_DO(cond):
    """Record a do-while. The condition is evaluated after the body."""
    return _scope("CCU_DO", cond)


def Loop(body, iterations, *, byte_stride=0):
    return _bind("Loop", body, iterations, byte_stride)


def LoopGroup(*loops):
    _emit("LoopGroup", *loops)


@contextmanager
def Func(*formals):
    """Bind a CCU function. A hardware Loop requires a zero-argument body."""
    func = _bind("Func", *formals)
    yield func
    _emit("end")


def CallFunc(func, *args):
    _emit("CallFunc", func, *args)


def assign(var, value):
    """Variable assignment syntax, e.g. assign(i, i + 1), outside the 32 API entries."""
    _emit("assign", var, value)
