"""Standalone Raw CCU programs and independent NumPy oracles."""

import numpy as np
import pytest
from tvm import tirx

from tilelang.ascend import language as T
from tilelang.ascend.distributed import compile_ccu

C = T.ccu.raw
N = 64
SIZE = N * 4
NATIVE = set(
    [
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
    ]
)


def ring(world):
    """Left neighbour's data via pull, push and two different reduction paths."""

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((4, N), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            right = (rank + 1) % world
            prev = T.channel(left, protocol="ub_ctp")
            nxt = T.channel(right, protocol="ub_ctp")
            e = C.Event()
            x = C.LocalAddr(C.Address(X))
            remote = C.RemoteAddr(X, left)
            acc = C.LocalAddr(Y[0, :])
            C.LocalCopy(acc, x, SIZE, e, 1)
            C.LocalCopy(C.LocalAddr(Y[3, :]), x, SIZE, e, 2)
            C.Read(prev, C.LocalAddr(Y[1, :]), remote, SIZE, e, 4)
            C.Write(nxt, C.RemoteAddr(Y[2, :], right), x, SIZE, e, 8)
            C.EventWait(e, 15)
            C.NotifyRecord(prev)
            C.NotifyWait(nxt)
            C.ReadReduce(prev, acc, remote, SIZE, e, 1)
            C.WriteReduce(nxt, C.RemoteAddr(Y[3, :], right), x, SIZE, e, 2)
            C.EventWait(e, 3)

    return kernel


def slices(world):
    """Compare a two-buffer reduction with a GM reduction."""

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((2, N), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            prev = T.channel(left, protocol="ub_ctp")
            e = C.Event()
            pair = C.Array("CcuBuffer", 2)
            tmp = C.CcuBuffer()
            x = C.LocalAddr(X)
            dst = C.LocalAddr(Y[1, :])
            src = C.RemoteAddr(X, left)
            C.LocalCopy(pair[0], x, SIZE, e, 1)
            C.Read(prev, pair[1], src, SIZE, e, 2)
            C.Read(prev, tmp, src, SIZE, e, 4)
            C.EventWait(e, 7)
            C.LocalReduce(pair, 2, SIZE, e, 1)
            C.LocalCopy(dst, tmp, SIZE, e, 2)
            C.EventWait(e, 3)
            C.LocalCopy(C.LocalAddr(Y[0, :]), pair[0], SIZE, e, 1)
            C.LocalReduce(dst, x, SIZE, e, 2)
            C.EventWait(e, 3)

    return kernel


def mailbox(world):
    """Send a rank-specific scalar, gate a payload copy on the received value."""

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            right = (rank + 1) % world
            prev = T.channel(left, protocol="ub_ctp")
            nxt = T.channel(right, protocol="ub_ctp")
            sent = C.Variable(rank + 7)
            C.WriteVariableWithNotify(nxt, sent)
            C.NotifyWait(prev)
            received = C.GetResByChannel(prev)
            e = C.Event()
            C.EventRecord(e)
            C.EventWait(e)
            C.LocalNotifyRecord("payload")
            C.LocalNotifyWait("payload")
            with C.CCU_IF(received == left + 7):
                C.LocalCopy(C.LocalAddr(Y), C.LocalAddr(X), SIZE, e)
                C.EventWait(e)

    return kernel


def branch(world):
    """The same compiled program must select both branches using Host task data."""

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as _rank:
            choice = C.Variable()
            C.LoadArg(choice, 0)
            index = C.Variable(0)
            with C.CCU_WHILE(index != 2):
                C.assign(index, index + 1)
            words = C.Array("Variable", 2)
            with C.CCU_IF(choice == 3):
                C.Load(X[0:4], words, 2)
            with C.CCU_ELSE():
                C.Load(X[4:8], words, 2)
            with C.CCU_IF(index == 2):
                C.Store(Y[:4], words, 2)
            with C.CCU_DO(index != 3):
                C.assign(index, index + 1)
            with C.CCU_IF(index == 3):
                C.Store(Y[4:8], words, 2)

    return kernel


def functions(world):
    """Check hardware loop trip count and a separate function call."""

    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as _rank:
            index = C.Variable(0)
            with C.Func() as step:
                C.assign(index, index + 1)
            loop = C.Loop(step, 2)
            C.LoopGroup(loop)
            data = C.Variable()
            C.Load(X[:2], data)
            with C.Func(data) as save:
                C.Store(Y[:2], data)
            with C.CCU_IF(index == 2):
                C.CallFunc(save, data)

    return kernel


CASES = (ring, slices, mailbox, branch, functions)


def reference(build, x, args):
    left = np.roll(x, 1, axis=0)
    if build is ring:
        return np.stack((x + left, left, left, x + left), axis=1)
    if build is slices:
        return np.stack((x + left, x + left), axis=1)
    if build is mailbox:
        return x
    y = np.zeros_like(x)
    if build is branch:
        y[:, :4] = x[:, :4] if args == (3,) else x[:, 4:8]
        y[:, 4:8] = y[:, :4]
    elif build is functions:
        y[:, :2] = x[:, :2]
    else:
        raise AssertionError(build)
    return y


def raw_calls(kernel):
    seen = set()

    def visit(node):
        if isinstance(node, tirx.Call):
            name = getattr(node.op, "name", "")
            if name.startswith("tl.distributed.ccu_raw_"):
                seen.add(name.removeprefix("tl.distributed.ccu_raw_"))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    return seen - {"assign", "end", "item"}


@pytest.mark.parametrize("nbytes", (0, -1, SIZE + 4))
def test_raw_bounds(nbytes):
    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as _rank:
            C.LocalCopy(C.LocalAddr(Y), C.LocalAddr(X), nbytes, C.Event())

    with pytest.raises(ValueError, match="expected CCU integer"):
        compile_ccu(kernel)


def test_raw_channel_mismatch():
    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(3,)) as rank:
            ch = T.channel((rank + 1) % 3, protocol="ub_ctp")
            C.Read(ch, C.LocalAddr(Y), C.RemoteAddr(X, (rank + 2) % 3), SIZE, C.Event())

    with pytest.raises(ValueError, match="agree on peer"):
        compile_ccu(kernel)


def test_raw_rejects_overwritten_task_argument():
    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as _rank:
            choice = C.Variable(0)
            C.LoadArg(choice, 0)

    with pytest.raises(ValueError, match="fresh Variable"):
        compile_ccu(kernel)


def test_raw_rejects_unsupported_comparison():
    @T.prim_func
    def kernel(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as _rank:
            v = C.Variable(0)
            with C.CCU_WHILE(v < 2):
                C.assign(v, v + 1)

    with pytest.raises(ValueError, match="against an immediate"):
        compile_ccu(kernel)
