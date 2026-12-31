"""One process, one host thread per rank. Only descriptors and control cross threads."""

import ctypes as C
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Barrier, BrokenBarrierError, Lock, get_ident, local

from . import native
from .compiler import Program

_runtime_lock = Lock()
_host = None
_users = 0
_current = local()


def _acquire():
    global _host, _users
    with _runtime_lock:
        if not _users:
            _host = native.Host()
        _users += 1
        return _host


def _release():
    global _host, _users
    with _runtime_lock:
        _users -= 1
        if not _users:
            if _host.owns_acl:
                _host.finalize()
            _host = None


@dataclass(frozen=True, repr=False)
class TensorHandle:
    addr: int
    token: int
    shape: tuple


@dataclass(frozen=True, repr=False)
class Registered:
    program: Program
    handle: int
    library: object
    arguments: object


class DeviceTensor:
    """Context-owned, contiguous ACL memory, initialized from a host array."""

    def __init__(self, ctx, array):
        self._ctx = ctx
        self.shape, self.nbytes = array.shape, array.nbytes
        self._ptr = C.c_void_p()
        try:
            ctx._host.call("Allocate", C.byref(self._ptr), array.ctypes.data, self.nbytes)
        except BaseException:
            if self._ptr.value:
                ctx._host.free(self._ptr)
            raise

    def data_ptr(self):
        self._ctx._check()
        return self._ptr.value

    def numpy(self):
        import numpy as np

        self._ctx.synchronize()
        data = np.empty(self.shape, np.float32)
        self._ctx._host.call("Download", data.ctypes.data, self.data_ptr(), data.nbytes)
        return data


class CcuGroup:
    """Run a rank function on visible devices 0..world-1 using a matching rank table."""

    def __init__(self, world, rank_table=None, *, timeout=90):
        if type(world) is not int or not 2 <= world <= 256 or not 0 < timeout <= 1800:
            raise ValueError("expected 2..256 ranks and timeout in (0, 1800] seconds")
        table = rank_table or os.getenv("TL_CCU_RANK_TABLE")
        if not table:
            raise ValueError("provide rank_table or TL_CCU_RANK_TABLE")
        self.table = Path(table).resolve(strict=True)
        self.world, self.timeout = world, timeout
        self._validate_table()
        self._running = Lock()

    def _validate_table(self):
        data = json.loads(self.table.read_text())
        ranks = sorted(data["rank_list"], key=lambda r: int(r["rank_id"]))
        if [int(r["rank_id"]) for r in ranks] != list(range(self.world)):
            raise ValueError("rank table and CCU mesh disagree")
        visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
        devices = list(map(int, visible.split(","))) if visible else list(range(self.world))
        if len(set(devices[: self.world])) != self.world or [int(r["device_id"]) for r in ranks] != devices[: self.world]:
            raise ValueError("rank table devices do not match ASCEND_RT_VISIBLE_DEVICES")

    def exchange(self, rank, label, value):
        self._slots[rank] = label, value
        self._barrier.wait()
        snapshot = tuple(self._slots)
        self._barrier.wait()
        if any(key != label for key, _ in snapshot):
            raise ValueError("CCU ranks disagree on program, parameters or collective order")
        return tuple(data for _, data in snapshot)

    def _worker(self, rank, function):
        try:
            with CcuContext._open(self, rank) as ctx:
                _current.context = ctx
                result = function(ctx)
                if not ctx._closed:
                    ctx.synchronize()
                self.exchange(rank, "close", None)
                return result
        except BaseException:
            self._barrier.abort()
            raise
        finally:
            _current.context = None

    def run(self, function):
        if os.getenv("HCCL_OP_EXPANSION_MODE") != "CCU_SCHED":
            raise RuntimeError("set HCCL_OP_EXPANSION_MODE=CCU_SCHED before initializing HCCL")
        if not self._running.acquire(blocking=False):
            raise RuntimeError("this CCU group is already active")
        try:
            self._barrier = Barrier(self.world, timeout=self.timeout)
            self._slots = [None] * self.world
            return self._run(function)
        finally:
            self._slots = []
            self._running.release()

    def _run(self, function):
        self.host = _acquire()
        try:
            with ThreadPoolExecutor(self.world) as pool:
                workers = [pool.submit(self._worker, i, function) for i in range(self.world)]
            for worker in workers:
                if worker.exception() and not isinstance(worker.exception(), BrokenBarrierError):
                    worker.result()
            return [w.result() for w in workers]
        finally:
            _release()


class CcuContext:
    """Dedicated HCCL domain, ACL stream and registration cache for one rank."""

    @classmethod
    def get(cls):
        """Get the live context for this CcuGroup worker without creating another domain."""
        ctx = getattr(_current, "context", None)
        if ctx is None:
            raise RuntimeError("CcuContext.get() requires a CcuGroup.run worker")
        ctx._check()
        return ctx

    @classmethod
    def _open(cls, group, rank):
        ctx = cls(group, rank)
        try:
            ctx._host.call("Open", C.byref(ctx._r), os.fsencode(group.table), rank, group.world)
        except BaseException:
            ctx.close()
            raise
        return ctx

    def __init__(self, group, rank):
        if type(rank) is not int or not 0 <= rank < group.world:
            raise ValueError("rank outside CCU group")
        self._host, self._group = group.host, group
        self._host.set_device(rank)
        self._owner = get_ident()
        self._r = native.Resources()
        self._device = rank
        self._cache, self._inflight, self._owned = {}, [], []
        self._closed = False
        self.registration_count = self.launch_count = 0

    def _check(self):
        if self._closed:
            raise RuntimeError("closed CCU context")
        if get_ident() != self._owner or self._host.current() != self._device:
            raise RuntimeError("CCU context used on the wrong thread or device")

    @property
    def rank(self):
        return self._r.rank

    @property
    def world_size(self):
        return self._r.world

    @property
    def comm(self):
        self._check()
        return self._r.comm

    @property
    def instance(self):
        self._check()
        return self._r.instance

    def get_channel(self, peer, lane=0):
        self._check()
        if type(peer) is not int or peer == self.rank or not 0 <= peer < self.world_size:
            raise ValueError("invalid CCU channel peer")
        if type(lane) is not int or not 0 <= lane < 32:
            raise ValueError("invalid CCU lane")
        # UB_CTP has no physical lane field. The compiler multiplexes completions.
        return self._r.channels[peer]

    def get_channels(self, peers=None, lane=0):
        if peers is None:
            peers = [p for p in range(self.world_size) if p != self.rank]
        return {(p, lane): self.get_channel(p, lane) for p in peers}

    def get_thread(self):
        self._check()
        return self._r.thread

    def get_stream(self):
        self._check()
        return self._r.stream

    def tensor(self, data):
        """Allocate context-owned device memory and upload one FP32 NumPy array."""
        import numpy as np

        self._check()
        if not isinstance(data, np.ndarray) or data.dtype != np.float32 or not data.size:
            raise ValueError("expected a nonempty FP32 NumPy array")
        tensor = DeviceTensor(self, np.ascontiguousarray(data))
        self._owned.append(tensor)
        return tensor

    def _memory(self, tensor):
        self._check()
        if isinstance(tensor, DeviceTensor):
            if tensor._ctx is not self:
                raise ValueError("foreign CCU allocation")
            return tensor.data_ptr(), tensor.nbytes
        import torch

        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "npu" or tensor.device.index != self._device:
            raise TypeError("expected a local NPU tensor")
        if not tensor.is_contiguous() or tensor.dtype != torch.float32 or not tensor.numel():
            raise ValueError("expected a contiguous nonempty FP32 tensor")
        return tensor.data_ptr(), tensor.numel() * 4

    def get_memory_token(self, tensor):
        address, size = self._memory(tensor)
        token = C.c_uint64()
        self._host.token(address, size, C.byref(token))
        return token.value

    def get_tensor_handle(self, tensor):
        address, _ = self._memory(tensor)
        return TensorHandle(address, self.get_memory_token(tensor), tuple(tensor.shape))

    def exchange_tensor_handles(self, tensors, *, signature=()):
        local = tuple(self.get_tensor_handle(t) for t in tensors)
        return self._group.exchange(self.rank, ("handles", signature), local)

    def get_program(self, program):
        self._check()
        if not isinstance(program, Program) or program.world_size != self.world_size:
            raise ValueError("expected a compiled CCU program for this mesh")
        return self._cache.get(program.key)

    def register_program(self, program):
        previous = self.get_program(program)
        if previous is not None:
            return previous
        if self._inflight:
            self.synchronize()
        registered = Registered(program, *native.register(program, self._r))
        self._cache[program.key] = registered
        self.registration_count += 1
        return registered

    def _bind(self, program, tensors, choice, raw):
        if program.choices:
            if type(choice) is not int or choice not in program.choices:
                raise ValueError("choice outside compiled CCU domain")
        elif choice is not None:
            raise ValueError("unexpected CCU choice")
        if len(raw) != program.raw_args or any(type(x) is not int or not 0 <= x < 2**64 for x in raw):
            raise ValueError(f"expected {program.raw_args} raw uint64 arguments")
        ranges = [self._memory(t) for t in tensors]
        if tuple(tuple(t.shape) for t in tensors) != program.shapes:
            raise ValueError("CCU tensor shape mismatch")
        (x, nx), (y, ny) = ranges
        if x < y + ny and y < x + nx:
            raise ValueError("CCU X and Y must not alias")
        handles = self.exchange_tensor_handles(tensors, signature=(program.key, choice, raw))
        words = []
        for slot in program.layout[self.rank]:
            if isinstance(slot, tuple):
                handle = handles[slot[0]][slot[1]]
                words.extend((handle.addr, handle.token))
            elif slot == "choice":
                words.append(choice)
            else:
                words.append(raw[slot])
        return (C.c_uint64 * len(words))(*words)

    def launch(self, registered, x, y, *, choice=None, task_args=()):
        if not isinstance(registered, Registered) or self.get_program(registered.program) is not registered:
            raise ValueError("CCU kernel was not registered in this context")
        words = self._bind(registered.program, (x, y), choice, tuple(task_args))
        self._inflight.append((registered, words, x, y))
        self._host.call("Launch", C.byref(self._r), registered.handle, words, len(words))
        self.launch_count += 1

    def synchronize(self):
        self._check()
        if self._r.stream:
            self._host.sync(self._r.stream, int(self._group.timeout * 1000))
        self._inflight.clear()

    def close(self):
        if self._closed:
            return
        self._check()
        try:
            self.synchronize()
        finally:
            # Keep launch arguments and tensors alive until the stream and domain
            # have both been destroyed, including the stream-timeout path.
            self._host.call("Close", C.byref(self._r))
            self._release_memory()

    def _release_memory(self):
        self._inflight.clear()
        self._cache.clear()
        failures = []
        while self._owned:
            tensor = self._owned.pop()
            try:
                self._host.free(tensor._ptr)
            except RuntimeError as error:
                failures.append(str(error))
        self._closed = True
        if failures:
            raise RuntimeError(f"CCU memory release errors {failures}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is not None:
            self._group._barrier.abort()
        self.close()
