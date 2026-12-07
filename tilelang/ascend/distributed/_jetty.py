"""Opt-in pure CTP Host spike; the device launch record is private ABI v1."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from math import prod
from pathlib import Path

from ._hccl import ROOT_INFO_BYTES
from ._host_library import host_library_path

_P, _U, _I, _S = C.c_void_p, C.c_uint64, C.c_int, C.c_size_t
_ALIGNMENT = 64
_MAX_PARAMS = 16


@dataclass(frozen=True)
class InitConfig:
    transport: str
    channel_init: str
    queue_policy: str
    library: str | Path | None = None
    rendezvous: Callable | None = field(default=None, repr=False)
    workspace_bytes: int = 65536
    timeout_ms: int = 15000

    def validate(self):
        key = (self.transport, self.channel_init, self.queue_policy)
        if key not in {("ubc_ctp", "hccl_comm", "per_peer"), ("ubc_ctp", "hccl_comm", "ring_next")}:
            raise NotImplementedError(f"Unsupported explicit Host configuration: {key!r}")
        if not callable(self.rendezvous):
            raise ValueError("The CTP spike requires a rank-ordered allgather callback")
        if type(self.workspace_bytes) is not int or not 0 < self.workspace_bytes < 2**63 or self.workspace_bytes % _ALIGNMENT:
            raise ValueError("workspace_bytes must be a positive multiple of 64")
        if type(self.timeout_ms) is not int or not 0 < self.timeout_ms <= 2**31 - 1:
            raise ValueError("Invalid stream timeout")


@dataclass(frozen=True)
class JettyKernel:
    """Trusted one-AIV device image or path, and ordered window specifications."""

    path: str | Path | bytes
    windows: tuple
    symbol: str = "jetty_protocol_kernel"
    # Only context-specialized images bake in the rank count.
    world_size: int | None = None


@dataclass(eq=False, frozen=True)
class JettyWindow:
    _world: _JettyWorld = field(repr=False)
    offset: int
    nbytes: int
    shape: tuple
    dtype: str

    def copy_from(self, src):
        """Copy exact raw bytes from a contiguous buffer into this window."""
        self._world.copy(self, src)

    def to_bytes(self):
        """Copy the entire local view back to Host."""
        return self._world.copy(self)


@dataclass(eq=False)
class JettyWork:
    _world: _JettyWorld = field(repr=False)
    done: bool = False


class _Native:
    def __init__(self, path):
        self.lib = C.CDLL(host_library_path(path, jetty=True))
        for name, types in {
            "open": (_I, _P, _S, _S, C.POINTER(_P)),
            "sync": (_P, _I),
            "close": (_P,),
            "copy": (_P, _U, _P, _S, _I),
            "load": (_P, _P, _S, C.c_char_p),
            "launch": (_P, C.POINTER(_U), C.POINTER(_U), _S),
        }.items():
            function = getattr(self.lib, "tl_jetty_" + name)
            function.argtypes = types
            function.restype = _I
            setattr(self, name, function)

    @staticmethod
    def check(status, phase):
        if status:
            raise RuntimeError(f"Jetty Host {phase} failed (native status {status})")


def jetty_root_info(*, library=None):
    """Create root info after the caller has selected and initialized a device."""
    lib = C.CDLL(host_library_path(library, jetty=True))
    fn = lib.tl_jetty_root
    fn.argtypes = (_P, _S)
    fn.restype = _I
    root = C.create_string_buffer(ROOT_INFO_BYTES)
    _Native.check(fn(root, len(root)), "root info")
    return root.raw


def compile_jetty(func, *, experimental=False):
    """Compile a static one-SQ Jetty kernel and derive its device window ABI."""
    return _compile_jetty(func, experimental=experimental)


def _compile_jetty(func, *, experimental=False, world_size=None):
    from .codegen import compile_device, export_source

    if world_size is not None:
        from ..transform.distributed_jetty import verify_jetty_peers
        from ..transform.distributed_p0 import specialize_world_size

        func = specialize_world_size(func, world_size)
        verify_jetty_peers(func, world_size)
    artifact = export_source(func, backend="jetty")
    specs = {}
    for param in func.params:
        buf = func.buffer_map.get(param)
        if buf is None:
            raise ValueError("Jetty examples require static buffer parameters")
        try:
            shape = tuple(int(d) for d in buf.shape)
            strides = tuple(int(d) for d in buf.strides)
            offset = int(buf.elem_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("Jetty requires static shapes and strides") from exc
        dtype = str(buf.dtype)
        if (
            not shape
            or min(shape) < 1
            or dtype not in {"int32", "float32", "uint64"}
            or offset
            or (strides and strides != tuple(prod(shape[i + 1 :]) for i in range(len(shape))))
        ):
            raise ValueError("Jetty requires compact, zero-offset int32/float32/uint64 buffers")
        specs[buf.name] = (shape, dtype)
    if len(specs) != len(func.params) or set(specs) != set(artifact.device_params):
        raise ValueError("Jetty cannot map the original buffers to the device ABI")
    image = bytes(compile_device(artifact, experimental_jetty=experimental))
    return JettyKernel(image, tuple(specs[k] for k in artifact.device_params), artifact.symbol, world_size)


class _JettyWorld:
    def __init__(self, launch, config, stream):
        config.validate()
        if stream is not None:
            raise ValueError("The CTP spike uses an owned ACL stream")
        sizes = (4, 8) if config.queue_policy == "ring_next" else (2,)
        if launch.size not in sizes or launch.root_info is None:
            allowed = " or ".join(map(str, sizes))
            raise ValueError(f"CTP {config.queue_policy} requires {allowed} ranks and an owned communicator")
        self.config = config
        self.rank = launch.rank
        self.size = launch.size
        self.cursor = 0
        self.windows = set()
        self.work = None
        self.kernel = None
        self.kernel_image = None
        self.failed = False
        self.closed = False
        self.native = None
        self.handle = _P()
        key = (config.transport, config.channel_init, config.queue_policy, config.workspace_bytes)
        self.agree("config", key)
        error = self.capture(self._load_native)
        self.agree("adapter", error)
        if error is not None:
            raise RuntimeError(error)
        root = C.create_string_buffer(launch.root_info, len(launch.root_info))
        def open_world():
            args = (root, len(root), config.workspace_bytes, C.byref(self.handle))
            if self.size == 2:
                return self.native.open(self.rank, *args)
            fn = self.native.lib.tl_jetty_open_world
            fn.argtypes, fn.restype = (_I, _I, _P, _S, _S, C.POINTER(_P)), _I
            return fn(self.rank, self.size, *args)

        error = self.capture(lambda: self.native.check(open_world(), "open"))
        try:
            self.agree("ready", error)
            if error is not None:
                raise RuntimeError(error)
        except Exception as exc:
            if self.handle:
                status = self.native.close(self.handle)
                if status:
                    raise RuntimeError(f"Jetty Host cleanup after failed init also failed ({status})") from exc
            raise

    def _load_native(self):
        self.native = _Native(self.config.library)

    @staticmethod
    def capture(operation):
        try:
            operation()
        except Exception as exc:
            return str(exc)
        return None

    def agree(self, tag, value):
        """rendezvous(tag,value) must return rank-ordered values on both ranks."""
        values = self.config.rendezvous(tag, value)
        if not isinstance(values, (tuple, list)) or len(values) != self.size or values[self.rank] != value:
            raise RuntimeError(f"Invalid rank-ordered rendezvous at {tag}")
        if any(x != value for x in values):
            raise RuntimeError(f"CTP ranks disagree at {tag}: {values!r}")

    def require(self, idle=False):
        if self.closed or self.failed:
            raise RuntimeError("Jetty context is closed or failed")
        if idle and self.work is not None:
            raise RuntimeError("Wait for the pending Jetty launch first")

    def allocate(self, shape, dtype):
        self.require(idle=True)
        shape = tuple(shape)
        dtype = str(dtype).removeprefix("torch.")
        widths = {"int32": 4, "float32": 4, "uint64": 8}
        if dtype not in widths or not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError("Expected a positive static int32, float32 or uint64 CTP window")
        size = prod(shape) * widths[dtype]
        offset = (self.cursor + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if offset + size > self.config.workspace_bytes:
            raise MemoryError("CTP workspace capacity exceeded")
        win = JettyWindow(self, offset, size, shape, dtype)
        self.windows.add(win)
        self.cursor = offset + size
        return win

    def owns(self, win):
        if not isinstance(win, JettyWindow) or win not in self.windows:
            raise ValueError("Expected a live window from this CTP context")

    def copy(self, win, src=None):
        # Share the facade lock with launch/close; do not race resource teardown.
        from . import _lock

        with _lock:
            self.require(idle=True)
            self.owns(win)
            if src is None:
                buffer = C.create_string_buffer(win.nbytes)
            else:
                view = memoryview(src)
                if not view.c_contiguous or view.nbytes != win.nbytes:
                    raise ValueError("Expected a contiguous buffer matching the exact window size")
                buffer = C.create_string_buffer(view.tobytes(), win.nbytes)
            self.native.check(self.native.copy(self.handle, win.offset, buffer, win.nbytes, src is not None), "copy")
            return buffer.raw if src is None else None

    def _validate_launch(self, kernel, args, launch_error=None):
        if launch_error is not None:
            raise ValueError(launch_error)
        self.require(idle=True)
        if not isinstance(kernel, JettyKernel) or not 0 < len(args) <= _MAX_PARAMS:
            raise ValueError("Expected a private CTP AIBIN and 1 to 16 windows")
        if kernel.world_size is not None and kernel.world_size != self.size:
            raise ValueError(f"Compiled world size {kernel.world_size} does not match context size {self.size}")
        for win in args:
            self.owns(win)
        actual = tuple((win.shape, win.dtype) for win in args)
        if actual != kernel.windows:
            raise ValueError("CTP window shapes, dtypes or order don't match the kernel ABI")
        if getattr(self, "bound_pair", False):
            raise ValueError("This context has a prepared kernel pair")
        if self.kernel is not None and self.kernel != kernel:
            raise ValueError("This CTP spike reuses only one loaded binary per context")
        return tuple((win.offset, win.shape, win.dtype) for win in args)

    def launch(self, kernel, args, *, launch_error=None):
        # All ranks participate even if one cannot resolve its local bindings.
        # Never raise locally while a healthy peer advances to load or launch.
        candidate = None
        elf = None

        def validate():
            nonlocal candidate, elf
            layout = self._validate_launch(kernel, args, launch_error)
            if self.kernel is None:
                elf = kernel.path if isinstance(kernel.path, bytes) else Path(kernel.path).read_bytes()
                image = sha256(elf).hexdigest()
            else:
                image = self.kernel_image
            candidate = (image, kernel.symbol, layout, self.kernel is None)

        failure = None
        try:
            validate()
        except Exception as exc:
            failure = exc
        self.agree("preflight", None if failure is None else str(failure))
        if failure is not None:
            raise failure
        self.agree("launch", candidate)
        if self.kernel is None:
            error = self.capture(
                lambda: self.native.check(self.native.load(self.handle, elf, len(elf), kernel.symbol.encode()), "load binary")
            )
            try:
                self.agree("loaded", error)
                if error is not None:
                    raise RuntimeError(error)
            except Exception:
                self.failed = True
                raise
            self.kernel = kernel
            self.kernel_image = candidate[0]
        offsets = (_U * len(args))(*(win.offset for win in args))
        sizes = (_U * len(args))(*(win.nbytes for win in args))
        self.native.check(self.native.launch(self.handle, offsets, sizes, len(args)), "launch")
        self.work = JettyWork(self)
        return self.work

    def prepare_pair(self, jetty, windows, epilogue, local, *, blocks):
        """Prebind a Jetty kernel and a trusted pointer-only local epilogue once."""
        error, signature, images = None, None, None
        try:
            windows, local = tuple(windows), tuple(local)
            shape = self._validate_launch(jetty, windows)
            if self.kernel is not None or type(blocks) is not int or not 1 <= blocks <= 64:
                raise ValueError("Pair preparation requires a fresh CTP context and 1 to 64 blocks")
            if not isinstance(epilogue, JettyKernel) or not 0 < len(local) <= _MAX_PARAMS:
                raise ValueError("Expected a local image and 1 to 16 bound windows")
            if epilogue.world_size is not None:
                raise ValueError("The local epilogue cannot use the Jetty launch-record ABI")
            for window in local:
                self.owns(window)
            if tuple((w.shape, w.dtype) for w in local) != epilogue.windows:
                raise ValueError("Local epilogue window ABI mismatch")
            images = tuple(k.path if isinstance(k.path, bytes) else Path(k.path).read_bytes() for k in (jetty, epilogue))
            signature = (tuple((sha256(i).hexdigest(), k.symbol) for i, k in zip(images, (jetty, epilogue))),
                         shape, tuple((w.offset, w.shape, w.dtype) for w in local), blocks)
            ptr = C.POINTER(_U)
            bind = self.native.lib.tl_jetty_bind_pair
            bind.argtypes = (_P, ptr, ptr, _S, _P, _S, C.c_char_p, C.c_uint32, ptr, ptr, _S)
            bind.restype = _I
            fire = self.native.lib.tl_jetty_launch_pair
            fire.argtypes, fire.restype = (_P,), _I
        except Exception as exc:
            error = str(exc)
        self.agree("pair-preflight", error)
        if error is not None:
            raise ValueError(error)
        self.agree("pair-layout", signature)

        def vectors(ws):
            return (_U * len(ws))(*(w.offset for w in ws)), (_U * len(ws))(*(w.nbytes for w in ws)), len(ws)

        def load():
            self.native.check(self.native.load(self.handle, images[0], len(images[0]), jetty.symbol.encode()), "load binary")
            self.native.check(bind(self.handle, *vectors(windows), images[1], len(images[1]),
                                   epilogue.symbol.encode(), blocks, *vectors(local)), "bind pair")

        try:
            error = self.capture(load)
            self.agree("pair-loaded", error)
            if error is not None:
                raise RuntimeError(error)
        except Exception:
            self.failed = True
            raise
        self.kernel = jetty
        self.kernel_image = signature[0][0][0]
        self.bound_pair = True

        def submit():
            from . import _lock

            with _lock:
                self.require(idle=True)
                for window in (*windows, *local):
                    self.owns(window)
                # Ready input data on both ranks before calling the prepared operation.
                # The first launch may succeed even if the second returns an error.
                self.work = JettyWork(self)
                try:
                    self.native.check(fire(self.handle), "launch pair")
                except Exception:
                    self.failed = True
                    raise
                return self.work

        return submit

    def wait(self, work):
        self.require()
        if work._world is not self or (not work.done and work is not self.work):
            raise ValueError("Jetty work belongs to another context or launch")
        if not work.done:
            self.native.check(self.native.sync(self.handle, self.config.timeout_ms), "wait")
            self.work = None
            work.done = True

    def close_window(self, win):
        self.require(idle=True)
        self.owns(win)
        # Keep the arena registration and offsets valid through finalization.
        self.windows.remove(win)

    def close(self):
        if self.closed:
            return
        if self.work is not None:
            # A partial submit poisons further operations, but its stream still
            # owns live binaries and windows until drained. If drain fails, do
            # not unload or release any resources here.
            self.native.check(self.native.sync(self.handle, self.config.timeout_ms), "drain before close")
            self.work.done = True
            self.work = None
        self.agree("close", None)
        self.native.check(self.native.close(self.handle), "close")
        self.handle = _P()
        self.windows.clear()
        self.closed = True
