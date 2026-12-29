"""Lazy native bridge for a CANN 9.2 host. No runtime probing during import."""

import ctypes as C
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .._runtime import _bind

_U32, _U64, _Ptr = C.c_uint32, C.c_uint64, C.c_void_p
_HERE = Path(__file__).resolve().parent
_BUILD = Lock()


class Resources(C.Structure):
    _fields_ = [
        ("comm", _Ptr),
        ("stream", _Ptr),
        ("instance", _U64),
        ("thread", _U64),
        ("rank", _U32),
        ("world", _U32),
        ("die", _U32),
        ("channels", _U64 * 256),
    ]


class Arguments(C.Structure):
    _fields_ = [("rank", _U32), ("world", _U32), ("channels", C.POINTER(_U64)), ("error", C.c_char * 256)]


@lru_cache(maxsize=32)
def _build(home, source):
    sdk = Path(home)
    includes = ["include", "include/hccl", "include/hcomm", "include/hcomm/ccu", "pkg_inc", "pkg_inc/hcomm", "pkg_inc/hcomm/ccu"]
    with TemporaryDirectory(prefix="tilelang-ccu-") as folder:
        cpp, lib = Path(folder) / "program.cpp", Path(folder) / "program.so"
        cpp.write_text(source)
        cmd = [
            "g++",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-O2",
            "-fno-gnu-unique",
            "-D_GLIBCXX_USE_CXX11_ABI=0",
            f"-I{_HERE}",
            *[f"-I{sdk / i}" for i in includes],
            str(cpp),
            f"-L{sdk / 'lib64'}",
            "-lhcomm",
            "-lascendcl",
            "-lacl_rt",
            "-lc_sec",
            "-o",
            str(lib),
        ]
        subprocess.run(cmd, check=True, timeout=90)
        return lib.read_bytes()


def load(source):
    home = os.getenv("ASCEND_HOME_PATH")
    if not home:
        raise RuntimeError("source the CANN 9.2 host environment before registering a CCU program")
    with _BUILD:
        image = _build(home, source)
    # A function-local static ccu::Func may capture recording-time resources.
    # Each registration gets a private ELF image. Only unbound object code is cached.
    with TemporaryDirectory(prefix="tilelang-ccu-") as folder:
        lib = Path(folder) / "program.so"
        lib.write_bytes(image)
        return C.CDLL(str(lib))


def register(program, resources):
    library = load(program.source)
    args = Arguments(resources.rank, resources.world, resources.channels)
    handle = _U64()
    slots = sum(2 if isinstance(item, tuple) else 1 for item in program.layout[resources.rank])
    fn = library.Register
    fn.argtypes = [C.POINTER(Arguments), _U64, _U32, C.c_char_p, _U32, C.POINTER(_U64)]
    name = ("tl_ccu_" + program.key[:24]).encode()
    rc = fn(C.byref(args), resources.instance, resources.die, name, slots, C.byref(handle))
    if rc or not handle.value:
        raise RuntimeError(f"CCU registration on rank {resources.rank} failed: {args.error.decode(errors='replace')}")
    return handle.value, library, args


class Host:
    def __init__(self):
        self.lib = load((_HERE / "host.cpp").read_text())
        self.lib.LastError.restype = C.c_char_p
        resource = C.POINTER(Resources)
        self.lib.Open.argtypes = [resource, C.c_char_p, _U32, _U32]
        self.lib.Close.argtypes = [resource]
        self.lib.Launch.argtypes = [resource, _U64, C.POINTER(_U64), _U32]
        self.lib.Allocate.argtypes = [C.POINTER(_Ptr), _Ptr, C.c_size_t]
        self.lib.Download.argtypes = [_Ptr, _Ptr, C.c_size_t]
        acl, hcomm = C.CDLL("libascendcl.so"), C.CDLL("libhcomm.so")
        self.set_device = _bind(acl, "aclrtSetDevice", C.c_int)
        self.get_device = _bind(acl, "aclrtGetDevice", C.POINTER(C.c_int))
        self.free = _bind(acl, "aclrtFree", _Ptr)
        self.sync = _bind(acl, "aclrtSynchronizeStreamWithTimeout", _Ptr, C.c_int)
        self.token = _bind(hcomm, "HcommCcuGetMemToken", _U64, _U64, C.POINTER(_U64))
        rc = acl.aclInit(None)
        if rc not in (0, 100002):  # ACL_ERROR_REPEAT_INITIALIZE: borrowed framework initialization.
            raise RuntimeError(f"aclInit failed ({rc})")
        self.owns_acl = rc == 0
        self.finalize = _bind(acl, "aclFinalize")

    def call(self, name, *args):
        if getattr(self.lib, name)(*args):
            raise RuntimeError(self.lib.LastError().decode(errors="replace"))

    def current(self):
        device = C.c_int()
        self.get_device(C.byref(device))
        return device.value
