"""Framework-owned MC2 host runtime: HCCL group, communication context, tiling and launch.

An MC2 kernel is exported as an ordinary AOT binary whose last argument is a GM
pointer to the Launch record of ``distributed_mc2.h`` ({context, init tiling,
gm[16]}). This module owns everything that record needs on the host: the HCCL
communicator, the AICPU/CCU communication context, the Mc2InitTiling and
Mc2CcTiling blocks, the device-side record, and the two streams that carry the
communication server and the kernel itself.
"""

from __future__ import annotations

import atexit
import ctypes as C
import os
import re
import struct
import time

from ._host_library import host_library_path

_P, _I, _U, _Q, _S = C.c_void_p, C.c_int32, C.c_uint32, C.c_uint64, C.c_size_t
_OUT = C.POINTER(_P)

ROOT_INFO_BYTES = 4108
INIT_TILING_BYTES = 64
CC_TILING_BYTES = 512
MAX_GM = 16
RECORD_WORDS = 2 + MAX_GM
MAX_WINDOWS = 16
# The device Launch mirrors {context, init_tiling, gm[16], mesh Launch}.
_RECORD = struct.Struct(f"<{RECORD_WORDS}Qii{MAX_WINDOWS * 'QQ16Q'}")
RECORD_BYTES = _RECORD.size
_ZEROS = (0,) * 15
# Mc2CcKernelLaunch reads one fixed-size communication context.
CONTEXT_BYTES = 408
# ccResCtx + 40 is algInfo[0].offset; every prepared task owns one 16-byte entry.
ALG_INFO_OFFSET = 40
DEV_TYPE_950 = 5
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2
DEVICE_TO_DEVICE = 3
WINDOW_ALIGN = 32
# CommEngine of hcomm_res_defs.h: the AICPU server the device template selects, and CCU.
ENGINES = {"aicpu_ts": 2, "ccu": 6}
# HcclCMDType, HcclReduceOp and HcclDataType of hccl_types.h.
# The device-side AlltoAllvWrite API uses HCCL_CMD_HALF_ALLTOALLV and HCCL_REDUCE_RESERVED.
COMMANDS = {
    "mc2_all_reduce": 2,
    "mc2_all_gather": 6,
    "mc2_reduce_scatter": 7,
    "mc2_all_to_all_varlen": 8,
    "mc2_all_to_all": 10,
    "mc2_all_to_all_v_write": 20,
}
REDUCE_OPS = {"SUM": 0, "PROD": 1, "MAX": 2, "MIN": 3}
DATA_TYPES = {
    "INT8": 0,
    "INT16": 1,
    "INT32": 2,
    "FP16": 3,
    "FP32": 4,
    "INT64": 5,
    "UINT64": 6,
    "UINT8": 7,
    "UINT16": 8,
    "UINT32": 9,
    "FP64": 10,
    "BFP16": 11,
}


class _CommConfigInfo(C.Structure):
    """The header HcclCommConfigInit writes into HcclCommConfig.reserved."""

    _fields_ = [("size", _S), ("magic", _U), ("version", _U), ("reserved", _Q)]


class _CommConfig(C.Structure):
    """HcclCommConfig of hccl_types.h, field for field."""

    _fields_ = [
        ("info", _CommConfigInfo),
        ("hcclBufferSize", _U),
        ("hcclDeterministic", _U),
        ("hcclCommName", C.c_char * 128),
        ("hcclUdi", C.c_char * 128),
        ("hcclOpExpansionMode", _U),
        ("hcclRdmaTrafficClass", _U),
        ("hcclRdmaServiceLevel", _U),
        ("hcclWorldRankID", _U),
        ("hcclJobID", _Q),
        ("aclGraphZeroCopyEnable", C.c_uint8),
        ("hcclExecTimeOut", _I),
        ("hcclAlgo", C.c_char * 1600),
        ("hcclRetryEnable", C.c_char * 50),
        ("hcclRetryParams", C.c_char * 128),
        ("hcclBufferName", C.c_char * 128),
        ("hcclQos", _U),
        ("hcclSymWinMaxMemSizePerRank", _Q),
        ("hcclChannelSqDepth", _U),
        ("hcclChannelScqDepth", _U),
    ]


def _comm_config(mode=None, exec_timeout=None, version=12):
    """Mirror HcclCommConfigInit, then override the fields the caller asks for."""
    not_set = 0xFFFFFFFF
    config = _CommConfig()
    config.info.size = C.sizeof(_CommConfig)
    config.info.magic = 0xF0F0F0F0
    config.info.version = version
    config.hcclBufferSize = not_set
    config.hcclDeterministic = not_set
    config.hcclRdmaTrafficClass = not_set
    config.hcclRdmaServiceLevel = not_set
    config.hcclExecTimeOut = -1
    config.hcclQos = not_set
    config.hcclSymWinMaxMemSizePerRank = 16
    config.hcclChannelSqDepth = not_set
    config.hcclChannelScqDepth = not_set
    if mode is not None:
        config.hcclOpExpansionMode = mode
    if exec_timeout is not None:
        config.hcclExecTimeOut = exec_timeout
    return config


def _bind(lib, name, *types, status=_I):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = status

    def call(*args):
        error = fn(*args)
        if error:
            raise RuntimeError(f"{name} failed (status {error})")

    return call


class _Runtime:
    """Checked bindings to the installed CANN host libraries."""

    def __init__(self):
        acl, hccl, mc2 = C.CDLL("libascendcl.so"), C.CDLL("libhccl.so"), C.CDLL("libmc2_client.so")
        self.init = _bind(acl, "aclInit", _P)
        self.device = _bind(acl, "aclrtSetDevice", _I)
        self.create_stream = _bind(acl, "aclrtCreateStream", _OUT)
        self.destroy_stream = _bind(acl, "aclrtDestroyStream", _P)
        self.sync = _bind(acl, "aclrtSynchronizeStream", _P)
        self.alloc = _bind(acl, "aclrtMalloc", _OUT, _S, _I)
        self.free = _bind(acl, "aclrtFree", _P)
        self.copy = _bind(acl, "aclrtMemcpy", _P, _S, _P, _S, _I)
        self.load = _bind(acl, "aclrtBinaryLoadFromData", _P, _S, _P, _OUT)
        self.function = _bind(acl, "aclrtBinaryGetFunction", _P, C.c_char_p, _OUT)
        self.submit = _bind(acl, "aclrtLaunchKernelWithHostArgs", _P, _U, _P, _P, _P, _S, _P, _S)
        self.root_info = _bind(hccl, "HcclGetRootInfo", _P)
        self.comm_init = _bind(hccl, "HcclCommInitRootInfo", _U, _P, _U, _OUT)
        try:
            self.comm_init_config = _bind(hccl, "HcclCommInitRootInfoConfig", _U, _P, _U, _P, _OUT)
        except AttributeError:  # the config entry point lives in libhcomm on some installs
            self.comm_init_config = _bind(C.CDLL("libhcomm.so"), "HcclCommInitRootInfoConfig", _U, _P, _U, _P, _OUT)
        self.comm_destroy = _bind(hccl, "HcclCommDestroy", _P)
        # Mc2Result is unsigned; the setters report their own status as well.
        self.cc_args = _bind(mc2, "Mc2GetCcArgs", _OUT, status=_U)
        self.free_cc_args = _bind(mc2, "Mc2FreeCcArgs", _P, status=_U)
        self.set_engine = _bind(mc2, "Mc2SetCcCommEngine", _P, C.c_uint8, status=_U)
        self.set_alg_config = _bind(mc2, "Mc2SetCcAlgConfig", _P, C.c_char_p, status=_U)
        self.set_reduce = _bind(mc2, "Mc2SetCcReduceType", _P, C.c_uint8, status=_U)
        self.set_src_dtype = _bind(mc2, "Mc2SetCcSrcDataType", _P, C.c_uint8, status=_U)
        self.set_dst_dtype = _bind(mc2, "Mc2SetCcDstDataType", _P, C.c_uint8, status=_U)
        self.server_launch = _bind(mc2, "Mc2CcKernelLaunch", _P, _P, _U, status=_U)
        # HALF_ALLTOALLV (AlltoAllvWrite) is not in the builtin ccArgs selector; allocate
        # its CCU context from the MC2 tiling data, as the compilation scenario does.
        self.alloc_resource = _bind(mc2, "HcclAllocComResourceByTiling", _P, _P, _P, _OUT, status=_I)
        self.ccu_launch = _bind(mc2, "CcuKernelLaunch", _P, _P, status=_I)
        # AICPU server thread/resources: the communication thread and its stream are acquired
        # once per communicator; the main thread is acquired on the compute stream before launch.
        comm_lib = C.CDLL("libhcomm.so")
        self.comm_name = _bind(comm_lib, "HcclGetCommName", _P, _P)
        self.thread_acquire_config = _bind(comm_lib, "HcclThreadAcquireWithConfig", _P, _U, _U, _U, _P, C.POINTER(_Q))
        self.thread_res_get_info = _bind(comm_lib, "HcclThreadResGetInfo", _P, _Q, _U, _S, _P)
        self.thread_acquire_stream = _bind(comm_lib, "HcclThreadAcquireWithStream", _P, _U, _P, _U, C.POINTER(_Q))
        self.thread_notify_wait = _bind(comm_lib, "HcommThreadNotifyWaitOnThread", _Q, _U, _U, status=_I)
        self.thread_notify_record = _bind(comm_lib, "HcommThreadNotifyRecordOnThread", _Q, _Q, _U, status=_I)
        # Acquire is collective and occasionally times out, so it is retried unchecked.
        acquire = mc2.Mc2AcquireCcResCtx
        acquire.argtypes = (_P, C.c_uint8, _P, _OUT, C.POINTER(_U))
        acquire.restype = _U
        self.acquire = acquire
        self._mesh_shim = None
        self._mesh_windows = None

    def windows(self, comm, rank, size):
        if self._mesh_windows is None:
            self._mesh_shim = C.CDLL(host_library_path())
            fn = self._mesh_shim.tl_mesh_windows
            fn.argtypes = (_P, _I, _I, C.POINTER(_Q), C.POINTER(_Q), C.POINTER(_Q), _P, _S)
            fn.restype = _I
            self._mesh_windows = fn
        local, capacity, peers = _Q(), _Q(), (_Q * size)()
        error = C.create_string_buffer(512)
        if self._mesh_windows(comm, rank, size, C.byref(local), C.byref(capacity), peers, error, len(error)):
            raise RuntimeError(f"rank {rank}: {error.value.decode(errors='replace')}")
        return local.value, capacity.value, tuple(peers)

    def new_stream(self):
        stream = _P()
        self.create_stream(C.byref(stream))
        return stream


_RUNTIME = None


def _runtime():
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = _Runtime()
        except (AttributeError, OSError) as exc:
            raise RuntimeError(f"the installed CANN does not expose the MC2 host ABI: {exc}") from exc
    return _RUNTIME


def _symbol(source, pattern, table, what, default=None):
    match = re.search(pattern, source)
    if match is None:
        if default is not None:
            return default
        raise ValueError(f"cannot read the {what} from the generated device source")
    if match.group(1) not in table:
        raise ValueError(f"cannot read the {what} from the generated device source")
    return table[match.group(1)]


# Mc2InitTilingInner version / devType of hccl_tiling_msg.h and hccl_inner_def.h.
INIT_TILING_VERSION = 100
INIT_TILING_CCU_NEW_VERSION = 101
DEV_TYPE_950 = 6
HCCL_CCU_DEV_TYPE_A5 = 6
# The algorithm names Mc2CcTilingConfig writes into Mc2CcTilingInner.algConfig.
COMMAND_ALGOS = {
    COMMANDS["mc2_all_reduce"]: "AllReduce",
    COMMANDS["mc2_all_gather"]: "AllGather",
    COMMANDS["mc2_reduce_scatter"]: "ReduceScatter",
    COMMANDS["mc2_all_to_all_varlen"]: "AlltoAllV",
    COMMANDS["mc2_all_to_all"]: "AlltoAll",
    COMMANDS["mc2_all_to_all_v_write"]: "HalfAlltoAllV",
}


def _tiling(engine, dtype, reduce_op, command, group_name=""):
    """One Mc2InitTiling followed by the Mc2CcTiling the kernel selects."""
    init = bytearray(INIT_TILING_BYTES)
    ccu = engine == ENGINES["ccu"]
    # CCU requires the decoupled OpResCtx layout selected by tiling version 101.
    struct.pack_into("<II", init, 0, INIT_TILING_CCU_NEW_VERSION if ccu else INIT_TILING_VERSION, 1)
    struct.pack_into("<I", init, 8, INIT_TILING_BYTES)  # offset of the first CcTiling
    init[41] = 1 if ccu else 0  # preparePosition: host prepares all tasks for AICPU
    init[46] = HCCL_CCU_DEV_TYPE_A5 if ccu else DEV_TYPE_950
    cc = bytearray(CC_TILING_BYTES)
    if not ccu:
        cc[3] = 1  # Mc2CcTilingInner.version
        group = group_name.encode()
        cc[16 : 16 + min(len(group), 127)] = group[:127]
        alg = f"{COMMAND_ALGOS[command]}=level0:fullmesh".encode()
        cc[144 : 144 + len(alg)] = alg
    cc[13] = engine
    cc[14] = cc[15] = dtype
    struct.pack_into("<II", cc, 272, command, 0 if reduce_op == 255 else reduce_op)
    if ccu and command == COMMANDS["mc2_all_to_all_v_write"]:
        # The mc2 client validates the external algorithm grammar; "sole[mesh]" selects
        # the mesh CCU variant (CcuHalfAll2AllVMesh1D for HALF_ALLTOALLV).
        alg = b"sole[mesh]"
        cc[144 : 144 + len(alg)] = alg
    return bytes(init + cc)


class HcclGroup:
    """This process's HCCL group for MC2: one rank per process, root info over a directory."""

    def __init__(self, devices, rank, rendezvous):
        if not 0 <= rank < len(devices):
            raise ValueError("the rank must index one of the devices")
        self.devices, self.device, self._rank = tuple(devices), devices[rank], rank
        self.rendezvous = rendezvous
        os.makedirs(rendezvous, exist_ok=True)
        runtime = _runtime()
        runtime.init(None)
        runtime.device(self.device)
        import torch

        torch.npu.set_device(self.device)
        self.comm = None
        self.comm_name = ""
        # A driver keeps its group for the whole process; release the communicator on exit.
        atexit.register(self.close)

    def size(self):
        return len(self.devices)

    def rank(self):
        return self._rank

    def read_window(self, size, offset=0):
        """Copy bytes from this rank's local HCCL receive window into host memory."""
        local, capacity, _ = _runtime().windows(self._ensure_comm(), self._rank, self.size())
        if offset < 0 or size < 0 or offset + size > capacity:
            raise ValueError(f"window range [{offset}, {offset + size}) exceeds capacity {capacity}")
        host = C.create_string_buffer(size)
        if size:
            _runtime().copy(host, size, local + offset, size, DEVICE_TO_HOST)
        return host.raw

    def bind_tilelang_mc2(self, engine):
        """Bind this group's communication context, tiling and launch streams to one engine."""
        self._ensure_comm(engine)
        return Mc2Session(self, engine)

    def barrier(self, name, timeout=600.0):
        """Line the ranks up on a file so a collective call meets its peers."""
        self._publish(f"{name}.{self._rank}")
        deadline = time.monotonic() + timeout
        spin_until = min(deadline, time.monotonic() + 0.005)
        while not all(os.path.exists(self._path(f"{name}.{peer}")) for peer in range(self.size())):
            now = time.monotonic()
            if now > deadline:
                raise TimeoutError(f"rank {self._rank} timed out at barrier {name}")
            if now > spin_until:
                time.sleep(min(0.0001, max(0.0, deadline - now)))

    def close(self):
        if self.comm is not None:
            _runtime().comm_destroy(self.comm)
            self.comm = None

    def _path(self, name):
        return os.path.join(self.rendezvous, name)

    def _publish(self, name):
        with open(self._path(name), "w"):
            pass

    def _ensure_comm(self, engine=None):
        if self.comm is None:
            self.comm = self._communicator(_runtime(), engine)
            name = C.create_string_buffer(128)
            _runtime().comm_name(self.comm, C.cast(name, _P))
            self.comm_name = name.value.decode()
        return self.comm

    def _communicator(self, runtime, engine=None):
        path = self._path("rootinfo.bin")
        if self._rank == 0:
            info = C.create_string_buffer(ROOT_INFO_BYTES)
            runtime.root_info(info)
            temporary = f"{path}.{os.getpid()}"
            with open(temporary, "wb") as handle:
                handle.write(info.raw)
            os.replace(temporary, path)
        else:
            deadline = time.monotonic() + 300.0
            while not os.path.exists(path):
                if time.monotonic() > deadline:
                    raise TimeoutError("rank 0 never published its root info")
                time.sleep(0.05)
        with open(path, "rb") as handle:
            info = C.create_string_buffer(handle.read(), ROOT_INFO_BYTES)
        comm = _P()
        mode, exec_timeout = os.environ.get("TL_MC2_OP_EXPANSION_MODE"), os.environ.get("TL_MC2_EXEC_TIMEOUT")
        if mode is None and engine == "ccu":
            # CCU requires the CCU_SCHED expansion mode (6) in the communicator config.
            mode = "6"
        if mode or exec_timeout:
            # The default AICPU expansion mode initializes AICPU threads inside the communicator,
            # which is where this group used to hang; the mode and the timeout stay configurable.
            config = _comm_config(int(mode) if mode else None, int(exec_timeout) if exec_timeout else None)
            runtime.comm_init_config(self.size(), info, self._rank, C.byref(config), C.byref(comm))
        else:
            runtime.comm_init(self.size(), info, self._rank, C.byref(comm))
        return comm


class Mc2Launch:
    def __init__(self, session, record, flag=None, copies=()):
        self.session, self.record, self.flag = session, record, flag
        self._copies = tuple(copies)

    def wait(self):
        if self.session is None:
            return
        runtime = _runtime()
        runtime.sync(self.session.compute)
        if self.session.engine == ENGINES["aicpu_ts"] and self.session.server is not None:
            runtime.sync(self.session.server)
        for dst, nbytes, src in self._copies:
            if nbytes:
                runtime.copy(dst, nbytes, src, nbytes, DEVICE_TO_DEVICE)
        self.session._release(self.record, self.flag)
        self.session = self.record = self.flag = self._copies = None


def _log(message):
    if os.environ.get("TL_MC2_DEBUG"):
        import sys

        print(f"[mc2 rank={os.environ.get('TL_MC2_RANK', '?')} {time.monotonic():.3f}] {message}", file=sys.stderr, flush=True)


class Mc2Session:
    """Per-context host state: the communication server, the kernel stream and the record."""

    def __init__(self, group, engine):
        if engine not in ENGINES:
            raise ValueError(f"unknown MC2 engine: {engine}")
        self.group, self.device, self.engine = group, group.device, ENGINES[engine]
        runtime = _runtime()
        self._functions = {}
        self._prepared = {}
        self._tilings = {}
        self._tiling_hosts = {}
        self._contexts = {}
        self._records = []
        self._flags = []
        self._args = {}
        self.unfold = None
        self.server = None
        self.compute = runtime.new_stream()
        if self.engine == ENGINES["aicpu_ts"]:
            self._setup_aicpu_thread(runtime)
        # The kernel selects its own CcTiling, so algInfo[0] must point at the first one.
        self._offset = C.create_string_buffer(struct.pack("<Q", INIT_TILING_BYTES), 8)
        self._record_host = C.create_string_buffer(RECORD_BYTES)
        self._flag_host = C.create_string_buffer(bytes(8), 8)
        self._last_record = None
        self._geometry = None
        self._launch_count = 0

    def validate(self, artifact):
        if len(artifact.plan) != 1 or artifact.plan[0] not in COMMANDS:
            raise NotImplementedError(f"this host runtime drives one collective per kernel, got {artifact.plan}")
        if len(artifact.device_params) > MAX_GM:
            raise ValueError(f"the launch record holds {MAX_GM} GM addresses")
        if artifact.blocks > 1 and len(artifact.device_params) > MAX_GM - 1:
            raise ValueError("a multi-block launch reserves gm[15] for the block release flag")

    def launch(self, artifact, binary, tensors, sequence=0):
        runtime = _runtime()
        prepared = self._prepared.get(id(artifact))
        if prepared is None or prepared[0] is not artifact:
            # Only ops with a reduction emit HCCL_REDUCE_*; the rest use HcclReduceOp's reserved value.
            # AlltoAllvWrite emits no data type symbol and its device API transmits bytes.
            dtype = _symbol(artifact.source, r"HCCL_DATA_TYPE_(\w+)", DATA_TYPES, "data type", DATA_TYPES["INT8"])
            if COMMANDS[artifact.plan[0]] == COMMANDS["mc2_all_to_all_v_write"]:
                dtype = DATA_TYPES["FP32"]
            reduce_op = _symbol(artifact.source, r"HCCL_REDUCE_(\w+)", REDUCE_OPS, "reduce op", 255)
            prepared = (artifact, dtype, reduce_op, COMMANDS[artifact.plan[0]])
            self._prepared[id(artifact)] = prepared
        _, dtype, reduce_op, command = prepared
        key = (self.engine, dtype, reduce_op, command)
        tiling_bytes = _tiling(*key, self.group.comm_name)
        launched_server = False
        if command == COMMANDS["mc2_all_to_all_v_write"]:
            # BuildMc2CcTiling rejects ccType 20, so use the MC2 tiling compilation path.
            host_tiling = self._tiling_hosts.get(key)
            if host_tiling is None:
                host_tiling = self._tiling_hosts[key] = C.create_string_buffer(tiling_bytes, len(tiling_bytes))
            ctx = _P()
            runtime.alloc_resource(self.group.comm, self.compute, host_tiling, C.byref(ctx))
            runtime.ccu_launch(self.group.comm, ctx)
            _log(f"tiling acquire done ctx={ctx.value if ctx else None}")
            launched_server = True
        else:
            ctx = self._contexts.get(key)
            if ctx is None:
                host_tiling = self._tiling_hosts.get(key)
                if host_tiling is None:
                    host_tiling = self._tiling_hosts[key] = C.create_string_buffer(tiling_bytes, len(tiling_bytes))
                # Allocation is collective; the compute stream becomes the context's main stream.
                self.group.barrier(f"mc2-alloc-{sequence}")
                ctx = _P()
                runtime.alloc_resource(self.group.comm, self.compute, host_tiling, C.byref(ctx))
                _log(f"alloc_resource done ctx={ctx.value if ctx else None}")
                if not ctx.value:
                    raise RuntimeError("HcclAllocComResourceByTiling returned a null communication context")
                self._contexts[key] = ctx
            runtime.copy(_P(ctx.value + ALG_INFO_OFFSET), 8, self._offset, 8, HOST_TO_DEVICE)
            _log("alg info copied")

        tiling_device = self._tilings.get(key)
        if tiling_device is None:
            tiling_device = self._upload(runtime, tiling_bytes)
            self._tilings[key] = tiling_device

        self._launch_count += 1
        mesh_windows, copies = self._stage_windows(runtime, artifact, tensors)
        if artifact.window_params:
            # Every rank must publish its input windows before any peer reads them.
            self.group.barrier(f"mc2-window-{self._launch_count}")
        gm = [tensor.data_ptr() for tensor in tensors]
        # Blocks other than 0 spin on this flag until the initiating block finished its wait.
        flag_device = None
        if artifact.blocks > 1:
            flag_device = self._flags.pop() if self._flags else self._upload(runtime, bytes(8))
            runtime.copy(flag_device, 8, self._flag_host, 8, HOST_TO_DEVICE)
        record_device = self._records.pop() if self._records else self._upload(runtime, bytes(RECORD_BYTES))
        slots = gm + [0] * (MAX_GM - len(gm))
        if flag_device is not None:
            slots[MAX_GM - 1] = flag_device.value
        payload = _RECORD.pack(
            ctx.value,
            tiling_device.value,
            *slots,
            self.group.rank(),
            self.group.size(),
            *mesh_windows,
        )
        # A pooled record that already holds these exact words needs no copy.
        record_key = (record_device.value, payload)
        if record_key != self._last_record:
            self._record_host[:] = payload
            runtime.copy(record_device, RECORD_BYTES, self._record_host, RECORD_BYTES, HOST_TO_DEVICE)
            self._last_record = record_key

        _log(f"record ready {record_device.value:#x}, server_launch enter")
        if not launched_server:
            # Order the AICPU server after the compute stream: hand the compute stream to the
            # main thread and let the unfold thread wait for it before the server starts.
            self.group.barrier(f"mc2-order-{self._launch_count}")
            main = _Q()
            runtime.thread_acquire_stream(self.group.comm, 1, self.compute, 61, C.byref(main))
            runtime.thread_notify_wait(self.unfold, 0, 0xFFFFFFFF)
            runtime.thread_notify_record(main.value, self.unfold, 0)
            runtime.server_launch(self.server, ctx, CONTEXT_BYTES)
        _log("server_launch done")
        kernel_args = self._args.get(len(gm))
        if kernel_args is None:
            kernel_args = self._args[len(gm)] = (_Q * (len(gm) + 1))()
        for index, pointer in enumerate(gm):
            kernel_args[index] = pointer
        kernel_args[len(gm)] = record_device.value
        runtime.submit(
            self._function(runtime, artifact.symbol, binary),
            max(1, artifact.blocks),
            self.compute,
            None,
            kernel_args,
            C.sizeof(kernel_args),
            None,
            0,
        )
        _log("submit done")
        return Mc2Launch(self, record_device, flag_device, copies)

    def _stage_windows(self, runtime, artifact, tensors):
        windows = [0] * (MAX_WINDOWS * 18)
        params = artifact.window_params
        # MC2 kernels address tensors through launch->gm; the mesh window table is unused.
        if not params or all(name.startswith("mc2_") for name in artifact.plan):
            return windows, ()
        rank, world = self.group.rank(), self.group.size()
        if world > MAX_WINDOWS:
            raise ValueError("MC2 mesh windows support at most 16 ranks")
        if self._geometry is None:
            self._geometry = runtime.windows(self.group.comm, rank, world)
        base, capacity, peers = self._geometry
        signals = set(artifact.signal_params)
        remote = set(artifact.remote_params)
        cursor = 0
        placed = []
        for index in sorted(params):
            if index >= MAX_WINDOWS or index >= len(tensors):
                raise ValueError("MC2 mesh window parameter out of range")
            tensor = tensors[index]
            nbytes = tensor.numel() * tensor.element_size()
            offset = (cursor + WINDOW_ALIGN - 1) // WINDOW_ALIGN * WINDOW_ALIGN
            if offset + nbytes > capacity:
                raise ValueError("MC2 mesh window capacity exceeded")
            cursor = offset + nbytes
            row = [base + offset, nbytes]
            for peer in range(MAX_WINDOWS):
                if peer >= world:
                    row.append(0)
                elif peer == rank:
                    row.append(1 if index in signals else 0)
                else:
                    row.append(peers[peer] + offset)
            windows[index * 18 : (index + 1) * 18] = row
            placed.append((index, offset, nbytes, tensor))
        copies = []
        for index, offset, nbytes, tensor in placed:
            if nbytes:
                runtime.copy(base + offset, nbytes, tensor.data_ptr(), nbytes, DEVICE_TO_DEVICE)
            if index in remote:
                copies.append((tensor.data_ptr(), nbytes, base + offset))
        return windows, tuple(copies)

    def close(self):
        runtime = _runtime()
        runtime.destroy_stream(self.compute)
        if self.engine != ENGINES["aicpu_ts"] and self.server is not None:
            # AICPU's server stream belongs to the HCCL thread resource; the communicator releases it.
            runtime.destroy_stream(self.server)
        for pointer in (*self._tilings.values(), *self._records, *self._flags):
            runtime.free(pointer)
        self._tilings.clear()
        self._records.clear()
        self._flags.clear()
        self._args.clear()

    def _setup_aicpu_thread(self, runtime):
        # CommEngine.COMM_ENGINE_CPU=0, ThreadType.THREAD_TYPE_TS=0, ThreadResType.THREAD_RES_TYPE_STREAM=0.
        config = C.create_string_buffer(struct.pack("<IIIIH14x", 1, 0x0F0F0F2F, 32, 0, 2), 32)
        unfold = _Q()
        runtime.thread_acquire_config(self.group.comm, 0, 1, 0, config, C.byref(unfold))
        self.unfold = unfold.value
        server = _P()
        runtime.thread_res_get_info(self.group.comm, self.unfold, 0, C.sizeof(server), C.byref(server))
        self.server = server
        _log(f"aicpu unfold={self.unfold:#x} server={server.value:#x}")

    def _release(self, record, flag=None):
        if record is not None:
            self._records.append(record)
        if flag is not None:
            self._flags.append(flag)

    def _upload(self, runtime, payload):
        pointer = _P()
        runtime.alloc(C.byref(pointer), len(payload), 0)
        source = C.create_string_buffer(payload, len(payload))
        runtime.copy(pointer, len(payload), source, len(payload), HOST_TO_DEVICE)
        return pointer

    def _function(self, runtime, symbol, binary):
        key = (symbol, len(binary))
        if key not in self._functions:
            blob = C.create_string_buffer(bytes(binary), len(binary))
            handle = _P()
            runtime.load(blob, len(binary), None, C.byref(handle))
            function = _P()
            runtime.function(handle, symbol.encode(), C.byref(function))
            self._functions[key] = (blob, handle, function)
        return self._functions[key][2]
