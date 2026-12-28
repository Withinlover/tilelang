"""Automatic synchronization for Ascend distributed V3 kernels."""

import re

import pytest
import tilelang
from examples.ascend.distributed_v3 import (
    hybrid_gemm,
    hybrid_gemm_auto_sync,
    ub_ctp_reduce_scatter,
    ub_ctp_reduce_scatter_auto_sync,
    ub_mem_add,
    ub_mem_add_auto_sync,
)
from tilelang.ascend import language as T
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.distributed.codegen import export_source


def _has_event7(source: str) -> bool:
    return bool(re.search(r"asc_sync_(?:notify|wait)\([^)]*\b7\b", source))


def _kernel_body(source: str) -> str:
    idx = source.index("extern \"C\"") if "extern \"C\"" in source else source.index("__global__")
    return source[source.index("{", idx) :]


def test_ub_mem_add_auto_sync():
    a = export_source(ub_mem_add_auto_sync.pull_add_auto, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.blocks == ub_mem_add_auto_sync.ROWS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert "simd_inst::vadd" in a.source
    assert body.index(".Pull(") < body.index("PIPE_MTE2, PIPE_V") < body.index("_simd_vf_0(")
    assert body.index("_simd_vf_0(") < body.index("PIPE_V, PIPE_MTE3")


def test_ub_ctp_reduce_scatter_auto_sync():
    a = export_source(ub_ctp_reduce_scatter_auto_sync.reduce_scatter_auto, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.blocks == 1
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert "simd_inst::vadd" in a.source
    drain_pos = body.index(".Drain(")
    assert (
        drain_pos
        < body.index("PIPE_S, PIPE_MTE2", drain_pos)
        < body.index("Inbox", drain_pos)
        < body.index("PIPE_MTE2, PIPE_V", drain_pos)
        < body.index("_simd_vf_0(", drain_pos)
        < body.index("PIPE_V, PIPE_MTE3", drain_pos)
    )


def test_hybrid_gemm_auto_sync():
    a = export_source(hybrid_gemm_auto_sync.sharded_linear_auto, backend="aiv_comm")
    assert a.mixed and a.blocks == 1
    assert a.protocols == ("ub_mem", "ub_ctp")
    assert a.plan == ("pull", "write", "drain", "wait_until")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert a.source.count("GemmConservative<") == 2
    assert "PIPE_MTE2, PIPE_MTE3" in a.source
    assert "_arrive(" in a.source and "_wait(" in a.source
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index("tl_commrw::wait_flag(")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert {a.device_params[i] for i in a.window_params} == {"X", "Send", "Y", "Ready"}


@pytest.mark.parametrize(
    "func",
    [
        ub_mem_add.pull_add,
        ub_ctp_reduce_scatter.reduce_scatter,
        hybrid_gemm.sharded_linear,
    ],
)
def test_manual_examples_silently_fall_back(func):
    a = export_source(func, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source


def test_disable_auto_schedule_falls_back_to_manual():
    with tilelang.tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        a = export_source(ub_mem_add_auto_sync.pull_add_auto, backend="aiv_comm")
    assert "#define TL_V3_SYNC_MANAGED 1" not in a.source
    assert "PIPE_MTE2, PIPE_V" not in a.source


def test_default_acquire_orders_subsequent_gm_read():
    WIDTH = 64

    @T.prim_func
    def default_acquire(
        Act: T.Tensor((WIDTH,), "float32"),
        Ready: T.Tensor((1,), "uint64"),
        Y: T.Tensor((WIDTH,), "float32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            act_ub = T.alloc_shared((WIDTH,), "float32")
            T.wait_until(Ready[0], 1, cond="eq", scope="window")
            T.copy(Act, act_ub)
            T.copy(act_ub, Y)

    a = export_source(default_acquire, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert (
        body.index("tl_commrw::wait_flag(")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("PIPE_S, PIPE_MTE2")
        < body.index("Act")
    )
    assert body.count("asc_sync_notify(PIPE_S, PIPE_MTE2") == 1
    assert body.count("asc_sync_wait(PIPE_S, PIPE_MTE2") == 1


def test_release_atomic_store_auto_inserts_mte3_s():
    WIDTH = 64

    @T.prim_func
    def publish_payload(
        X: T.Tensor((WIDTH,), "float32"),
        Payload: T.Tensor((WIDTH,), "float32"),
        Flag: T.Tensor((1,), "uint64"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(T.remote(X[:], peer=1 - rank), ub)
            T.copy(ub, Payload)
            T.atomic_store(Flag[0], 1, memory_order="release")

    a = export_source(publish_payload, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)
    assert (
        body.index("Payload")
        < body.index("PIPE_MTE3, PIPE_S")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("asc_atomic_exch(")
    )


def test_auto_schedule_preserve_order_freezes_stages():
    WIDTH = 64

    @T.prim_func
    def local_copy(X: T.Tensor((WIDTH,), "float32"), Y: T.Tensor((WIDTH,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(X, ub)
            T.copy(ub, Y)

    mod = tilelang.tvm.IRModule({"main": local_copy})
    mod = tilelang.tvm.tirx.transform.BindTarget(tilelang.tvm.target.Target("ascend"))(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True,
        lower_thread_binding=False,
        default_threads=None,
        unsupported_annotations=["cluster_dims"],
        launch_dim_tags=["cthread"],
    )(mod)
    mod = ascend_transform.NormalizeControlFlowForSchedule()(mod)
    mod = ascend_transform.MaterializeScheduleUnits()(mod)
    mod = ascend_transform.AssignCore()(mod)
    # preserve_order=True bypasses Z3 scheduling and EstimateLatency, freezing
    # every unscheduled unit to stage 0 so InsertSync can run directly.
    mod = ascend_transform.AutoSchedule(preserve_order=True)(mod)

    stages = []

    def visit(node):
        if isinstance(node, tilelang.tvm.tirx.AttrStmt) and node.attr_key == "tl.schedule_unit":
            stages.append(int(node.node["stage"]))

    tilelang.tvm.tirx.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert stages and all(stage == 0 for stage in stages)


def test_mixed_local_and_distributed_module_unified_pipeline():
    from tilelang.backend.module import create_backend_context
    from tilelang.engine.lower import lower_to_host_device_ir

    WIDTH = 64

    @T.prim_func
    def local_add(X: T.Tensor((WIDTH,), "float32"), Y: T.Tensor((WIDTH,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((WIDTH,), "float32")
            T.copy(X, ub)
            T.copy(ub, Y)

    mod = tilelang.tvm.IRModule(
        {
            "local_add": local_add,
            "pull_add_auto": ub_mem_add_auto_sync.pull_add_auto,
        }
    )
    context = create_backend_context("ascend", None, "auto")
    _, device, _, _, _ = lower_to_host_device_ir(mod, context)
    assert "local_add_kernel" in device
    assert "pull_add_auto_kernel" in device
    assert not bool(device["local_add_kernel"].attrs.get("tl.distributed.auto_sync", False))
    assert bool(device["pull_add_auto_kernel"].attrs.get("tl.distributed.auto_sync", False))


def test_staged_writes_sync_at_commit_not_between_writes():
    @T.prim_func
    def two_writes(
        X: T.Tensor((16,), "int32"),
        Y: T.Tensor((16,), "int32"),
        Z: T.Tensor((32,), "int32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            tile = T.alloc_shared((16,), "int32")
            peer = 1 - rank
            ch = T.channel(peer, protocol="ub_ctp")

            T.copy(X[:], tile)
            T.copy(tile, Y[:])

            T.write(ch, X[:], T.remote(Z[:16], peer=peer), commit=False)
            T.write(ch, Y[:], T.remote(Z[16:32], peer=peer), commit=False)

            T.commit(ch)
            T.drain(ch)

    a = export_source(two_writes, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("write", "write", "commit", "drain")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    assert not _has_event7(a.source)

    first_write = body.index(".Write(")
    second_write = body.index(".Write(", first_write + 1)
    commit_pos = body.index(".Commit(")
    drain_pos = body.index(".Drain(")
    # No synchronization inserted between the two staged writes.
    between_writes = body[first_write:second_write]
    assert "asc_sync_notify(" not in between_writes
    assert "asc_sync_wait(" not in between_writes
    # Wait for MTE3->S happens right before Commit (doorbell), overlapping WQE staging.
    notify_mte3_s = body.index("asc_sync_notify(PIPE_MTE3, PIPE_S")
    wait_mte3_s = body.index("asc_sync_wait(PIPE_MTE3, PIPE_S")
    assert notify_mte3_s < first_write < second_write < wait_mte3_s < commit_pos < drain_pos


def test_staged_reads_war_sync_at_commit_not_between_reads():
    WIDTH = 64

    @T.prim_func
    def two_reads_war(
        X: T.Tensor((2, WIDTH), "float32"),
        Inbox: T.Tensor((2, WIDTH), "float32"),
        Old: T.Tensor((WIDTH,), "float32"),
        New: T.Tensor((2, WIDTH), "float32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            old_ub = T.alloc_shared((WIDTH,), "float32")
            new_ub = T.alloc_shared((2, WIDTH), "float32")
            peer = 1 - rank
            ch = T.channel(peer, protocol="ub_ctp")

            # Read Inbox[1, :] locally before staged CommRW reads overwrite Inbox.
            T.copy(Inbox[1, :], old_ub)
            T.read(ch, T.remote(X[0, :], peer=peer), Inbox[0, :], commit=False)
            T.read(ch, T.remote(X[1, :], peer=peer), Inbox[1, :], commit=False)
            T.commit(ch)
            T.drain(ch)
            T.copy(old_ub, Old)
            T.copy(Inbox, new_ub)
            T.copy(new_ub, New)

    a = export_source(two_reads_war, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source

    first_read = body.index(".Read(")
    second_read = body.index(".Read(", first_read + 1)
    commit_pos = body.index(".Commit(")
    drain_pos = body.index(".Drain(")
    between_reads = body[first_read:second_read]
    assert "asc_sync_notify(" not in between_reads
    assert "asc_sync_wait(" not in between_reads
    wait_mte2_s = body.index("asc_sync_wait(PIPE_MTE2, PIPE_S")
    notify_s_mte2 = body.index("asc_sync_notify(PIPE_S, PIPE_MTE2", drain_pos)
    assert second_read < wait_mte2_s < commit_pos < drain_pos < notify_s_mte2


def test_unrolled_acquire_no_duplicate_fence():
    @T.prim_func
    def copy_ready(
        Ready: T.Tensor((16,), "uint64"),
        X: T.Tensor((16, 16), "int32"),
        Y: T.Tensor((16, 16), "int32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            tile = T.alloc_shared((16,), "int32")
            for i in T.unroll(15, explicit=True):
                T.wait_until(Ready[i], 1, cond="eq", scope="window")
                T.copy(X[i, :], tile)
                T.copy(tile, Y[i, :])

    a = export_source(copy_ready, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert "PIPE_ALL" not in a.source
    # Each of the 15 unrolled wait_until calls emits exactly one S->MTE2 edge
    # (8 stay on physical event flags, 7 spill to PIPE_S/PIPE_MTE2 mutex slots),
    # while serialized top-level MTE2<->MTE3 edges reuse a single flag id.
    s_mte2_signals = body.count("asc_sync_notify(PIPE_S, PIPE_MTE2") + len(
        re.findall(r"asc_lock\(PIPE_S,\s*\d+,\s*ASC_LOCK_NON_BLOCK\)", body)
    )
    assert s_mte2_signals == 15
    assert "asc_lock(PIPE_MTE3" not in body


def test_acquire_orders_remote_pull_without_duplicate_fence():
    WIDTH = 64

    @T.prim_func
    def wait_pull_copy(
        Ready: T.Tensor((1,), "uint64"),
        X: T.Tensor((WIDTH,), "float32"),
        Y: T.Tensor((WIDTH,), "float32"),
        Out: T.Tensor((2, WIDTH), "float32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            remote_ub = T.alloc_shared((WIDTH,), "float32")
            local_ub = T.alloc_shared((WIDTH,), "float32")
            T.wait_until(Ready[0], 1, cond="eq", scope="window")
            T.copy(T.remote(X[:], peer=1 - rank), remote_ub)
            T.copy(Y[:], local_ub)
            T.copy(remote_ub, Out[0, :])
            T.copy(local_ub, Out[1, :])

    a = export_source(wait_pull_copy, backend="aiv_comm")
    body = _kernel_body(a.source)
    assert "#define TL_V3_SYNC_MANAGED 1" in a.source
    assert not _has_event7(a.source)
    assert body.count("asc_sync_notify(PIPE_S, PIPE_MTE2") == 1
    assert body.count("asc_sync_wait(PIPE_S, PIPE_MTE2") == 1
    assert (
        body.index("tl_commrw::wait_flag(")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("asc_sync_notify(PIPE_S, PIPE_MTE2")
        < body.index("asc_sync_wait(PIPE_S, PIPE_MTE2")
        < body.index(".Pull(")
        < body.index("Y")
    )


def test_non_mesh_device_wait_no_duplicate_sync():
    @T.prim_func
    def poll(Ready: T.Tensor((8,), "uint32")):
        with T.Kernel(1):
            T.wait_until(Ready[0], 1, scope="device")

    src = tilelang.lower(poll, target="ascend", runtime_only=True).kernel_source
    body = _kernel_body(src)
    assert not _has_event7(src)
    assert body.count("asc_sync_notify(PIPE_S, PIPE_MTE2") == 1
    assert body.count("asc_sync_wait(PIPE_S, PIPE_MTE2") == 1
    assert (
        body.index("tl_ubmem::wait_until_local(")
        < body.index("asc_sync_data_barrier(DSB_DDR)")
        < body.index("asc_sync_notify(PIPE_S, PIPE_MTE2")
        < body.index("asc_sync_wait(PIPE_S, PIPE_MTE2")
    )

    @T.prim_func
    def poll_and_copy(
        Ready: T.Tensor((8,), "uint32"),
        X: T.Tensor((16,), "int32"),
        Y: T.Tensor((16,), "int32"),
    ):
        with T.Kernel(1):
            tile = T.alloc_shared((16,), "int32")
            T.wait_until(Ready[0], 1, scope="device")
            T.copy(X[:], tile)
            T.copy(tile, Y[:])

    src2 = tilelang.lower(poll_and_copy, target="ascend", runtime_only=True).kernel_source
    body2 = _kernel_body(src2)
    assert not _has_event7(src2)
    assert body2.count("asc_sync_notify(PIPE_S, PIPE_MTE2") == 1
    assert body2.count("asc_sync_wait(PIPE_S, PIPE_MTE2") == 1
    assert (
        body2.index("tl_ubmem::wait_until_local(")
        < body2.index("asc_sync_data_barrier(DSB_DDR)")
        < body2.index("asc_sync_notify(PIPE_S, PIPE_MTE2")
        < body2.index("asc_sync_wait(PIPE_S, PIPE_MTE2")
        < body2.index("X")
    )
