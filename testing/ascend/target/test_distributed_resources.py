"""Resource usage of the split AIV kernel. Queue costs here are synthetic."""

import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import QueueBudget, export_source


def _batches(separate):
    @T.prim_func
    def kernel(x: T.Tensor((16, 8), "int32"), y: T.Tensor((16, 8), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            peer = 1 - rank
            a = T.channel(peer, protocol="ub_ctp")
            b = T.channel(peer, protocol="ub_ctp")
            for i in T.unroll(8, explicit=True):
                T.write(a, x[i, :], T.remote(y[i, :], peer=peer), commit=False)
            T.commit(a)
            if separate:
                T.drain(a)
            for j in T.unroll(8, explicit=True):
                T.write(b, x[j + 8, :], T.remote(y[j + 8, :], peer=peer), commit=False)
            T.commit(b)
            if not separate:
                T.drain(a)
            T.drain(b)

    return kernel


def test_shared_queue_across_workspaces():
    source = export_source(_batches(False))
    resources = source.dump_plan(detailed=True)["resources"]
    queues = resources["queues"]
    assert {(q["rank"], q["lane"], q["peer"]) for q in queues} == {(0, 0, 1), (1, 0, 0)}
    assert resources["ub"]["allocated_bytes"] == 1024
    for q in queues:
        assert q["requests"] == q["peak_requests"] == 16
        assert q["peak_site"] == 16
        assert q["peak_signaled"] == 2
        assert q["commits"] == q["drains"] == 2
    assert "resources" not in source.dump_plan()
    with pytest.raises(ValueError, match="QueueBudget"):
        source.verify_resources()


def test_reclamation_and_reservations():
    source = export_source(_batches(True))
    limits = dict(sq_depth=20, cq_depth=2, sq_reserved=4, cq_reserved=1, costs={"write": (2, 1)})
    with pytest.raises(ValueError, match="SQ"):
        source.verify_resources(queue_budget=QueueBudget(**limits))
    budget = QueueBudget(**limits, drain_reclaims=True)
    resources = source.verify_resources(queue_budget=budget)
    assert resources == source.dump_plan(detailed=True, queue_budget=budget)["resources"]
    assert resources["queue_budget"] == dict(sq_available=16, cq_available=1, drain_reclaims=True)
    for q in resources["queues"]:
        assert q["requests"] == 16 and q["peak_requests"] == 8
        assert q["peak_signaled"] == 1
        assert q["sq_required"] == 16 and q["cq_required"] == 1
    with pytest.raises(ValueError, match="CQ"):
        source.verify_resources(queue_budget=QueueBudget(**{**limits, "costs": {"write": (2, 2)}}, drain_reclaims=True))
    with pytest.raises(ValueError, match="SQ"):
        export_source(_batches(False)).verify_resources(queue_budget=budget)


def test_drain_keeps_other_workspace_live():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((4, 8), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            peer = 1 - rank
            a = T.channel(peer, protocol="ub_ctp")
            b = T.channel(peer, protocol="ub_ctp")
            T.write(a, x[:], T.remote(y[0, :], peer=peer))
            T.write(b, x[:], T.remote(y[1, :], peer=peer))
            T.drain(a)
            T.write(a, x[:], T.remote(y[2, :], peer=peer))
            T.write(a, x[:], T.remote(y[3, :], peer=peer))
            T.drain(a)
            T.drain(b)

    limits = QueueBudget(sq_depth=6, cq_depth=3, costs={"write": (2, 1)}, drain_reclaims=True)
    queues = export_source(kernel).verify_resources(queue_budget=limits)["queues"]
    assert len(queues) == 2
    assert all(q["peak_requests"] == 3 and q["sq_required"] == 6 and q["cq_required"] == 3 for q in queues)


def test_invalid_budget():
    with pytest.raises(ValueError, match="reservation"):
        QueueBudget(sq_depth=4, cq_depth=8, sq_reserved=4, costs={})
    with pytest.raises(ValueError, match="positive"):
        QueueBudget(sq_depth=4, cq_depth=8, costs={"write_notify": (0, 1)})


@pytest.mark.parametrize("extra", [0, 32])
def test_ub_capacity(extra):
    size = (248 * 1024 + extra) // 4

    @T.prim_func
    def kernel(x: T.Tensor((size,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            tile = T.alloc_shared((size,), "int32")
            T.copy(T.remote(x[:], peer=1 - rank), tile)

    source = export_source(kernel)
    if extra:
        with pytest.raises(ValueError, match="UB allocation exceeds.*32 bytes"):
            source.verify_resources()
    else:
        assert source.verify_resources()["ub"]["remaining_bytes"] == 0


def test_dynamic_peer_requires_evidence():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), dest: T.int32):
        with T.Kernel(1, mesh=(3,)) as (rank, bx):
            ch = T.channel(dest, protocol="ub_ctp")
            T.write(ch, x[:], T.remote(y[:], peer=dest))
            T.drain(ch)

    source = export_source(kernel)
    assert source.dump_plan(detailed=True)["resources"]["queues"] == []
    with pytest.raises(ValueError, match="Unresolved CommRW queue"):
        source.verify_resources(queue_budget=QueueBudget(sq_depth=8, cq_depth=8, costs={"write": (1, 1)}))
