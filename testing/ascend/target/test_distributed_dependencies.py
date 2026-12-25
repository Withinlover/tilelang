"""Rank-specialized AIV dependency checks. No runtime group or NPU required."""

import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


def _exchange(case):
    @T.prim_func
    def kernel(x: T.Tensor((16,), "int32"), y: T.Tensor((32,), "int32"), flag: T.Tensor((16,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            ub = T.alloc_shared((16,), "int32")
            if case == "cycle":
                T.wait_until(flag[0], 1, cond="eq", scope="window")
            T.write(ch, x[:], T.remote(y[8:24], peer=p), notify=(T.remote(flag[0], peer=p), 1))
            T.drain(ch)
            if case == "early":
                T.copy(y[8:24], ub)
            if case != "cycle":
                T.wait_until(flag[8 if case == "slot" else 0], 2 if case == "epoch" else 1, cond="eq", scope="window")
            if case == "partial":
                T.copy(y[:16], ub)
            elif case == "valid":
                T.copy(y[8:24], ub)
            T.ascend_pipe_barrier("PIPE_ALL")

    return kernel


def test_publication_and_consumer():
    source = export_source(_exchange("valid"))
    graph = source.verify_communication()
    assert graph == source.dump_plan(detailed=True)["dependencies"]
    nodes = graph["nodes"]
    pairs = [(nodes[e["source"]], nodes[e["target"]]) for e in graph["edges"] if e["kind"] == "publish"]
    assert {(src["rank"], dst["rank"]) for src, dst in pairs} == {(0, 1), (1, 0)}
    for src, dst in pairs:
        assert src["kind"] == "write_notify" and dst["kind"] == "wait_until"
        assert src["payload"]["byte_offset"] == 32 and src["payload"]["nbytes"] == 64
    assert sum(e["kind"] == "consume" for e in graph["edges"]) == 2


@pytest.mark.parametrize("case,reason", [("epoch", "epoch"), ("slot", "slot"), ("cycle", "cycle")])
def test_invalid_protocol(case, reason):
    with pytest.raises(ValueError, match=reason):
        export_source(_exchange(case))


@pytest.mark.parametrize("case", ["early", "partial"])
def test_unproven_payload_read(case):
    with pytest.raises(ValueError, match="payload"):
        export_source(_exchange(case)).verify_communication()


def test_rank_guard_and_block_specialization():
    @T.prim_func
    def send(x: T.Tensor((2, 16), "int32"), y: T.Tensor((2, 16), "int32"), flag: T.Tensor((2, 8), "uint64")):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            if rank == 0:
                ch = T.channel(1, protocol="ub_ctp", lane=bx)
                T.write(ch, x[bx, :], T.remote(y[bx, :], peer=1), notify=(T.remote(flag[bx, 0], peer=1), bx + 1))
                T.drain(ch)
            else:
                T.wait_until(flag[bx, 0], bx + 1, cond="eq", scope="window")
                x[bx, 0] = y[bx, 1]

    graph = export_source(send).verify_communication()
    links = [e for e in graph["edges"] if e["kind"] == "publish"]
    assert len(links) == 2
    for e in links:
        src, dst = (graph["nodes"][e[k]] for k in ("source", "target"))
        assert src["rank"] == 0 and dst["rank"] == 1 and src["block"] == dst["block"]
    assert sum(e["kind"] == "consume" for e in graph["edges"]) == 2


@pytest.mark.parametrize("ack", ["none", "early", "after_read"])
def test_payload_reuse(ack):
    @T.prim_func
    def reuse(x: T.Tensor((16,), "int32"), y: T.Tensor((16,), "int32"), flag: T.Tensor((16,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            for i in T.serial(2):
                if rank == 0:
                    T.write(ch, x[:], T.remote(y[:], peer=1 - rank), notify=(T.remote(flag[0], peer=1 - rank), i + 1))
                    T.drain(ch)
                    if ack != "none":
                        T.wait_until(flag[8], i + 1, cond="eq", scope="window")
                else:
                    T.wait_until(flag[0], i + 1, cond="eq", scope="window")
                    if ack != "early":
                        x[0] = y[0]
                    if ack != "none":
                        T.write(ch, i + 1, T.remote(flag[8], peer=1 - rank))
                        T.drain(ch)
                    if ack == "early":
                        x[0] = y[0]

    if ack == "after_read":
        graph = export_source(reuse).verify_communication()
        assert any(e["kind"] == "reuse" for e in graph["edges"])
    else:
        with pytest.raises(ValueError, match="after read" if ack == "early" else "reuse"):
            export_source(reuse).verify_communication()


def test_unacquired_scalar_read():
    @T.prim_func
    def kernel(x: T.Tensor((16,), "int32"), y: T.Tensor((16,), "int32"), flag: T.Tensor((8,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            T.write(ch, x[:], T.remote(y[:], peer=p), notify=(T.remote(flag[0], peer=p), 1))
            T.drain(ch)
            x[0] = y[0]

    with pytest.raises(ValueError, match="payload read"):
        export_source(kernel).verify_communication()


def test_invalid_peer_after_rank_specialization():
    @T.prim_func
    def pull_bad(x: T.Tensor((8,), "int32")):
        with T.Kernel(1, mesh=(4,)) as (rank, bx):
            tile = T.alloc_shared((8,), "int32")
            T.copy(T.remote(x[:], peer=1 - rank), tile)

    with pytest.raises(ValueError, match="Invalid peer -1 on rank 2"):
        export_source(pull_bad)


def test_signal_on_another_channel_cannot_publish_data():
    @T.prim_func
    def kernel(x: T.Tensor((8,), "int32"), y: T.Tensor((8,), "int32"), ready: T.Tensor((8,), "uint64")):
        with T.Kernel(1, mesh=(3,)) as (rank, bx):
            p, q = (rank + 1) % 3, (rank + 2) % 3
            first = T.channel(p, protocol="ub_ctp")
            second = T.channel(q, protocol="ub_ctp")
            T.write(first, x[:], T.remote(y[:], peer=p))
            T.drain(first)
            T.write(second, 1, T.remote(ready[0], peer=q))
            T.drain(second)
            T.wait_until(ready[0], 1, cond="eq", scope="window")
            x[0] = y[0]

    with pytest.raises(ValueError, match="Unnotified write"):
        export_source(kernel).verify_communication()


@pytest.mark.parametrize("missing", ["MTE2_MTE3", "MTE3_S"])
def test_missing_hybrid_handoff(missing):
    @T.prim_func
    def forward(x: T.Tensor((16,), "int32"), y: T.Tensor((16,), "int32"), z: T.Tensor((16,), "int32")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            peer = 1 - rank
            tile = T.alloc_shared((16,), "int32")
            ch = T.channel(peer, protocol="ub_ctp")
            T.copy(T.remote(x[:], peer=peer), tile)
            if missing != "MTE2_MTE3":
                T.ascend_set_flag("MTE2_MTE3", 0)
                T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(tile, y)
            if missing != "MTE3_S":
                T.ascend_pipe_barrier("PIPE_ALL")
            T.write(ch, y[:], T.remote(z[:], peer=peer))
            T.drain(ch)

    with pytest.raises(ValueError, match=f"Missing {missing} handoff"):
        export_source(forward).verify_communication()
