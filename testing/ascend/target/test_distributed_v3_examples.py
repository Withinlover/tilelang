"""Export the actual V3 examples without initializing a communication group."""

import pytest

from examples.ascend.distributed_v3 import hybrid_gemm, mc2_collectives, ub_ctp_reduce_scatter, ub_mem_add
from tilelang import tvm
from tilelang.ascend.distributed.codegen import QueueBudget, export_source


def test_pull_add():
    a = export_source(ub_mem_add.pull_add, backend="aiv_comm")
    assert a.blocks == ub_mem_add.ROWS
    assert a.protocols == ("ub_mem",)
    assert a.plan == ("pull",)
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Pull(") < a.source.index("PIPE_MTE2, PIPE_V") < a.source.index("PIPE_V, PIPE_MTE3")


def test_batched_reduce_scatter():
    a = export_source(ub_ctp_reduce_scatter.reduce_scatter, backend="aiv_comm")
    assert a.blocks == 1
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("read", "read", "commit", "drain")
    assert "simd_inst::vadd" in a.source
    assert a.source.index(".Drain(") < a.source.index("Inbox[0]") < a.source.index("PIPE_MTE2, PIPE_V")


def test_sharded_linear():
    a = export_source(hybrid_gemm.sharded_linear, backend="aiv_comm")
    assert a.mixed and a.blocks == 1
    assert a.protocols == ("ub_mem", "ub_ctp")
    assert a.plan == ("pull", "write", "drain", "wait_until")
    assert a.source.count("GemmConservative<") == 2
    assert a.source.index(".WriteNotify(") < a.source.index(".Drain(") < a.source.index("tl_commrw::wait_flag(")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert {a.device_params[i] for i in a.window_params} == {"X", "Send", "Y", "Ready"}
    graph = a.verify_communication()
    nodes = graph["nodes"]
    assert sum(n["kind"] == "gemm" and n["core"] == "cube" for n in nodes) == 4
    cross = [(nodes[e["source"]], nodes[e["target"]]) for e in graph["edges"] if e["kind"] == "cross_core"]
    assert {(src["flag"], src["core"], dst["core"]) for src, dst in cross} == {(2, "vector", "cube"), (3, "cube", "vector")}
    assert sum(e["kind"] == "local_data" for e in graph["edges"]) == 2
    assert sum(e["kind"] == "handoff" for e in graph["edges"]) == 4
    assert a.resource_facts["ub"]["allocated_bytes"] == 8704
    assert sum(e["kind"] == "publish" for e in graph["edges"]) == 2


@pytest.mark.parametrize("flag,buffer", [(2, "PeerX"), (3, "Send")])
def test_missing_cross_core_handoff(flag, buffer):
    def remove_pair(stmt):
        op = stmt.value
        if (
            isinstance(op, tvm.tirx.Call)
            and op.op.name in ("tl.ascend_cross_core_set_flag", "tl.ascend_cross_core_wait_flag")
            and int(op.args[2]) == flag
        ):
            return tvm.tirx.Evaluate(0)

    func = hybrid_gemm.sharded_linear
    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, remove_pair, ["tirx.Evaluate"])
    with pytest.raises(ValueError, match=f"cross-core handoff for {buffer}"):
        export_source(func.with_body(body)).verify_communication()


@pytest.mark.parametrize("engine", ["ccu", "aicpu_ts"])
@pytest.mark.parametrize("name", ["all_gather", "all_reduce", "reduce_scatter", "all_to_all", "all_to_all_varlen", "all_to_all_v_write"])
def test_mc2_examples(name, engine):
    func = mc2_collectives.CASES[name]
    if engine == "aicpu_ts" and name == "all_to_all_v_write":
        with pytest.raises(NotImplementedError, match="CCU"):
            export_source(func, backend="mc2_aicpu_ts")
        return
    a = export_source(func, backend="mc2_" + engine)
    assert a.mesh_shape == (2,)
    assert a.plan == ("mc2_" + name,)
    rounds = 2 if name == "all_gather" else 1
    assert a.source.count(".Commit(") == a.source.count(".Wait(") == rounds


def test_independent_commrw_lanes():
    from examples.ascend.distributed_v3.ub_ctp_lanes import exchange_rows

    a = export_source(exchange_rows, backend="aiv_comm")
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert "#define TL_V3_CTP_LANES 32" in a.source
    assert a.plan == ("write", "drain", "wait_until")
    assert tuple(a.device_params[i] for i in a.signal_params) == ("Ready",)
    assert sum(e["kind"] == "publish" for e in a.verify_communication()["edges"]) == 64
    budget = QueueBudget(sq_depth=2, cq_depth=1, costs={"write_notify": (2, 1)})
    queues = a.verify_resources(queue_budget=budget)["queues"]
    assert {(q["rank"], q["lane"], q["peer"]) for q in queues} == {(r, lane, 1 - r) for r in range(2) for lane in range(32)}


@pytest.mark.parametrize("broadcast", [True, False])
def test_ep8_deepep_exchange(broadcast):
    from examples.ascend.distributed_v3 import ep8_transport as wire

    words = wire.PACK if broadcast else wire.PARTIAL
    a = export_source(wire.exchange(words, broadcast), backend="aiv_comm")
    assert a.mesh_shape == (8,)
    assert a.blocks == a.lanes == 32
    assert a.protocols == ("ub_ctp",)
    assert a.plan == ("atomic_load", "write", "drain", "wait_until")
    assert {a.device_params[i] for i in a.signal_params} == {"Step", "Done"}
    # Dynamic epoch, static queues. Each rank handles its four local stripes without CommRW.
    budget = QueueBudget(sq_depth=2, cq_depth=1, costs={"write_notify": (2, 1)})
    queues = a.verify_resources(queue_budget=budget)["queues"]
    assert len(queues) == 8 * 7 * 4
    assert all(q["peak_signaled"] == 1 for q in queues)
    with pytest.raises(ValueError, match="Dynamic expression"):
        a.verify_communication()
