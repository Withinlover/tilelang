"""Compile the toy EP algorithm using the real shared TD/Hcomm/Jetty AOT path."""

from examples.ascend.p0_communication.jetty_moe import jetty_protocol
from tilelang.ascend.distributed.codegen import export_source


def test_moe_dispatch_compute_combine_export():
    artifact = export_source(jetty_protocol, backend="jetty")
    source = artifact.source
    assert artifact.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    assert artifact.jetty_requires_validation
    assert source.count(".EnqueueWrite(") == 3
    assert source.count(".PublishBatch(") == 1
    assert source.count(".Release(") == 2
    assert source.count(".PollGeneration(") == 3  # dispatch, combine, ACK
    assert source.count(".Acquire(") == 2
    assert source.count("AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>()") == 2
    assert "tl::write_gm_bypass_dcache" in source
    assert source.index(".PublishBatch(") < source.index(".Release(") < source.index(".Acquire(")
    assert source.index(".Acquire(") < source.rindex(".EnqueueWrite(") < source.rindex(".Acquire(")
