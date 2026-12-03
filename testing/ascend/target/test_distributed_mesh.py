"""Compile-only and validation tests for the experimental distributed launch."""

import runpy
from pathlib import Path

import pytest
from tvm.error import InternalError

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.contrib import bisheng

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/ascend/p0_communication/ag_gemm_mesh.py"
BACKEND = "aiv_ub_mem_mesh"


@pytest.fixture(scope="module")
def cases():
    return runpy.run_path(str(EXAMPLE))


@pytest.mark.parametrize("shape", [(0,), (-1, 4), (), [4], (2, 2, 2), (True,), (2.0,)])
def test_rejects_invalid_mesh(shape):
    with pytest.raises(ValueError, match="static extents"), T.Kernel(mesh=shape, blocks=32):
        pytest.fail("invalid mesh accepted")


def test_mesh_launch_metadata_and_copy_offsets(cases):
    source = export_source(cases["mesh_copy"], backend=BACKEND)
    assert source.mesh_shape == (2, 2) and source.blocks == 32
    assert not source.relaxed_polling
    assert source.remote_params == (0,) and not source.mixed
    assert source.window_params == (0, 1) and source.device_params == ("A", "Out")
    assert "distributed_mesh_abi.h" in source.source
    assert "tl_p0_context(tl_p0_launch, 4)" in source.source
    assert source.source.count("block_idx") == 2
    assert "tl_p0_context.Rank() >> 1" in source.source
    assert source.source.index("tl_p0_context.Get(") < source.source.index("tl_p0_context.Wait(")


def test_mixed_kernel_local_and_remote_gemm(cases):
    source = export_source(cases["make_ag_gemm_mesh"](), backend=BACKEND)
    assert source.mesh_shape == (4,) and source.blocks == 32
    assert source.device_params == ("A", "Inbox", "Out", "W")
    assert source.remote_params == (0,) and source.mixed
    code = source.source
    assert "__mix__(1, 2)" in code
    assert code.count("GemmConservative<") == 2
    assert "asc_sync_block_" not in code
    assert code.index("asc_sync_intra_wait(PIPE_S") < code.index("(&(Inbox[")
    assert code.index("tl_p0_context.Get(") < code.index("tl_p0_context.Wait(") < code.index("asc_sync_intra_arrive(PIPE_MTE3")


def test_rejects_invalid_export(cases):
    with pytest.raises(ValueError, match="requires backend"):
        export_source(cases["mesh_copy"], backend="aiv_ub_mem")
    with pytest.raises(ValueError, match="Pull-only"):
        export_source(cases["mesh_copy"], backend=BACKEND, allow_relaxed_polling=True)
    with pytest.raises(InternalError, match="1 to 32 local blocks"):
        export_source(cases["make_ag_gemm_mesh"](blocks=33), backend=BACKEND)

    @T.prim_func
    def bad_mesh_size(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
        with T.Kernel(mesh=(1,), blocks=1) as (rank, bx):
            T.wait(T.get(T.remote(A, peer=rank + 1 + bx), B))

    with pytest.raises(ValueError, match="2 to 16 ranks"):
        export_source(bad_mesh_size, backend=BACKEND)

    @T.prim_func
    def legacy(A: T.Tensor((8,), "int32"), B: T.Tensor((8,), "int32")):
        with T.Kernel(2):
            T.wait(T.get(T.remote(A, peer=1 - T.rank()), B))

    with pytest.raises(ValueError, match="requires T.Kernel"):
        export_source(legacy, backend=BACKEND)
    with pytest.raises(InternalError, match="exactly one block"):
        export_source(legacy, backend="aiv_ub_mem")


@pytest.mark.parametrize("variant", ["copy", "gemm", "gemm28"])
def test_real_cann91_mesh_aibin(cases, tmp_path, variant):
    home = bisheng.get_cann_home()
    if not home or not bisheng.get_cann_version(home).startswith("9.1.0"):
        pytest.skip("Requires the installed CANN 9.1.0 SDK")
    func = cases["mesh_copy"] if variant == "copy" else cases["make_ag_gemm_mesh"](blocks=28 if variant == "gemm28" else 32)
    artifact = export_source(func, backend=BACKEND)
    path = tmp_path / "mesh.aibin"
    compile_device(artifact, path_target=path)
    assert artifact.blocks == (28 if variant == "gemm28" else 32)
    if variant == "gemm28":
        assert artifact.symbol == "ag_gemm_mesh_28_kernel"
        assert "wave" in artifact.source
    data = path.read_bytes()
    assert data[:4] == b"\x7fELF"
    assert data[16:18] == b"\x02\x00"


def test_compiled_python_mesh_bundle(cases, tmp_path):
    home = bisheng.get_cann_home()
    if not home or not bisheng.get_cann_version(home).startswith("9.1.0"):
        pytest.skip("Requires the installed CANN 9.1.0 SDK")
    path = tmp_path / "gemm28.aibin"
    compiled = dist.compile_mesh(cases["make_ag_gemm_mesh"](blocks=28), output=path)
    loaded = dist.load_mesh(path)
    assert compiled.mesh_shape == loaded.mesh_shape == (4,)
    assert compiled.blocks == loaded.blocks == 28
    assert [p[0] for p in loaded._parameters] == ["A", "W", "Inbox", "Out"]
    assert loaded.device_params == ("A", "Inbox", "Out", "W")
    assert loaded._remote == {"A"}
    assert loaded._binary == compiled._binary == path.read_bytes()


def test_two_card_gemm_reuses_mesh_abi():
    cases = runpy.run_path(str(EXAMPLE))
    func = cases["make_ag_gemm_mesh"](ranks=2, blocks=28)
    artifact = export_source(func, backend=BACKEND)
    assert artifact.mesh_shape == (2,)
    assert artifact.blocks == 28
    assert artifact.symbol == "ag_gemm_mesh_ep2_28_kernel"
    assert artifact.device_params == ("A", "Inbox", "Out", "W")


@pytest.mark.parametrize("ranks", [2, 4])
def test_python_example_uses_one_mesh_for_copy_and_gemm(monkeypatch, ranks):
    monkeypatch.syspath_prepend(str(EXAMPLE.parent))
    example = runpy.run_path(str(EXAMPLE.parent / "ag_gemm_distributed.py"))
    copy = export_source(example["make_peer_copy"](ranks), backend=BACKEND)
    gemm = export_source(example["make_ag_gemm_mesh"](ranks=ranks, blocks=28), backend=BACKEND)
    assert copy.mesh_shape == gemm.mesh_shape == (ranks,)
    assert copy.device_params == ("A", "Out")
    assert gemm.device_params == ("A", "Inbox", "Out", "W")
