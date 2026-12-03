"""Check the real AscendC lowerer, not a postprocessor or an AIN mock."""

from pathlib import Path
import runpy
import subprocess

import pytest

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.contrib import bisheng


@pytest.fixture(scope="module")
def fixtures():
    root = Path(__file__).resolve().parents[3]
    return runpy.run_path(str(root / "testing/ascend/fixtures/distributed/ag_gemm_codegen.py"))


def test_standard_jit_rejects_unbound_distributed_windows(fixtures):
    with pytest.raises(tilelang.tvm.error.InternalError, match="standard JIT launcher does not bind"):
        tilelang.lower(fixtures["ag_gemm_pull_p0"], target="ascend")


def check_sections(kernel):
    assert "__mix__(1, 2)" in kernel.source
    aic, aiv = kernel.source.split("if ASC_IS_AIC", 1)[1].split("if ASC_IS_AIV", 1)
    assert "if (asc_get_sub_block_id() == 0)" in aiv
    assert aic.count("ascend_gemm_l1<") == 2
    assert "tl::dist_p0::Work" not in aic and "ascend_gemm_l1<" not in aiv
    assert aic.index("asc_sync_block_wait(PIPE_MTE2, 3)") < aic.index("(&(Inbox[")
    assert aic.rindex("asc_sync();") < aic.index("asc_sync_block_arrive(PIPE_FIX, 4)")
    submit = aiv.index("tl_p0_context.Get(")
    local = aiv.index("asc_sync_block_arrive(PIPE_S, 2)")
    wait = aiv.index("tl_p0_context.Wait(v);")
    remote = aiv.index("asc_sync_block_arrive(PIPE_S, 3)")
    consumed = aiv.index("asc_sync_block_wait(PIPE_S, 4)")
    assert submit < local < wait < remote < consumed
    assert ".PollRelaxed(" not in aiv and ".Signal(" not in aiv


def test_pull_uses_local_get_completion(fixtures):
    kernel = export_source(fixtures["ag_gemm_pull_p0"])
    assert not kernel.relaxed_polling
    assert kernel.device_params == ("A", "Inbox", "Out", "W")
    assert kernel.window_params == (0, 1)
    check_sections(kernel)


def test_emits_exact_offset_tail_and_empty_payload(fixtures):
    kernel = export_source(fixtures["region_p0"])
    assert "__vector__" in kernel.source
    assert kernel.device_params == ("X", "Y")
    assert kernel.window_params == (0, 1)
    src = kernel.source
    assert "Region{0, 4, static_cast<uint64_t>(8), static_cast<uint64_t>(7)}" in src
    assert "Region{1, 4, static_cast<uint64_t>(16), static_cast<uint64_t>(7)}" in src
    assert "Region{0, 4, static_cast<uint64_t>(32), static_cast<uint64_t>(7)}" in src
    assert "Region{0, 4, static_cast<uint64_t>(0), static_cast<uint64_t>(0)}" in src
    assert src.count("tl::dist_p0::Work ") == src.count("tl_p0_context.Wait(") == 4
    assert "tl_p0_context.WorldSize()" in src and "tl_p0_context.Rank()" in src


def test_rejects_aic_only_and_multi_block():
    root = Path(__file__).resolve().parents[3]
    cube = runpy.run_path(str(root / "testing/ascend/fixtures/distributed/ag_gemm_frontend.py"))["ag_gemm_two_rank"]
    with pytest.raises(tilelang.tvm.error.InternalError, match="requires a vector kernel"):
        export_source(cube)

    @T.prim_func
    def several(X: T.Tensor((64,), "int32"), Y: T.Tensor((64,), "int32")):
        with T.Kernel(2):
            T.wait(T.get(T.remote(X, peer=1), Y))

    with pytest.raises(tilelang.tvm.error.InternalError, match="requires exactly one block"):
        export_source(several)


def test_rejects_conflicting_ub():
    @T.prim_func
    def both(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            ub = T.alloc_shared((64,), "float32")
            T.copy(X, ub)
            T.copy(ub, Y)
            T.wait(T.get(T.remote(X, peer=1), Y))

    with pytest.raises(tilelang.tvm.error.InternalError, match="reserves UB for AIN"):
        export_source(both)


@T.prim_func
def _large_transfers(X: T.Tensor((67108866,), "int32"), Y: T.Tensor((67108866,), "int32")):
    with T.Kernel(1):
        first = T.put(X[0:67108865], T.remote(Y[1:67108866], peer=1))
        T.wait(first)
        second = T.get(T.remote(Y[1:67108866], peer=1), X[0:67108865])
        # A repeated wait on completed first must not drain the newer second.
        T.wait(first)
        T.wait(second)


@pytest.mark.parametrize(
    "fixture", ["ag_gemm_pull_p0", "region_p0", "large_transfers"]
)
def test_real_cann92_compiles_and_links(fixtures, fixture, tmp_path):
    home = bisheng.get_cann_home()
    header = Path(home) / "asc/include/comm_api/aicore/ain/ain.h"
    if not home or not header.is_file() or not bisheng.get_cann_version(home).startswith("9.2.0"):
        pytest.skip("Requires the installed CANN 9.2.0 AIN SDK")
    func = _large_transfers if fixture == "large_transfers" else fixtures[fixture]
    kernel = export_source(func)
    if fixture == "large_transfers":
        assert "static_cast<uint64_t>(67108865)" in kernel.source
        assert kernel.source.count("tl_p0_context.Wait(v);") == 2
    path = tmp_path / "device.aibin"
    binary = compile_device(kernel, path_target=path)
    assert binary[:4] == b"\x7fELF"
    assert binary[16:18] == b"\x02\x00"  # ET_EXEC, not an unlinked CCE object
    sections = subprocess.check_output(["readelf", "-SW", path], text=True)
    assert ".text" in sections and ".ascend.meta" in sections
    suffixes = ("_mix_aic", "_mix_aiv") if fixture.startswith("ag_gemm") else ("",)
    assert all(kernel.symbol + suffix in sections for suffix in suffixes)


def _pull_910_pair(fixtures):
    make = fixtures["make_ag_gemm"]
    return [export_source(make(aiv_ub_mem=True, serial_pull=serial), backend="aiv_ub_mem")
            for serial in (False, True)]


def test_aiv_ub_mem_only_accepts_pull(fixtures):
    with pytest.raises(ValueError, match="Pull-only"):
        export_source(fixtures["region_p0"], backend="aiv_ub_mem")
    with pytest.raises(ValueError, match="Pull-only"):
        export_source(fixtures["ag_gemm_pull_p0"], allow_relaxed_polling=True, backend="aiv_ub_mem")
    with pytest.raises(ValueError, match="Unknown P0 backend"):
        export_source(fixtures["ag_gemm_pull_p0"], backend="missing")


def test_aiv_ub_mem_control_only_changes_start_flag_order(fixtures):
    overlap, serial = _pull_910_pair(fixtures)
    flag = "        asc_sync_intra_arrive(PIPE_MTE2, 2);\n"
    for kernel in (overlap, serial):
        assert kernel.backend == "aiv_ub_mem" and not kernel.relaxed_polling
        assert "distributed_p0_aiv_ub_mem.h" in kernel.source
        assert kernel.device_params == ("A", "Inbox", "Out", "W")
        assert kernel.window_params == (0, 1)
        get = kernel.source.index("tl_p0_context.Get(")
        wait = kernel.source.index("tl_p0_context.Wait(v);")
        done = kernel.source.index("asc_sync_intra_arrive(PIPE_MTE3, 3)")
        assert "asc_sync_block_" not in kernel.source
        assert kernel.source.count("GemmConservative<") == 2
        assert "asc_lock(" not in kernel.source and "asc_unlock(" not in kernel.source
        assert kernel.source.index("asc_sync_intra_wait(PIPE_S, 3)") < kernel.source.index("(&(Inbox[")
        assert "asc_sync_intra_arrive(PIPE_FIX, 4)" in kernel.source
        assert "asc_sync_intra_wait(PIPE_S, 4)" in kernel.source
        assert kernel.source.count(flag) == 1 and get < wait < done
        if kernel is overlap:
            assert kernel.source.index(flag) < get
        else:
            assert wait < kernel.source.index(flag) < done
    assert overlap.source.replace(flag, "") == serial.source.replace(flag, "").replace(serial.symbol, overlap.symbol)


@pytest.mark.parametrize("variant", ("overlap", "serial", "copy"))
def test_real_cann91_pull_compiles_and_links(fixtures, tmp_path, variant):
    home = bisheng.get_cann_home()
    if not home or not bisheng.get_cann_version(home).startswith("9.1.0"):
        pytest.skip("Requires the installed CANN 9.1.0 SDK")
    if variant == "copy":
        kernel = export_source(fixtures["pull_copy_910_p0"], backend="aiv_ub_mem")
        assert kernel.device_params == ("X", "Y")
        assert kernel.window_params == (0, 1)
        assert "Region{0, 4, static_cast<uint64_t>(8), static_cast<uint64_t>(16)}" in kernel.source
        assert "Region{1, 4, static_cast<uint64_t>(16), static_cast<uint64_t>(16)}" in kernel.source
    else:
        kernel = _pull_910_pair(fixtures)[variant == "serial"]
    path = tmp_path / "device.aibin"
    binary = compile_device(kernel, path_target=path)
    assert binary[:4] == b"\x7fELF"
    assert binary[16:18] == b"\x02\x00"  # ET_EXEC, not an unlinked CCE object
    sections = subprocess.check_output(["readelf", "-SW", path], text=True)
    assert ".ascend.meta" in sections
    suffixes = ("",) if variant == "copy" else ("_mix_aic", "_mix_aiv")
    assert all(kernel.symbol + suffix in sections for suffix in suffixes)


@pytest.mark.parametrize("rows, cols", [(256, 64), (256, 256), (128, 256), (64, 256)])
def test_pull_sweep_shapes_and_abi(fixtures, rows, cols):
    make = fixtures["make_ag_gemm"]
    options = dict(aiv_ub_mem=True, rows=rows, cols=cols, tagged=True)
    for schedule, params in (
        ("paired", ("A", "Inbox", "Out", "W")),
        ("prefetch", ("A", "Inbox", "Out", "W")),
        ("comm", ("A", "Inbox")),
        ("local", ("A", "Out", "W")),
    ):
        kernel = export_source(make(**options, schedule=schedule), backend="aiv_ub_mem")
        assert kernel.device_params == params
        assert kernel.window_params == (() if schedule == "local" else (0, 1))
        if schedule == "prefetch":
            src = kernel.source
            assert src.count("GemmConservative<") == 2
            assert f"GemmConservative<{rows}, 128, {cols}," in src
            assert f"{2048 // rows}; ++" in src
            assert src.index("asc_sync_intra_wait(PIPE_S, 3)") < src.index("asc_sync_intra_arrive(PIPE_S, 4)") < src.index("(&(Inbox[")
            assert src.index("tl_p0_context.Get(") < src.index("tl_p0_context.Wait(v);") < src.index("asc_sync_intra_arrive(PIPE_MTE3, 3)")
            assert "asc_sync_intra_wait(PIPE_S, 4)" in src
            assert "asc_sync_intra_wait(PIPE_S, 2)" not in src
            assert "asc_sync_intra_arrive(PIPE_FIX, 4)" not in src
        elif schedule == "comm":
            assert "GemmConservative<" not in kernel.source
            assert "asc_sync_intra_" not in kernel.source
        elif schedule == "local":
            assert kernel.source.count("GemmConservative<") == 1
            assert "tl_p0_context.Get(" not in kernel.source
            assert "asc_sync_intra_" not in kernel.source


@pytest.mark.parametrize("cols", [128, 256])
def test_official_shape_uses_packed_wire_abi_and_local_first_schedule(cols):
    root = Path(__file__).resolve().parents[3]
    make = runpy.run_path(str(root / "testing/ascend/fixtures/distributed/ag_gemm_official_schedule.py"))[
        "make_official_shape"
    ]
    serial, interleaved, local_first = [
        export_source(make(cols, schedule), backend="aiv_ub_mem")
        for schedule in ("pull_serial", "interleaved", "local_first")
    ]
    for kernel in (serial, interleaved, local_first):
        src = kernel.source
        assert kernel.device_params == ("A", "A_wire", "Inbox", "Inbox_wire", "Out", "W")
        assert kernel.window_params == (1, 3)
        assert "__gm__ half* A" in src and "__gm__ half* Out" in src
        assert "Region{1, 4," in src and "Region{3, 4," in src
        assert "static_cast<uint64_t>(32768)" in src
        assert src.count("static_cast<asc_quant_mode>(1)") == 2
        assert src.count("GemmConservative<") == 2
    src = local_first.source
    assert src.index("GemmConservative<") < src.index("asc_sync_intra_wait(PIPE_S") < src.index("(&(Inbox[")
    assert src.index("tl_p0_context.Get(") < src.index("tl_p0_context.Wait(v);") < src.index("asc_sync_intra_arrive(PIPE_MTE3")
    assert "asc_sync_intra_wait(PIPE_S, 4)" not in src
    assert "asc_sync_intra_wait(PIPE_S, 1)" in serial.source
    assert "asc_sync_intra_arrive(PIPE_MTE3, 1)" in serial.source
    assert "asc_sync_intra_wait(PIPE_S, 4)" in interleaved.source
