"""Ascend950 distributed P0 AOT export, separate from the ordinary JIT ABI."""

from dataclasses import dataclass
from pathlib import Path

import tvm
from tvm import tirx

from tilelang.ascend.transform.distributed_p0 import has_distributed_calls
from tilelang.backend.module import create_backend_context
from tilelang.contrib import bisheng
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir
from tilelang.env import TILELANG_TEMPLATE_PATH


@dataclass(frozen=True)
class P0Source:
    source: str
    symbol: str
    # Device parameter order, NOT the DSL/host function argument order.
    device_params: tuple[str, ...]
    window_params: tuple[int, ...]
    relaxed_polling: bool
    backend: str = "ain"


def export_source(func: tirx.PrimFunc, *, allow_relaxed_polling: bool = False, backend: str = "ain") -> P0Source:
    """Export one native kernel. RELAX polling is opt-in, for compilation only.

    No generic TileLang launcher may use the resulting ABI. Its final
    argument is a GM pointer to the selected backend's private Launch record.
    """
    if not isinstance(func, tirx.PrimFunc) or not has_distributed_calls(func):
        raise ValueError("Expected one distributed P0 PrimFunc")
    if backend not in {"ain", "aiv_ub_mem"}:
        raise ValueError(f"Unknown P0 backend: {backend}")
    if backend == "aiv_ub_mem" and allow_relaxed_polling:
        raise ValueError("CANN 9.1 AIV UB_MEM P0 is Pull-only")
    context = create_backend_context("ascend", None, "auto")
    with context.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, context)
        device = _prepare_device_codegen_mod(device)
        if len(device.functions) != 1:
            raise ValueError("Distributed P0 AOT requires one split device kernel")
        (kernel,) = device.functions.values()
        window_params = set()
        unsupported = set()

        def visit(node):
            if not isinstance(node, tirx.Call) or not isinstance(node.op, tvm.ir.Op):
                return
            name = node.op.name
            if name.startswith("tl.distributed.") and name.split(".")[-1] not in {
                "rank", "world_size", "region", "remote", "get", "wait"
            }:
                unsupported.add(name)
            if name == "tl.distributed.region":
                for i, param in enumerate(kernel.params):
                    if node.args[0].same_as(param):
                        window_params.add(i)
                        break

        tirx.stmt_functor.post_order_visit(kernel.body, visit)
        if backend == "aiv_ub_mem" and unsupported:
            raise ValueError(f"CANN 9.1 AIV UB_MEM P0 is Pull-only; unsupported: {sorted(unsupported)}")
        build = tvm.get_global_func("target.source.tilelang_ascend_distributed_p0")
        source = str(build(device, allow_relaxed_polling))
        if backend == "aiv_ub_mem":
            include = "<tl_templates/ascend/distributed_p0.h>"
            if source.count(include) != 1:
                raise RuntimeError("Cannot select the AIV UB_MEM launch ABI")
            source = source.replace(include, "<tl_templates/ascend/distributed_p0_aiv_ub_mem.h>")
            source = source.replace("ascend_gemm_l1<", "tl::dist_p0::GemmConservative<")
    return P0Source(
        source,
        str(kernel.attrs["global_symbol"]),
        tuple(param.name for param in kernel.params),
        tuple(sorted(window_params)),
        "tl_p0_context.PollRelaxed(" in source,
        backend,
    )


def compile_device(artifact: P0Source, *, path_target=None) -> bytearray:
    """Build an actual dav-3510 AIBIN ELF against the selected backend SDK."""
    home = bisheng.get_cann_home()
    sdk = Path(home)
    headers = sdk / "asc" / "include"
    ain = headers / "comm_api" / "aicore"
    version = bisheng.get_cann_version(home)
    if artifact.backend == "aiv_ub_mem":
        if not home or not (version == "9.1.0" or version.startswith("9.1.0.")):
            raise RuntimeError("AIV UB_MEM P0 requires the CANN 9.1.0 SDK")
    elif artifact.backend == "ain":
        if not home or not (version == "9.2.0" or version.startswith("9.2.0.")) or not (ain / "ain" / "ain.h").is_file():
            raise RuntimeError("Distributed P0 requires installed CANN 9.2.0 and its matching AIN device headers")
    else:
        raise ValueError(f"Unknown P0 backend: {artifact.backend}")
    compiler = Path(bisheng.find_bisheng_path()).resolve()
    if not compiler.is_relative_to(sdk.resolve()):
        raise RuntimeError(f"Bisheng {compiler} does not belong to the selected CANN SDK {sdk}")
    linker = Path(bisheng.find_ld_lld_path()).resolve()
    if not linker.is_relative_to(sdk.resolve()):
        raise RuntimeError(f"ld.lld {linker} does not belong to the selected CANN SDK {sdk}")
    includes = [
        TILELANG_TEMPLATE_PATH,
        headers,
        headers / "basic_api",
        headers / "tensor_api",
        headers / "utils",
        headers / "adv_api",
        sdk / "include",
        sdk / "include" / "hccl",
        sdk / "include" / "hcomm",
        sdk / "pkg_inc",
    ]
    if artifact.backend == "ain":
        includes.insert(includes.index(sdk / "include"), ain)
    return bisheng.compile_ascend(
        artifact.source,
        npu_arch="dav-3510",
        target_format="aibin",
        options=[f"-I{path}" for path in includes],
        path_target=path_target,
    )
