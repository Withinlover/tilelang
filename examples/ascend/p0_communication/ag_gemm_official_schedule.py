"""CANN 9.1 Pull AG+GEMM controls and official-style local-first schedule."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import P0Source, compile_device, export_source
from tilelang.ascend.language import distributed as TD


def make_official_shape(cols: int, schedule: str):
    """FP16 input/output, FP32 accumulation; B stored as [N,K]."""
    if cols not in (128, 256) or schedule not in ("pull_serial", "interleaved", "local_first"):
        raise ValueError("unsupported official comparison fixture")
    all_first = schedule != "interleaved"
    serial = schedule == "pull_serial"

    @T.prim_func
    def ag_gemm(
        A: T.Tensor((2048, 256), "float16"),
        A_wire: T.Tensor((2048, 128), "int32"),
        Inbox_wire: T.Tensor((2048, 128), "int32"),
        W: T.Tensor((cols, 256), "float16"),
        Inbox: T.Tensor((2048, 256), "float16"),
        Out: T.Tensor((4096, cols), "float16"),
    ):
        with T.MixedKernel(1, sids=1):
            rank = TD.rank()
            peer = 1 - rank

            with T.Cube():
                a_l1 = T.alloc_l1((256, 256), "float16")
                w_l1 = T.alloc_l1((cols, 256), "float16")
                acc = T.alloc_l0c((256, cols), "float32")
                T.copy(W, w_l1)
                if all_first:
                    if serial:
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", 1)
                    # The entire local shard is independent of remote arrivals.
                    for i in T.serial(8):
                        row = i * 256
                        T.copy(A[row : row + 256, :], a_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc, Out[rank * 2048 + row, 0])
                        T.ascend_pipe_barrier("PIPE_ALL")
                for i in T.serial(8):
                    row = i * 256
                    if all_first:
                        # Distinct readiness flags: no lost generation or slot reuse.
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", i + 2)
                    else:
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", 2)
                        T.copy(A[row : row + 256, :], a_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc, Out[rank * 2048 + row, 0])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", 3)
                    T.copy(Inbox[row : row + 256, :], a_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc, Out[peer * 2048 + row, 0])
                    T.ascend_pipe_barrier("PIPE_ALL")
                    if not all_first:
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4)

            with T.Vector(1):
                for i in T.serial(8):
                    row = i * 256
                    if not all_first:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 2)
                    # The test launcher aliases these packed int32 windows
                    # with the FP16 inputs/inbox: two FP16 elements per word.
                    # Pull copies bits and the AIC reads the FP16 view.
                    work = TD.get(
                        TD.remote(A_wire[row : row + 256, :], peer=peer), Inbox_wire[row : row + 256, :]
                    )
                    TD.wait(work)
                    if all_first:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", i + 2)
                    else:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", 4)
                if serial:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)

    return ag_gemm.with_attr("global_symbol", f"ag_gemm_fp16_n{cols}_{schedule}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cols", type=int, choices=(128, 256), default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def artifacts():
        for schedule in ("pull_serial", "interleaved", "local_first"):
            artifact = export_source(make_official_shape(args.cols, schedule), backend="aiv_ub_mem")
            assert artifact.device_params == ("A", "A_wire", "Inbox", "Inbox_wire", "Out", "W")
            assert artifact.window_params == (1, 3)
            yield artifact
        hand = Path(__file__).with_name("ag_gemm_native_control.asc").read_text()
        for serial in (True, False):
            tag = "native_serial" if serial else "native_local_first"
            symbol = f"ag_gemm_fp16_n{args.cols}_{tag}_kernel"
            define = f"#define BENCH_COLS {args.cols}\n#define BENCH_SERIAL {int(serial)}\n#define BENCH_SYMBOL {symbol}\n"
            yield P0Source(
                source=define + hand,
                symbol=symbol,
                device_params=("input", "input_wire", "inbox", "inbox_wire", "output", "weight"),
                window_params=(1, 3),
                relaxed_polling=False,
                backend="aiv_ub_mem",
            )

    for artifact in artifacts():
        stem = args.output / artifact.symbol
        meta = asdict(artifact)
        stem.with_suffix(".asc").write_text(meta.pop("source"))
        stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        if args.compile:
            binary = compile_device(artifact, path_target=stem.with_suffix(".aibin"))
            assert binary[:4] == b"\x7fELF"
        print(stem, flush=True)


if __name__ == "__main__":
    main()
