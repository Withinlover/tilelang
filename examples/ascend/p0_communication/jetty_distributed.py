"""Compile and run a two-card Jetty protocol or MoE example from Python."""

import argparse
import ctypes
import multiprocessing as mp
from multiprocessing.connection import wait
import time

import numpy as np

from tilelang.ascend import distributed as dist

from _jetty_inputs import CANARY, FINAL_EPOCH, moe_input, protocol_input, verify_moe, verify_protocol
from jetty_explicit_protocol import jetty_protocol as explicit
from jetty_moe import jetty_protocol as moe
from jetty_v2_protocol import jetty_protocol as protocol


PROGRAMS = {"protocol": protocol, "explicit": explicit, "moe": moe}
WINDOWS = (((192,), "uint64"), ((256,), "int32"), ((8, 256), "int32"), ((256,), "int32"), ((2, 256), "int32"))


def _checked(fn, *args):
    result = fn(*args)
    if result:
        raise RuntimeError(f"{fn.__name__} failed ({result})")


def _rank(rank, device, pipe, case, kernel, rounds):
    acl = ctypes.CDLL("libascendcl.so")
    _checked(acl.aclInit, None)
    ctx = None
    selected = False
    try:
        _checked(acl.aclrtSetDevice, device)
        selected = True

        def agree(tag, local):
            pipe.send((tag, local))
            if not pipe.poll(45):
                raise TimeoutError(f"Peer did not reach {tag}")
            other_tag, other = pipe.recv()
            if other_tag != tag:
                raise RuntimeError(f"Rendezvous mismatch: {tag} != {other_tag}")
            return (other, local) if rank else (local, other)

        if rank == 0:
            root = dist.jetty_root_info()
            pipe.send(root)
        else:
            if not pipe.poll(45):
                raise TimeoutError("Peer did not publish HCCL root info")
            root = pipe.recv()
        dist.configure_hccl(rank=rank, world_size=2, root_info=root)
        ctx = dist.init(config=dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", rendezvous=agree))
        guard_before = dist.alloc_window((16,), "int32", ctx=ctx)
        flag = dist.alloc_signal((192,), ctx=ctx)
        inbox = dist.alloc_window((256,), "int32", ctx=ctx)
        guard_inbox = dist.alloc_window((16,), "int32", ctx=ctx)
        out = dist.alloc_window((8, 256), "int32", ctx=ctx)
        pull = dist.alloc_window((256,), "int32", ctx=ctx)
        guard_pull = dist.alloc_window((16,), "int32", ctx=ctx)
        src = dist.alloc_window((2, 256), "int32", ctx=ctx)
        windows = (flag, inbox, out, pull, src)
        guards = (guard_before, guard_inbox, guard_pull)
        for iteration in range(rounds):
            flag.copy_from(bytes(flag.nbytes))
            for w in (inbox, out, pull, *guards):
                w.copy_from(np.full(w.shape, CANARY, dtype=np.int32).tobytes())
            data = (moe_input if case == "moe" else protocol_input)(rank, iteration)
            src.copy_from(data.tobytes())
            dist.wait(dist.launch(kernel, *windows, ctx=ctx))
            actual = np.frombuffer(out.to_bytes(), dtype=np.int32).reshape(8, 256)
            received = np.frombuffer(pull.to_bytes(), dtype=np.int32)
            extra = ""
            if case == "moe":
                extra = f" remote_tokens={verify_moe(rank, iteration, actual, received)}"
            else:
                verify_protocol(rank, iteration, actual, received)
            for w in guards:
                np.testing.assert_array_equal(np.frombuffer(w.to_bytes(), dtype=np.int32), CANARY)
            flags = np.frombuffer(flag.to_bytes(), dtype=np.uint64)
            np.testing.assert_array_equal(flags[[0, 64, 128]], FINAL_EPOCH)
            agree("checked", iteration)
            print(f"{case}: rank={rank} device={device} round={iteration} PASS{extra}", flush=True)
        for w in (*windows, *guards):
            dist.close(w)
    finally:
        try:
            if ctx is not None:
                dist.finalize(ctx=ctx)
        finally:
            try:
                if selected:
                    _checked(acl.aclrtResetDevice, device)
            finally:
                _checked(acl.aclFinalize)
                pipe.close()


def run(devices, case="protocol", rounds=2):
    kernel = dist.compile_jetty(PROGRAMS[case], experimental=True)
    if kernel.windows != WINDOWS:
        raise RuntimeError(f"Unexpected compiled window ABI: {kernel.windows}")
    ctx = mp.get_context("spawn")
    pipes = ctx.Pipe()
    ranks = [ctx.Process(target=_rank, args=(r, devices[r], pipes[r], case, kernel, rounds)) for r in range(2)]
    running = set()
    deadline = time.monotonic() + 125
    try:
        for p in ranks:
            p.start()
            running.add(p)
        for end in pipes:
            end.close()
        while running:
            finished = wait([p.sentinel for p in running], max(0, deadline - time.monotonic()))
            if not finished:
                raise TimeoutError("Jetty ranks did not finish")
            for p in tuple(running):
                if p.sentinel in finished:
                    p.join()
                    running.remove(p)
                    if p.exitcode != 0:
                        raise RuntimeError(f"Jetty rank {ranks.index(p)} exited with {p.exitcode}")
    finally:
        for end in pipes:
            end.close()
        for p in running:
            if p.is_alive():
                p.terminate()
            p.join(3)
            if p.is_alive():
                p.kill()
                p.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, metavar=("DEV0", "DEV1"), required=True)
    parser.add_argument("--case", choices=PROGRAMS, default="protocol")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != 2 or args.rounds < 1:
        parser.error("select distinct nonnegative devices and a positive round count")
    run(args.devices, args.case, args.rounds)


if __name__ == "__main__":
    main()
