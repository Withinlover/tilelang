"""Run the existing mixed-layer EP2 fixture through dist.init/launch/wait."""

import argparse
import ctypes as C
import multiprocessing as mp
import os
import struct
import sys
from pathlib import Path
import traceback


def run(rank, peer, library, aibin, rounds):
    checkout = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(checkout))
    sys.meta_path = [
        finder for finder in sys.meta_path if not getattr(finder, "__module__", type(finder).__module__).startswith("_editable")
    ]
    from tilelang.ascend import distributed as dist

    if not Path(dist.__file__).resolve().is_relative_to(checkout):
        raise RuntimeError(f"Smoke test imported the wrong checkout: {dist.__file__}")

    acl = C.CDLL("libascendcl.so")
    native = C.CDLL(library)
    native.tl_jetty_root.argtypes = (C.c_void_p, C.c_size_t)
    native.tl_jetty_root.restype = C.c_int
    if acl.aclInit(None) or acl.aclrtSetDevice(rank):
        raise RuntimeError("ACL initialization failed")

    def agree(tag, value):
        peer.send((tag, value))
        if not peer.poll(45):
            raise TimeoutError(f"Host rendezvous {tag}")
        remote_tag, other = peer.recv()
        if remote_tag != tag:
            raise RuntimeError(f"Rendezvous tag mismatch: {tag}, {remote_tag}")
        return (value, other) if rank == 0 else (other, value)

    if rank == 0:
        root = C.create_string_buffer(4108)
        if native.tl_jetty_root(root, len(root)):
            raise RuntimeError("HcclGetRootInfo failed")
        peer.send(root.raw)
        root = root.raw
    else:
        if not peer.poll(60):
            raise TimeoutError("Root info exchange")
        root = peer.recv()

    dist.configure_hccl(rank=rank, world_size=2, root_info=root)
    ctx = dist.init(config=dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", library, agree))
    flag = dist.alloc_signal((192,), ctx=ctx)
    inbox = dist.alloc_window((256,), "int32", ctx=ctx)
    out = dist.alloc_window((8, 256), "int32", ctx=ctx)
    pull = dist.alloc_window((256,), "int32", ctx=ctx)
    src = dist.alloc_window((2, 256), "int32", ctx=ctx)
    windows = (flag, inbox, out, pull, src)
    kernel = dist.JettyKernel(aibin, tuple((w.shape, w.dtype) for w in windows))
    for i in range(rounds):
        local = (rank + 1) * 1000000 + i * 10000
        remote = (2 - rank) * 1000000 + i * 10000
        flag.copy_from(bytes(flag.nbytes))
        for window in (inbox, out, pull):
            window.copy_from(struct.pack("<i", -1777) * (window.nbytes // 4))
        src.copy_from(struct.pack("<512i", *(local + e * 1000 + j for e in range(2) for j in range(256))))
        work = dist.launch(kernel, *windows, ctx=ctx)
        dist.wait(work)
        dist.wait(work)
        raw = struct.unpack("<2048i", out.to_bytes())
        expected = [-1777] * 256
        expected += [remote + j for _ in range(3) for j in range(256)]
        expected += [remote + 1000 + j for _ in range(3) for j in range(256)]
        errors = sum(x != y for x, y in zip(raw[:1792], expected, strict=True))
        counts = struct.unpack("<192Q", flag.to_bytes())
        if errors or any(counts[j] != 4294967297 for j in (0, 64, 128)):
            raise RuntimeError(f"rank={rank} round={i} mismatches={errors}, flags={counts[0::64]}")
        agree("checked", i)
        print(f"rank={rank} round={i} payload/check/flags PASS", flush=True)

    for window in windows:
        dist.close(window)
    dist.finalize(ctx=ctx)
    try:
        dist.wait(work)
    except ValueError:
        pass
    else:
        raise AssertionError("A work from a closed context was accepted")
    print(f"rank={rank} finalize PASS", flush=True)
    if acl.aclrtResetDevice(rank) or acl.aclFinalize():
        raise RuntimeError("Test ACL teardown failed")


def child(*args):
    try:
        run(*args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        args[1].close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", required=True)
    p.add_argument("--aibin", required=True)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be positive")
    ctx = mp.get_context("spawn")
    pipes = ctx.Pipe()
    ranks = [ctx.Process(target=child, args=(rank, endpoint, args.library, args.aibin, args.rounds)) for rank, endpoint in enumerate(pipes)]
    for rank in ranks:
        rank.start()
    for endpoint in pipes:
        endpoint.close()
    for rank in ranks:
        rank.join(110)
    for rank in ranks:
        if rank.is_alive():
            rank.kill()
            rank.join()
    codes = [r.exitcode for r in ranks]
    print(f"parent={os.getpid()} exits={codes}", flush=True)
    return int(codes != [0, 0])


if __name__ == "__main__":
    raise SystemExit(main())
