"""Exercise all explicit Jetty operations using the existing two-rank runner."""

import argparse
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD


@T.prim_func
def jetty_protocol(
    Src: T.Tensor((2, 256), "int32"),
    Inbox: T.Tensor((256,), "int32"),
    Pull: T.Tensor((256,), "int32"),
    Flag: T.Tensor((192,), "uint64"),
    Out: T.Tensor((8, 256), "int32"),
):
    with T.Kernel(1):
        peer = 1 - TD.rank()
        Out[7, 0] = 1
        for r in T.serial(2):
            epoch = T.Cast("uint64", r) * T.uint64(4294967296) + T.uint64(1)
            for i in T.serial(256):
                Out[3 * r, i] = Inbox[i]
            # Each receiver first reads the stale generation. The arm
            # handshake prevents either sender from publishing too early.
            arm = TD.jetty.enqueue_signal(TD.remote(Flag[0], peer=peer), epoch)
            TD.jetty.commit(arm)
            TD.jetty.wait(arm)
            Out[7, 0] = r * 10 + 2
            TD.jetty.poll(Flag[0], epoch)
            Out[7, 0] = r * 10 + 3
            wr0 = TD.jetty.enqueue_write(Src[r, 0:128], TD.remote(Inbox[0:128], peer=peer))
            wr1 = TD.jetty.enqueue_write(Src[r, 128:256], TD.remote(Inbox[128:256], peer=peer))
            TD.jetty.commit(wr0, wr1)
            TD.jetty.release(TD.remote(Flag[64], peer=peer), wr0, wr1)
            ready = TD.jetty.enqueue_signal(TD.remote(Flag[64], peer=peer), epoch)
            TD.jetty.commit(ready)
            TD.jetty.wait(ready)
            Out[7, 0] = r * 10 + 4
            TD.jetty.poll(Flag[64], epoch)
            TD.jetty.acquire(Inbox[0:128], Inbox[128:256])
            Out[7, 0] = r * 10 + 5
            for i in T.serial(256):
                Out[3 * r + 1, i] = Inbox[i]
                Out[3 * r + 2, i] = T.call_extern("int32", "tl::read_gm_bypass_dcache", T.address_of(Inbox[i]))
            ack = TD.jetty.enqueue_signal(TD.remote(Flag[128], peer=peer), epoch)
            TD.jetty.commit(ack)
            TD.jetty.wait(ack)
            Out[7, 0] = r * 10 + 6
            TD.jetty.poll(Flag[128], epoch)
            Out[7, 0] = r * 10 + 7
        read0 = TD.jetty.enqueue_read(TD.remote(Src[1, 0:128], peer=peer), Pull[0:128])
        read1 = TD.jetty.enqueue_read(TD.remote(Src[1, 128:256], peer=peer), Pull[128:256])
        TD.jetty.commit(read0, read1)
        TD.jetty.wait(read1)
        TD.jetty.acquire(Pull[0:128], Pull[128:256])
        Out[7, 0] = 90
        for i in T.serial(256):
            Out[6, i] = Pull[i]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    art = export_source(jetty_protocol, backend="jetty")
    assert art.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "jetty_protocol.asc").write_text(art.source)
    if args.compile:
        compile_device(art, path_target=args.output / "jetty_protocol.aibin", experimental_jetty=True)
    print(art.symbol, art.device_params)


if __name__ == "__main__":
    main()
