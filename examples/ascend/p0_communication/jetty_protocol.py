"""Export the two-rank, one-AIV Jetty protocol experiment."""

import argparse
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD


def make_jetty_protocol(*, batch_writes=False, mixed_layers=False):
    if batch_writes and mixed_layers:
        raise ValueError("Choose either explicit batch writes or the mixed-layer protocol")
    write = TD.jetty.enqueue_write if batch_writes else TD.put
    commit = TD.jetty.commit if batch_writes else lambda *_: None
    write_second = TD.hcomm.write if mixed_layers else write

    @T.macro
    def explicit_pull(Src, Pull, peer):
        rd = TD.jetty.enqueue_read(TD.remote(Src[1, :], peer=peer), Pull)
        TD.jetty.commit(rd)
        TD.jetty.wait(rd)
        TD.jetty.acquire(Pull)

    @T.macro
    def automatic_pull(Src, Pull, peer):
        rd = TD.get(TD.remote(Src[1, :], peer=peer), Pull)
        TD.wait(rd)

    pull = explicit_pull if mixed_layers else automatic_pull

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
            ch = TD.hcomm.channel(peer)
            Out[7, 0] = 1
            for r in T.serial(2):
                epoch = T.Cast("uint64", r) * T.uint64(4294967296) + T.uint64(1)
                for i in T.serial(256):
                    Out[3 * r, i] = Inbox[i]
                # Each receiver first reads the stale generation. The arm
                # handshake prevents either sender from publishing too early.
                arm = TD.signal(TD.remote(Flag[0], peer=peer), epoch)
                TD.wait(arm)
                Out[7, 0] = r * 10 + 2
                TD.wait_signal(Flag[0], epoch)
                Out[7, 0] = r * 10 + 3
                wr0 = write(Src[r, 0:128], TD.remote(Inbox[0:128], peer=peer))
                wr1 = write_second(Src[r, 128:256], TD.hcomm.remote(Inbox[128:256], channel=ch))
                commit(wr0, wr1)
                ready = TD.signal(TD.remote(Flag[64], peer=peer), epoch, after=(wr0, wr1))
                TD.wait(ready)
                Out[7, 0] = r * 10 + 4
                TD.wait_signal(Flag[64], epoch, acquire=(Inbox[0:128], Inbox[128:256]))
                Out[7, 0] = r * 10 + 5
                for i in T.serial(256):
                    Out[3 * r + 1, i] = Inbox[i]
                    Out[3 * r + 2, i] = T.call_extern("int32", "tl::read_gm_bypass_dcache", T.address_of(Inbox[i]))
                ack = TD.signal(TD.remote(Flag[128], peer=peer), epoch)
                TD.wait(ack)
                Out[7, 0] = r * 10 + 6
                TD.wait_signal(Flag[128], epoch)
                Out[7, 0] = r * 10 + 7
            pull(Src, Pull, peer)
            Out[7, 0] = 90
            for i in T.serial(256):
                Out[6, i] = Pull[i]

    return jetty_protocol


jetty_protocol = make_jetty_protocol()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compile", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--batch-writes", action="store_true")
    modes.add_argument("--mixed-layers", action="store_true")
    args = parser.parse_args()
    art = export_source(make_jetty_protocol(batch_writes=args.batch_writes, mixed_layers=args.mixed_layers), backend="jetty")
    assert art.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "jetty_protocol.asc").write_text(art.source)
    if args.compile:
        compile_device(art, path_target=args.output / "jetty_protocol.aibin", experimental_jetty=True)
    print(art.symbol, art.device_params)


if __name__ == "__main__":
    main()
