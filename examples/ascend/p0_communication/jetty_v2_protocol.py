"""Two-rank EP2 v2 litmus: queue batches, signals and both kinds of Read."""

import argparse
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source


@T.prim_func
def jetty_protocol(
    Src: T.Tensor((2, 256), "int32"),
    Inbox: T.Tensor((256,), "int32"),
    Pull: T.Tensor((256,), "int32"),
    Flag: T.Tensor((192,), "uint64"),
    Out: T.Tensor((8, 256), "int32"),
):
    with T.Kernel(1):
        peer = 1 - T.rank()
        q = T.queue(0, owner=0)
        ch = T.channel(peer, queue=q)
        for r in T.serial(2):
            epoch = T.Cast("uint64", r) * T.uint64(4294967296) + T.uint64(1)
            for i in T.serial(256):
                Out[3 * r, i] = Inbox[i]
            arm = T.signal(T.remote(Flag[0], peer=peer), epoch)
            T.wait(arm)
            T.wait_signal(Flag[0], epoch)
            w0 = T.enqueue_write(ch, Src[r, :128], T.remote(Inbox[:128], peer=peer))
            w1 = T.enqueue_write(ch, Src[r, 128:], T.remote(Inbox[128:], peer=peer))
            T.commit(q)
            ready = T.signal(T.remote(Flag[64], peer=peer), epoch, after=(w0, w1))
            T.wait(ready)
            T.wait_signal(Flag[64], epoch, acquire=Inbox)
            for i in T.serial(256):
                Out[3 * r + 1, i] = Inbox[i]
                Out[3 * r + 2, i] = T.call_extern("int32", "tl::read_gm_bypass_dcache", T.address_of(Inbox[i]))
            ack = T.signal(T.remote(Flag[128], peer=peer), epoch)
            T.wait(ack)
            T.wait_signal(Flag[128], epoch)

        get_work = T.get(T.remote(Src[1, :128], peer=peer), Pull[:128])
        T.wait(get_work)
        read_work = T.enqueue_read(ch, T.remote(Src[1, 128:], peer=peer), Pull[128:])
        T.commit(q)
        T.wait(read_work)
        T.acquire(Pull[128:])
        for i in T.serial(256):
            Out[6, i] = Pull[i]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jetty-include", type=Path)
    args = cli.parse_args()
    artifact = export_source(jetty_protocol, backend="jetty")
    assert artifact.device_params == ("Flag", "Inbox", "Out", "Pull", "Src")
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "jetty_protocol.asc").write_text(artifact.source)
    compile_device(
        artifact, path_target=args.output / "jetty_protocol.aibin",
        jetty_include=args.jetty_include, experimental_jetty=True,
    )
