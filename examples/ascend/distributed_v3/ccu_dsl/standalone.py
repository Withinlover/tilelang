"""Host-launched CCU programs. No device consumer or compute kernel."""

import numpy as np
from tilelang.ascend import language as T
from tilelang.ascend.distributed import CcuGroup, compile_ccu


def make_ring(world, *, elements=1024):
    half = elements // 2

    @T.prim_func
    def ring(X: T.Tensor((elements,), "float32"), Y: T.Tensor((elements,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            peer = (rank + 1) % world
            ch = T.channel(peer, protocol="ub_ctp")
            T.write(ch, X[:half], T.remote(Y[:half], peer=peer))
            T.write(ch, X[half:], T.remote(Y[half:], peer=peer))
            T.drain(ch)

    return ring


def reductions(world, op="sum", *, elements=64):
    @T.prim_func
    def kernel(X: T.Tensor((elements,), "float32"), Y: T.Tensor((2, elements), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            peer = (rank + 1) % world
            ch = T.channel(peer, protocol="ub_ctp")
            T.read(ch, T.remote(X, peer=peer), Y[0, :])
            T.drain(ch)
            T.copy(X, Y[1, :])
            update = T.ccu.local_reduce(X, Y[0, :], op=op)
            T.ccu.wait(update)
            T.ccu.barrier()
            push = T.ccu.write_reduce(ch, X, T.remote(Y[1, :], peer=peer), op=op)
            T.ccu.wait(push)

    return kernel


def all_gather(world, *, elements=64):
    split = elements // 4

    @T.prim_func
    def gather(X: T.Tensor((elements,), "float32"), Y: T.Tensor((world, elements), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            T.copy(X, Y[rank, :])
            for step in T.serial(1, world):
                peer = (rank + step) % T.world_size()
                ch = T.channel(peer, protocol="ub_ctp")
                T.write(ch, X[split:], T.remote(Y[rank, split:], peer=peer), commit=False)
                T.write(ch, X[:split], T.remote(Y[rank, :split], peer=peer), commit=False)
                T.commit(ch)
                T.drain(ch)

    return gather


def all_reduce(world, op="sum", *, elements=64):
    @T.prim_func
    def reduce(X: T.Tensor((elements,), "float32"), Y: T.Tensor((elements,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            first = T.ccu.local_copy(X, Y)
            T.ccu.wait(first)
            for step in T.serial(1, world):
                peer = (rank + step) % world
                ch = T.channel(peer, protocol="ub_ctp")
                task = T.ccu.read_reduce(ch, T.remote(X, peer=peer), Y, op=op)
                T.ccu.wait(task)

    return reduce


def exchange(world, *, elements=64):
    quarter, half, end = elements // 4, elements // 2, 3 * elements // 4

    @T.prim_func
    def kernel(X: T.Tensor((elements,), "float32"), Y: T.Tensor((3, elements), "float32"), count: T.int32):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            right = (rank + 1) % world
            prev = T.channel(left, protocol="ub_ctp")
            nxt = T.channel(right, protocol="ub_ctp", lane=1)
            notify = T.channel(right, protocol="ub_ctp")
            T.ccu.send_value(notify, "count", count)
            n = T.ccu.recv_value(prev, "count")
            pull = T.ccu.read(prev, T.remote(X[:n], peer=left), Y[0, :n])
            T.write(nxt, X[half:], T.remote(Y[1, quarter:end], peer=right), commit=False)
            T.commit(nxt)
            T.read(prev, T.remote(X[quarter:half], peer=left), Y[2, :quarter])
            T.ccu.wait(pull)
            T.drain(nxt)
            T.drain(prev)
            T.ccu.signal(notify, "done")
            T.ccu.wait_peer(prev, "done")

    return kernel


def run(world):
    program = compile_ccu(make_ring(world))
    inputs = np.arange(world * 1024, dtype=np.float32).reshape(world, 1024)

    def worker(ctx):
        registered = ctx.register_program(program)
        previous = []
        for values in (inputs, -inputs - 7):
            x = ctx.tensor(values[ctx.rank])
            y = ctx.tensor(np.full(1024, -1, dtype=np.float32))
            assert ctx.register_program(program) is registered
            assert all(old.data_ptr() != y.data_ptr() for old, _ in previous)
            ctx.launch(registered, x, y)
            ctx.synchronize()
            previous.append((y, values[(ctx.rank - 1) % world]))
            for out, expected in previous:
                np.testing.assert_array_equal(out.numpy(), expected)
        assert ctx.registration_count == 1 and ctx.launch_count == 2
        return ctx.rank, ctx.registration_count, ctx.launch_count

    for rank, registrations, launches in CcuGroup(world).run(worker):
        print(f"rank={rank} COMM_ENGINE_CCU registrations={registrations} HcommCcuKernelLaunch={launches} ring PASS")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=int, default=2)
    run(parser.parse_args().world)
