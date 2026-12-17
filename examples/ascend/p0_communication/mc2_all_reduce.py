"""Two-rank MC2 AllReduce overlapped with a local scalar epilogue (Ascend950)."""

from tilelang.ascend import language as T

RANKS = 2
N = 1024  # float32 elements per rank
BLOCKS = 28  # local AIV blocks: block 0 drives MC2, every block owns a slice of the epilogue


def make_mc2_all_reduce(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")

    @T.prim_func
    def mc2_all_reduce(
        Partial: T.Tensor((n,), "float32"),
        Reduced: T.Tensor((n,), "float32"),
        Bias: T.Tensor((n,), "float32"),
        Out: T.Tensor((n,), "float32"),
    ):
        # One initiating core per rank runs prepare, commit and wait. The kernel
        # mixes no UB_MEM or UB_CTP statements with the MC2 task, and the P0
        # exporter reserves UB, so the epilogue is scalar GM code.
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            # Prepare: element-wise sum. Each rank keeps a full copy in Reduced.
            work = T.mc2_all_reduce(Partial, Reduced, op="sum")
            T.mc2_commit(work)

            # Overlap: Partial is only read here, and the output of the task
            # must not be touched before the wait.
            for step in T.serial((n + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < n:
                    Out[i] = Partial[i] + Bias[i]

            # The initiating core waits; every block may consume Reduced now.
            T.mc2_wait(work)

            for step in T.serial((n + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < n:
                    Out[i] = Out[i] + Reduced[i]

    if n == N:
        return mc2_all_reduce
    return mc2_all_reduce.with_attr("global_symbol", f"mc2_all_reduce_{n}")
