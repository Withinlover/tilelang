"""Pull AG+GEMM example, for TIR inspection only."""

import tilelang.ascend.language as T


@T.prim_func
def ag_gemm_two_rank(
    A: T.Tensor((2048, 128), "float32"),
    W: T.Tensor((256, 128), "float32"),
    Inbox: T.Tensor((512, 128), "float32"),
    Out: T.Tensor((4096, 256), "float32"),
):
    with T.Kernel(1):
        rank = T.rank()
        peer = 1 - rank
        a_l1 = T.alloc_l1((256, 128), "float32")
        w_l1 = T.alloc_l1((256, 128), "float32")
        acc = T.alloc_l0c((256, 256), "float32")
        T.set_hf32_mode(None)
        T.copy(W, w_l1)

        for k in T.serial(8):
            slot = k % 2
            tile_row = k * 256
            slot_row = slot * 256
            req = T.get(
                T.remote(A[tile_row : tile_row + 256, :], peer=peer),
                Inbox[slot_row : slot_row + 256, :],
            )

            # 本地输入保持只读。这一块的计算不依赖远端收件槽。
            T.copy(A[tile_row : tile_row + 256, :], a_l1)
            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Out[rank * 2048 + tile_row, 0])
            T.wait(req)

            T.copy(Inbox[slot_row : slot_row + 256, :], a_l1)
            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Out[peer * 2048 + tile_row, 0])


if __name__ == "__main__":
    print(ag_gemm_two_rank.script())
