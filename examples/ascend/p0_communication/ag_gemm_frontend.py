"""The design appendix AG+GEMM example, for TIR inspection only."""

import tilelang.ascend.language as T
from tilelang.ascend.language import distributed as TD


@T.prim_func
def ag_gemm_two_rank(
    A: T.Tensor((2048, 128), "float32"),
    W: T.Tensor((256, 128), "float32"),
    Inbox: T.Tensor((512, 128), "float32"),
    Ready: T.Tensor((2,), "uint64"),
    Ack: T.Tensor((2,), "uint64"),
    Out: T.Tensor((4096, 256), "float32"),
):
    with T.Kernel(1):
        rank = TD.rank()
        peer = 1 - rank
        a_l1 = T.alloc_l1((256, 128), "float32")
        w_l1 = T.alloc_l1((256, 128), "float32")
        acc = T.alloc_l0c((256, 256), "float32")
        T.set_hf32_mode(None)
        T.copy(W, w_l1)

        for k in T.serial(8):
            slot = k % 2
            generation = k // 2 + 1
            tile_row = k * 256
            slot_row = slot * 256
            if k >= 2:
                TD._legacy_wait_until(Ack[slot], value=generation - 1)
            req = TD._legacy_put_signal(
                A[tile_row : tile_row + 256, :],
                TD.remote(Inbox[slot_row : slot_row + 256, :], peer=peer),
                signal=TD.remote(Ready[slot], peer=peer),
            )

            # 本地输入保持只读。这一块的计算不依赖远端收件槽。
            T.copy(A[tile_row : tile_row + 256, :], a_l1)
            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Out[rank * 2048 + tile_row, 0])
            TD.wait(req)

            TD._legacy_wait_until(Ready[slot], value=generation)
            T.copy(Inbox[slot_row : slot_row + 256, :], a_l1)
            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
            T.copy(acc, Out[peer * 2048 + tile_row, 0])
            TD.wait(TD._legacy_signal(TD.remote(Ack[slot], peer=peer)))


if __name__ == "__main__":
    print(ag_gemm_two_rank.script())
