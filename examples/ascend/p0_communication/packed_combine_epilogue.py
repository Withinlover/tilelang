"""Local epilogue for two returned expert-parallel packets, with separate BF16 features and FP32 weights."""

from math import gcd

from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


def packed_combine(rows, hidden, *, stage="fused"):
    """Make the fused kernel, or one stage of a matched two-kernel reference.

    Each int32 packet row holds hidden BF16 values followed by eight words.
    Slots 0 and 1 of that trailer each have at most one owner across the two
    packets. The other contributor supplies all-zero bits in that slot.
    Outputs are contiguous. Pass BF16 and FP32 outputs through int32 views.
    """
    if rows < 1 or not 64 <= hidden <= 8192 or hidden % 64:
        raise ValueError("expected positive rows and hidden in [64, 8192] divisible by 64")
    if stage not in ("fused", "reduce", "unpack"):
        raise ValueError(f"unknown epilogue stage {stage}")
    words = hidden // 2
    stride = words + 8
    vectors = hidden // 64
    # Bound each vector function to avoid spilling its live registers on wide rows.
    per_call = vectors if vectors <= 32 else gcd(vectors, 8)
    groups, tail = divmod(rows, 4)
    blocks = min(8, groups + bool(tail))

    @T.macro
    def reduce_row(a, b, result):
        af = T.Tensor((2 * stride,), "bfloat16", a.data)
        bf = T.Tensor((2 * stride,), "bfloat16", b.data)
        zf = T.Tensor((2 * stride,), "bfloat16", result.data)
        for chunk in T.serial(vectors // per_call):
            with T.SimdVF():
                for j in T.unroll(per_call):
                    offset = (chunk * per_call + j) * 64
                    x = S.vcvt(S.vld(af[offset], dist="UNPK_B16"), "float32", part=0)
                    y = S.vcvt(S.vld(bf[offset], dist="UNPK_B16"), "float32", part=0)
                    z = S.vcvt(S.vadd(x, y), "bfloat16", part=0, round="ROUND_R", sat=False)
                    S.vsts(zf[offset], z, dist="PK_B32")
        for slot in T.unroll(2):
            result[words + slot] = a[words + slot] | b[words + slot]

    @T.macro
    def load_row(left, right, row, a, b, result):
        if stage == "unpack":
            T.copy(left[row, :], result)
        else:
            T.copy(left[row, :], a)
            T.copy(right[row, :], b)
            T.ascend_pipe_barrier("PIPE_ALL")
            reduce_row(a, b, result)
        T.ascend_pipe_barrier("PIPE_ALL")

    @T.macro
    def write_group(left, right, features, weights, base, count):
        a = T.alloc_shared((stride,), "int32")
        b = T.alloc_shared((stride,), "int32")
        result = T.alloc_shared((stride,), "int32")
        score = T.alloc_shared((4, 2), "int32")
        for lane in T.serial(count):
            row = base + lane
            load_row(left, right, row, a, b, result)
            T.copy(result[:words], features[row, :])
            for slot in T.unroll(2):
                score[lane, slot] = result[words + slot]
            T.ascend_pipe_barrier("PIPE_ALL")
        if count == 4:
            T.copy(score, weights[base : base + 4, :])
        else:
            # A final partial group owns its cache line. Only touch valid words.
            for lane in T.serial(count):
                for slot in T.unroll(2):
                    weights[base + lane, slot] = score[lane, slot]
        T.ascend_pipe_barrier("PIPE_ALL")

    @T.macro
    def write_outputs(left, right, features, weights, block):
        if groups:
            for i in T.serial(T.ceildiv(groups, blocks)):
                g = i * blocks + block
                if g < groups:
                    write_group(left, right, features, weights, g * 4, 4)
        if tail:  # noqa: SIM102 - omit the tail block at specialization time
            if block == groups % blocks:
                write_group(left, right, features, weights, groups * 4, tail)

    @T.prim_func
    def fused(
        Left: T.Tensor((rows, stride), "int32"),
        Right: T.Tensor((rows, stride), "int32"),
        Features: T.Tensor((rows, words), "int32"),
        Weights: T.Tensor((rows, 2), "int32"),
    ):
        with T.Kernel(blocks) as block:
            write_outputs(Left, Right, Features, Weights, block)

    @T.prim_func
    def reduce(
        Left: T.Tensor((rows, stride), "int32"), Right: T.Tensor((rows, stride), "int32"), Packet: T.Tensor((rows, stride), "int32")
    ):
        with T.Kernel(blocks) as block:
            a = T.alloc_shared((stride,), "int32")
            b = T.alloc_shared((stride,), "int32")
            result = T.alloc_shared((stride,), "int32")
            for i in T.serial(T.ceildiv(rows, blocks)):
                row = i * blocks + block
                if row < rows:
                    load_row(Left, Right, row, a, b, result)
                    for j in T.unroll(6):
                        result[words + 2 + j] = 0
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(result, Packet[row, :])
                    T.ascend_pipe_barrier("PIPE_ALL")

    @T.prim_func
    def unpack(
        Packet: T.Tensor((rows, stride), "int32"), Features: T.Tensor((rows, words), "int32"), Weights: T.Tensor((rows, 2), "int32")
    ):
        with T.Kernel(blocks) as block:
            write_outputs(Packet, Packet, Features, Weights, block)

    return {"fused": fused, "reduce": reduce, "unpack": unpack}[stage]
