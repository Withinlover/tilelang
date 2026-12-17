"""MC2 collective tasks have independent preparation, submission and completion."""

from dataclasses import dataclass
from math import prod

from tvm import arith, tirx
from tvm.script import tirx as _T

from ._communication import _call, _integer, _region, _unwrap
from tilelang.utils.language import to_tile_region

__all__ = (
    "mc2_all_gather",
    "mc2_all_reduce",
    "mc2_reduce_scatter",
    "mc2_all_to_all",
    "mc2_all_to_all_varlen",
    "mc2_all_to_all_v_write",
    "mc2_commit",
    "mc2_wait",
)


@dataclass(frozen=True)
class _Mc2Work:
    token: tirx.Var
    auto_commit: bool


def _prepare(name, x, y, repeat, *args):
    if type(repeat) is not int or not 1 <= repeat <= 255:
        raise ValueError("MC2 repeat must be a static integer in 1..255")
    src, dst = _region(x, signal=False), _region(y, signal=False)
    if src.buffer.data.same_as(dst.buffer.data):
        raise ValueError("MC2 requires disjoint input and output buffers")
    if src.buffer.dtype != dst.buffer.dtype:
        raise TypeError("MC2 requires matching dtypes")
    call = _call(name, "int32", to_tile_region(src, "r"), to_tile_region(dst, "w"), *args, tirx.const(repeat, "int32"))
    return _T.meta_var(_Mc2Work(_T.bind(call), False))


def _reduce(op):
    ops = ("sum", "prod", "max", "min")
    if op not in ops:
        raise ValueError("MC2 reduction must be sum, prod, max or min")
    return tirx.const(ops.index(op), "int32")


def _table(value):
    region = _region(value, signal=False, table=True)
    if len(region.region) != 1:
        raise ValueError("Expected a one-dimensional uint64 table")
    return to_tile_region(region, "r")


def _element_count(region):
    size = arith.Analyzer().simplify(prod(tirx.Cast("int64", axis.extent) for axis in region.region))
    if not isinstance(size, tirx.IntImm) or size.value <= 0:
        raise ValueError("MC2 requires a positive static element count")
    return size.value


def _layout(src, dst, ranks, send_count, stride_count, repeat):
    capacity = _element_count(src)
    output = _element_count(dst)
    rounds = _integer(repeat, "uint64", "repeat", 1, 255)
    stride = _integer(stride_count, "uint64", "stride_count", 0, 2**64 - 1)
    if send_count is None:
        if not isinstance(rounds, tirx.IntImm) or capacity % rounds.value:
            raise ValueError("Specify send_count when repeat is dynamic or does not divide the input")
        send_count = capacity // rounds.value
    count = _integer(send_count, "uint64", "send_count", 1, 2**64 - 1)

    # Device CheckLayout also checks runtime scalars before narrowing repeat.
    if isinstance(count, tirx.IntImm) and isinstance(rounds, tirx.IntImm):
        sent = count.value * rounds.value
        if sent > capacity:
            raise ValueError("MC2 AllGather input must hold send_count * repeat elements")
        if isinstance(stride, tirx.IntImm):
            pitch = stride.value or sent
            if pitch < sent:
                raise ValueError("MC2 AllGather stride_count would overlap adjacent rank outputs")
            if output < (ranks - 1) * pitch + sent:
                raise ValueError("MC2 AllGather output is too small for the rank stride and all repeats")
    return count, stride, rounds


def mc2_all_gather(x, y, *, world_size=2, send_count=None, stride_count=0, repeat=1, commit=False):
    """Collect each rank's contiguous contributions in rank-major order.

    Each rank sends send_count elements per round (default: input size / repeat).
    stride_count is the output pitch between ranks in elements, or 0 for packed
    slots. Supply send_count for a runtime repeat. For each round, commit the
    request unless commit=True, then wait in request order before reading y.
    """
    if type(world_size) is not int or not 2 <= world_size <= 0xFFFFFFFF:
        raise ValueError("MC2 AllGather requires a static world_size >= 2")
    if type(commit) is not bool:
        raise TypeError("MC2 AllGather commit must be a compile-time bool")
    src, dst = _region(x, signal=False), _region(y, signal=False)
    if src.buffer.dtype != dst.buffer.dtype:
        raise TypeError("MC2 AllGather requires matching dtypes")
    if src.buffer.data.same_as(dst.buffer.data):
        raise ValueError("MC2 AllGather requires separate input and output buffers")

    count, stride, rounds = _layout(src, dst, world_size, send_count, stride_count, repeat)
    call = _call(
        "mc2_all_gather",
        "int32",
        to_tile_region(src, "r"),
        to_tile_region(dst, "w"),
        tirx.const(world_size, "uint32"),
        count,
        stride,
        rounds,
        tirx.const(commit, "bool"),
    )
    return _T.meta_var(_Mc2Work(_T.bind(call), commit))


def mc2_all_reduce(x, y, *, op, repeat=1):
    """Reduce equally sized inputs and return the full result on each rank."""
    return _prepare("mc2_all_reduce", x, y, repeat, _reduce(op))


def mc2_reduce_scatter(x, y, *, op, repeat=1):
    """Reduce rank-major shards and return the local shard."""
    return _prepare("mc2_reduce_scatter", x, y, repeat, _reduce(op))


def mc2_all_to_all(x, y, *, count, repeat=1):
    """Exchange count elements with every peer, including self, per repetition."""
    if type(count) is not int or not 1 <= count < 2**63:
        raise ValueError("MC2 count must be a positive static integer")
    return _prepare("mc2_all_to_all", x, y, repeat, tirx.const(count, "int64"))


def mc2_all_to_all_varlen(x, y, *, send_counts, send_displs, recv_counts, recv_displs, repeat=1):
    """Exchange variable-sized slices. Counts and displacements are in elements."""
    tables = tuple(_table(t) for t in (send_counts, send_displs, recv_counts, recv_displs))
    return _prepare("mc2_all_to_all_varlen", x, y, repeat, *tables)


def mc2_all_to_all_v_write(x, *, send_offsets, send_sizes, remote_win_offset, local_data_size):
    """Write byte slices into the MC2 group's bound receive window."""
    call = _call(
        "mc2_all_to_all_v_write",
        "int32",
        to_tile_region(_region(x, signal=False), "r"),
        _table(send_offsets),
        _table(send_sizes),
        _integer(remote_win_offset, "uint64", "remote_win_offset", 0, 2**64 - 1),
        _integer(local_data_size, "uint64", "local_data_size", 0, 2**64 - 1),
    )
    return _T.meta_var(_Mc2Work(_T.bind(call), False))


def _request(work, op):
    work = _unwrap(work)
    if not isinstance(work, _Mc2Work):
        raise TypeError(f"T.{op} expects an MC2 Work")
    if op == "mc2_commit" and work.auto_commit:
        raise ValueError("MC2 request was already committed by AllGather")
    _T.evaluate(_call(op, "void", work.token))


def mc2_commit(work):
    """Release one round of a request prepared with commit=False."""
    _request(work, "mc2_commit")


def mc2_wait(work):
    """Wait for one committed round in request order."""
    _request(work, "mc2_wait")
