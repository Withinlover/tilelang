"""Experimental MC2 device DSL. MC2 tasks are not AIV transfer Work."""

from dataclasses import dataclass

from tvm import arith, tirx
from tvm.script import tirx as _T

from ._communication import _call, _region, _unwrap
from tilelang.utils.language import to_tile_region

__all__ = ("mc2_all_gather", "mc2_commit", "mc2_wait")


@dataclass(frozen=True)
class _Mc2Work:
    token: tirx.Var


def mc2_all_gather(x, y, *, repeat=1):
    """Prepare one EP2 equal-size AllGather on two compact GM regions."""
    if type(repeat) is not int or repeat != 1:
        raise NotImplementedError("The MC2 AllGather prototype only supports repeat=1")
    src, dst = _region(x, signal=False), _region(y, signal=False)
    if src.buffer.same_as(dst.buffer):
        raise ValueError("MC2 AllGather requires disjoint input and output buffers")
    if src.buffer.dtype != dst.buffer.dtype:
        raise TypeError("MC2 AllGather requires matching dtypes")
    analyzer = arith.Analyzer()

    def count(region):
        size = tirx.const(1, "int64")
        for dim in region.region:
            size *= tirx.Cast("int64", dim.extent)
        size = analyzer.simplify(size)
        if not isinstance(size, tirx.IntImm) or size.value <= 0:
            raise ValueError("MC2 AllGather requires positive static region sizes")
        return size.value

    if count(dst) != 2 * count(src):
        raise ValueError("MC2 EP2 AllGather output must contain twice the input elements")
    call = _call("mc2_all_gather", "int32", to_tile_region(src, "r"), to_tile_region(dst, "w"))
    return _T.meta_var(_Mc2Work(_T.bind(call)))


def _request(work, op):
    work = _unwrap(work)
    if not isinstance(work, _Mc2Work):
        raise TypeError(f"T.{op} expects an MC2 Work")
    _T.evaluate(_call(op, "void", work.token))


def mc2_commit(work):
    """Notify the selected MC2 engine to run the prepared task."""
    _request(work, "mc2_commit")


def mc2_wait(work):
    """Wait for the selected MC2 engine, not a Jetty SQ or CQ."""
    _request(work, "mc2_wait")
