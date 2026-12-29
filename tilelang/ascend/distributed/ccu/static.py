"""Compile-time specialization and validation for standalone CCU programs."""

from math import prod
from tvm import arith, tirx


def _op(expr):
    return getattr(expr.op, "name", None) if isinstance(expr, tirx.Call) else None


def _int(expr):
    n = arith.Analyzer().simplify(expr)
    if not isinstance(n, tirx.IntImm):
        raise ValueError("offset must be static after rank specialization")
    return int(n)


def _span(region, buf):
    """Convert a single row or a slice of a row to an element offset and length."""
    if _op(region) != "tl.region":
        raise ValueError("expected a tensor region")
    load, _, *extents = region.args
    if not load.buffer.data.same_as(buf.data) or any(_int(n) != 1 for n in extents[:-1]):
        raise ValueError("only single-row X -> Y transfers are supported")
    offset = 0
    for index, size, extent in zip(load.indices, buf.shape, extents, strict=True):
        start, length = _int(index), _int(extent)
        if start < 0 or length <= 0 or start + length > int(size):
            raise ValueError("transfer outside tensor")
        offset = offset * int(size) + start
    return offset, length


def _shape(buffer):
    if str(buffer.dtype) != "float32":
        raise ValueError("CCU requires float32 tensors")
    dims = tuple(_int(d) for d in buffer.shape)
    if not dims or min(dims) < 1 or _int(buffer.elem_offset) != 0:
        raise ValueError("expected nonempty tensors with zero base offset")
    if buffer.strides and any(_int(s) != prod(dims[i + 1 :]) for i, s in enumerate(buffer.strides)):
        raise ValueError("CCU requires contiguous tensors")
    return dims


def _domain(values):
    domain = tuple(values)
    if any(type(i) is not int or not 0 <= i < 2**31 for i in domain) or len(set(domain)) != len(domain):
        raise ValueError("CCU choices must be distinct nonnegative int32 values")
    return domain


class _StaticBody:
    """Specialize rank-dependent branches and finite serial loops in either DSL."""

    def statements(self, stmt):
        if isinstance(stmt, tirx.SeqStmt):
            for child in stmt.seq:
                yield from self.statements(child)
        elif isinstance(stmt, tirx.IfThenElse):
            branch = stmt.then_case if _int(self.expand(stmt.condition)) else stmt.else_case
            if branch is not None:
                yield from self.statements(branch)
        elif isinstance(stmt, tirx.For) and stmt.kind in (tirx.ForKind.SERIAL, tirx.ForKind.UNROLLED):
            start = _int(stmt.min)
            for i in range(start, start + _int(stmt.extent)):
                yield from self.statements(tirx.stmt_functor.substitute(stmt.body, {stmt.loop_var: i}))
        elif isinstance(stmt, (tirx.Evaluate, tirx.Bind)):
            token = stmt.var if isinstance(stmt, tirx.Bind) else None
            call = self.expand(stmt.value)
            if token is not None and not (_op(call) or "").startswith("tl.distributed."):
                # Eager TileLang gives intermediate rank/index expressions a Bind.
                self.bindings[token] = arith.Analyzer().simplify(call)
                self.check_binding(self.bindings[token])
                return
            yield token, call
        else:
            raise ValueError(f"unsupported CCU control flow: {type(stmt).__name__}")

    def expand(self, expr):
        return tirx.stmt_functor.substitute(expr, self.bindings) if self.bindings else expr
