"""Explicit, device-independent Ascend CCU lowering and host callback generation."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .ir import Normalize, scope
from .schedule import Transfer, schedule
from .static import _domain, _shape


@dataclass(frozen=True)
class Program:
    tir: object
    ir: tuple
    lowered: tuple
    shapes: tuple
    choices: tuple
    layout: tuple
    source: str
    key: str
    raw_args: int

    @property
    def world_size(self):
        return len(self.layout)


def _buffer(rank, tensor):
    return f"b{rank}_{tensor}"


def _address(span, local):
    kind = "LocalAddr" if local else "RemoteAddr"
    return f"At<ccu::{kind}>({_buffer(span.rank, span.tensor)}, {span.offset})"


def _move(op, rank):
    args = [] if op.route[0] == rank else [f"args.channels[{op.route[0]}]"]
    args += [_address(op.dst, op.dst.rank == rank), _address(op.src, op.src.rank == rank)]
    args.append(f"Bytes({op.length_var})" if op.length_var else f"Scalar({op.src.size})")
    if op.reduction:
        args.extend(["HCCL_DATA_TYPE_FP32", "HCCL_REDUCE_" + op.reduction.upper()])
    args.extend(["finished", str(op.bit)])
    return f"CHECK_CCU(ccu::{op.kind}({', '.join(args)}));"


def _emit(op, rank):
    if isinstance(op, Transfer):
        return _move(op, rank)
    if op.kind == "Fence":
        return f"Fence(args, {op.args[0]});"
    if op.kind == "EventWait":
        return f"CHECK_CCU(ccu::EventWait(finished, {op.args[0]}));"
    peer, value, *extra = op.args
    ch = f"args.channels[{peer}]"
    if op.kind == "recv_value":
        # Assign from an lvalue. The SDK move assignment would alias the channel slot.
        return f"auto slot_{value} = ccu::GetResByChannel<ccu::Variable>({ch}, 0);\nccu::Variable {value};\n{value} = slot_{value};"
    if op.kind == "send_value":
        return f"CHECK_CCU(ccu::WriteVariableWithNotify({ch}, Scalar({extra[0]}), 0, 0, {value}));"
    name = "NotifyRecord" if op.kind == "signal" else op.kind
    return f"CHECK_CCU(ccu::{name}({ch}, 0, {value}));"


def _semantic(lowered, rank, choices):
    used = sorted({(s.rank, s.tensor) for plans in lowered for op in plans[rank] if isinstance(op, Transfer) for s in (op.src, op.dst)})
    lines = ["ccu::Event finished;"]
    layout = list(used)
    if choices:
        layout.append("choice")
        lines.extend(["ccu::Variable choice;", f"CHECK_CCU(ccu::LoadArg(choice, {len(used) * 2}));"])
    for i, plans in enumerate(lowered):
        if choices:
            lines.append(f"CCU_IF(choice == {choices[i]}) {{")
        lines.extend(_emit(op, rank) for op in plans[rank])
        if choices:
            lines.append("}")
    return tuple(layout), lines


def _source(layouts, bodies):
    lines = [
        Path(__file__).with_name("kernel.hpp").read_text(),
        "static void Program(CcuKernelArg opaque) {",
        "auto &args = *static_cast<Args *>(opaque);",
        "try {",
        "Fence(args, 1);",
    ]
    for rank, (layout, body) in enumerate(zip(layouts, bodies, strict=True)):
        lines.append(f"if (args.rank == {rank}) {{")
        for i, entry in enumerate(layout):
            if isinstance(entry, tuple):
                lines.append(f"Buffer {_buffer(*entry)}({2 * i});")
        lines.extend(body)
        lines.append("}")
    lines.extend(
        [
            "Fence(args, 2);",
            "} catch (const std::exception &e) {",
            'std::snprintf(args.error, sizeof(args.error), "%s", e.what());',
            "}",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def _lower(func, ir, choices, world):
    raw = {getattr(op, "raw", False) for plans in ir for rank in plans for op in rank}
    if not raw or len(raw) != 1:
        raise ValueError("expected a nonempty CCU program without mixing raw and managed operations")
    if True in raw:
        if choices:
            raise ValueError("raw CCU uses LoadArg instead of choices")
        from .raw import lower_raw

        return lower_raw(func, ir[0])
    buffers = tuple(func.buffer_map[p] for p in func.params[:2])
    lowered = tuple(schedule(plans, buffers) for plans in ir)
    results = [_semantic(lowered, rank, choices) for rank in range(world)]
    layouts, bodies = zip(*results, strict=True)
    return lowered, layouts, bodies, 0


def compile_ccu(prim_func, *, choices=()):
    """Compile X, Y and optionally a bounded, shared int32 launch parameter."""
    world, block = scope(prim_func)
    choices = _domain(choices)
    params = prim_func.params
    if len(params) != 2 + bool(choices) or any(p not in prim_func.buffer_map for p in params[:2]):
        raise ValueError("expected X, Y and an optional int32 with explicit choices")
    if choices and str(params[2].dtype) != "int32":
        raise TypeError("CCU choices require int32")
    shapes = tuple(_shape(prim_func.buffer_map[p]) for p in params[:2])
    ir = []
    for value in choices or (None,):
        bound = {params[2]: value} if choices else {}
        ir.append(tuple(Normalize(r, world, block).run(bound) for r in range(world)))
    lowered, layout, bodies, raw_args = _lower(prim_func, ir, choices, world)
    source = _source(layout, bodies)
    signature = repr((shapes, layout, choices, raw_args))
    key = sha256((source + signature).encode()).hexdigest()
    return Program(prim_func, tuple(ir), lowered, shapes, choices, layout, source, key, raw_args)
