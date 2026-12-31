"""Normalize one marked TIR block. Keep raw resource identities in TIR until emission."""

from dataclasses import dataclass
from math import prod

from tvm import tirx

from .static import _StaticBody, _int, _op
from ...language import ccu_raw

_PREFIX = "tl.distributed."
_TEAM = {
    "tl.ascend_team_get": "read",
    "tl.ascend_team_put": "write",
    "tl.ascend_team_flush": "commit",
    "tl.ascend_team_drain": "drain",
}
_TASKS = {
    "local_copy": "LocalCopy",
    "read": "Read",
    "write": "Write",
    "read_reduce": "ReadReduce",
    "local_reduce": "LocalReduce",
    "write_reduce": "WriteReduce",
}
_RAW = {*ccu_raw.__all__, "item", "assign", "end"}
_ACTIONS = {"wait", "wait_all", "signal", "wait_peer", "send_value", "recv_value", "barrier"}


@dataclass(frozen=True)
class Move:
    kind: str
    route: tuple[int, int]  # peer, lane. Local operations use (self, 0).
    src: tirx.Call
    dst: tirx.Call
    reduction: str | None = None
    commit: bool = True
    task: tirx.Var | None = None


@dataclass(frozen=True)
class Action:
    kind: str
    args: tuple = ()
    result: tirx.Var | None = None
    raw: bool = False


def scope(func):
    if not isinstance(func, tirx.PrimFunc):
        raise TypeError("compile_ccu expects a TileLang PrimFunc")
    if not func.attrs or not func.attrs.get("tl.ccu.program", 0):
        raise ValueError("compile_ccu requires T.CCU_kernel")
    mesh = func.attrs["tl.distributed.mesh_shape"]
    if len(mesh) != 1 or not 2 <= int(mesh[0]) <= 256:
        raise ValueError("invalid CCU mesh")
    body = func.body
    if isinstance(body, tirx.SBlockRealize) and body.block.name_hint == "root":
        if body.block.alloc_buffers:
            raise ValueError("unexpected allocation outside CCU_kernel")
        body = body.block.body
    if not isinstance(body, tirx.SBlockRealize) or body.block.name_hint != "ccu_program":
        raise ValueError("expected exactly one CCU_kernel and no other statements")
    block = body.block
    if block.init is not None or block.iter_vars or block.match_buffers or block.annotations or not _int(body.predicate):
        raise ValueError("unexpected block semantics in CCU_kernel")
    for buf in block.alloc_buffers:
        if not buf.scope().startswith("shared") or str(buf.dtype) != "uint8" or prod(map(_int, buf.shape)) != 512:
            raise ValueError("only channel scratch storage is allowed inside CCU_kernel")
    return int(mesh[0]), block


def _workspace(ptr, buffers):
    if _op(ptr) != "tl.access_ptr" or len(ptr.args) != 3:
        raise ValueError("expected CommRW workspace descriptor")
    load, extent, access = ptr.args
    if not isinstance(load, tirx.BufferLoad) or not any(load.buffer.data.same_as(b.data) for b in buffers):
        raise ValueError("CCU channel workspace must be local to the scope")
    if any(map(_int, load.indices)) or _int(extent) != 512 or _int(access) != 3:
        raise ValueError("invalid channel workspace access")


class Normalize(_StaticBody):
    def __init__(self, rank, world, block):
        self.rank, self.world, self.block = rank, world, block
        self.bindings = {}

    def check_binding(self, value):
        # Permit index arithmetic involving a received scalar, but never drop an opaque call.
        def validate(node):
            if isinstance(node, (tirx.Call, tirx.BufferLoad)):
                raise ValueError(f"unsupported expression in CCU binding: {node}")

        tirx.stmt_functor.post_order_visit(value, validate)

    def route(self, peer, lane=0):
        if _op(peer) == _PREFIX + "ccu_route":
            peer, lane = peer.args
        peer = _int(peer)
        lane = lane if type(lane) is int else _int(lane)
        if peer == self.rank or not 0 <= peer < self.world or not 0 <= lane < 32:
            raise ValueError(f"invalid CCU peer/lane {(peer, lane)} on rank {self.rank}")
        return peer, lane

    def public(self, name, args):
        ptr, lane, ref, *rest = args
        _workspace(ptr, self.block.alloc_buffers)
        if name in ("commit", "drain"):
            if rest:
                raise ValueError("invalid CCU channel control")
            return Action(name, self.route(ref, lane))
        local, commit = rest
        if _op(ref) != _PREFIX + "remote" or _int(commit) not in (0, 1):
            raise ValueError("invalid CCU remote region or commit flag")
        remote, peer = ref.args
        route = self.route(peer, lane)
        if name == "read":
            return Move("Read", route, remote, local, commit=bool(_int(commit)))
        return Move("Write", route, local, remote, commit=bool(_int(commit)))

    def explicit(self, name, args, task):
        src, dst, *params = args
        route = (self.rank, 0) if name.startswith("local_") else self.route(params.pop(0))
        op = params[0].value if params else None
        if name.endswith("_reduce") and op not in ("sum", "min", "max"):
            raise ValueError("unsupported CCU reduction")
        if task is None:
            raise ValueError("missing CCU Task binding")
        return Move(_TASKS[name], route, src, dst, op, task=task)

    def operation(self, token, call):
        name = _op(call)
        if name == "tl.tileop.ascend_copy":
            if len(call.args) != 2 or getattr(call, "annotations", None):
                raise ValueError("only plain T.copy is supported")
            return Move("LocalCopy", (self.rank, 0), *call.args)
        if name in _TEAM:
            return self.public(_TEAM[name], tuple(call.args))
        if not name or not name.startswith(_PREFIX):
            raise ValueError(f"unsupported statement in CCU_kernel: {call}")
        name = name[len(_PREFIX) :]
        args = tuple(call.args)
        if name.startswith("ccu_raw_") and name[8:] in _RAW:
            return Action(name[8:], args, token, raw=True)
        if name.startswith("ccu_"):
            name = name[4:]
            if name in _TASKS:
                return self.explicit(name, args, token)
            if name in _ACTIONS:
                if name in ("signal", "send_value", "wait_peer", "recv_value"):
                    args = (self.route(args[0]), args[1].value, *args[2:])
                return Action(name, args, token)
        raise ValueError(f"unsupported CCU operation {name}")

    def run(self, params):
        values = {_PREFIX + "rank": self.rank, _PREFIX + "world_size": self.world}

        def specialize(node):
            if _op(node) in values:
                return tirx.const(values[_op(node)], "int32")

        body = tirx.stmt_functor.ir_transform(self.block.body, None, specialize, ["tirx.Call"])
        if params:
            body = tirx.stmt_functor.substitute(body, params)
        return tuple(self.operation(token, call) for token, call in self.statements(body))
