"""Lower native CCU resource bindings, calls and scopes at registration time."""

import re
from collections import defaultdict
from dataclasses import dataclass

from tvm import tirx

from .compiler import _buffer
from .static import _int, _op, _span

_MOVES = {"LocalCopy", "LocalReduce", "Read", "Write", "ReadReduce", "WriteReduce"}
_CONDITIONS = {tirx.EQ: "==", tirx.NE: "!="}


def _number(expr, low=0, high=65535):
    n = _int(expr)
    if not low <= n <= high:
        raise ValueError(f"expected CCU integer in [{low}, {high}], got {n}")
    return n


def _literal(expr, choices):
    if not isinstance(expr, tirx.StringImm) or expr.value not in choices:
        raise ValueError(f"expected one of {choices}")
    return expr.value


@dataclass(frozen=True)
class _Resource:
    name: str
    kind: str
    capacity: int = 0  # GM bytes, array elements or function arity
    writable: bool = True
    peer: int | None = None


class RawRank:
    def __init__(self, func, rank, world):
        self.x, self.y = (func.buffer_map[p] for p in func.params)
        self.rank, self.world = rank, world
        self.resources = {}
        self.lines = []
        self.scopes = []
        self.last_closed = None
        self.slots = set()
        self.uninitialized = set()

        self.buffers = set()
        self.events = defaultdict(int)
        self.aliases = {}
        self.messages = []
        self.load_args = []

    def add(self, line):
        self.lines.append("    " * (1 + len(self.scopes)) + line)

    def check(self, fn, *args):
        if fn == "LoadArg":
            self.load_args.append((len(self.lines), *args))
            self.add("")
        else:
            self.add(f"CHECK_CCU(ccu::{fn}({', '.join(map(str, args))}));")

    def get(self, token, *kinds):
        resource = self.resources.get(token) if isinstance(token, tirx.Var) else None
        if not resource or (kinds and resource.kind not in kinds):
            raise ValueError(f"expected a scoped CCU resource of type {kinds}, got {resource}")
        return resource

    def peer(self, expr):
        peer = _number(expr, 0, self.world - 1)
        if peer == self.rank:
            raise ValueError("CCU channel requires a different peer")
        return peer

    def region(self, expr):
        if _op(expr) != "tl.region":
            raise ValueError("expected X or Y region")
        is_x = expr.args[0].buffer.data.same_as(self.x.data)
        offset, size = _span(expr, self.x if is_x else self.y)
        return ("input" if is_x else "output"), offset, 4 * size

    def buffer(self, base, peer):
        key = (peer, int(base == "output"))
        self.buffers.add(key)
        return _buffer(*key)

    def address(self, name, kind, region, peer=None):
        if kind == "LocalAddr" and isinstance(region, tirx.Var):
            addr = self.get(region, "Address")
            buf = self.buffer("output" if addr.writable else "input", self.rank)
            self.add(f"ccu::LocalAddr {name};")
            self.add(f"{name}.addr = {addr.name};")
            self.add(f"{name}.token = {buf}.token;")
            return _Resource(name, kind, addr.capacity, addr.writable)
        base, offset, size = self.region(region)
        peer = self.peer(peer) if kind == "RemoteAddr" else None
        buf = self.buffer(base, self.rank if peer is None else peer)
        if kind == "Address":
            self.add(f"ccu::Address {name};")
            self.add(f"{name} = {buf}.addr;")
            if offset:
                self.add(f"{name} += Scalar({4 * offset});")
        else:
            self.add(f"auto {name} = At<ccu::{kind}>({buf}, {4 * offset});")
        return _Resource(name, kind, size, base == "output", peer)

    def memory(self, fn, region, token, count):
        base, offset, size = self.region(region)
        var = self.get(token, "Variable", "Variable[]")
        n = _number(count, 1, var.capacity or 1)
        if fn == "Store" and (base == "input" or var.name in self.uninitialized):
            raise ValueError("cannot Store to X or from an uninitialized Variable")
        if offset % 2 or n * 8 > size:
            raise ValueError("Load/Store requires aligned uint64 slots inside the region")
        self.uninitialized.discard(var.name)
        buf = self.buffer(base, self.rank)
        self.check(fn, f"Offset({buf}, {offset * 4})", var.name, *([n] if var.capacity else []))

    def resource(self, kind, args):
        name = f"r{len(self.lines)}"
        if kind in ("LocalAddr", "RemoteAddr", "Address"):
            return self.address(name, kind, *args)
        if kind == "Array":
            elem = _literal(args[0], ("Variable", "Event", "CcuBuffer"))
            count = _number(args[1], 1)
            self.add(f"ccu::Array<ccu::{elem}> {name}({count});")
            return _Resource(name, elem + "[]", count)
        if kind == "item":
            arr = self.get(args[0], "Variable[]", "Event[]", "CcuBuffer[]")
            index = _number(args[1], 0, arr.capacity - 1)
            self.add(f"auto& {name} = {arr.name}[{index}];")
            kind = arr.kind[:-2]
        elif kind == "GetResByChannel":
            peer = self.peer(args[0])
            slot = _number(args[1], 0, 0)
            self.add(f"auto {name} = ccu::GetResByChannel<ccu::Variable>(args.channels[{peer}], {slot});")
            kind = "Variable"
        elif kind in ("Event", "CcuBuffer", "Variable"):
            self.add(f"ccu::{kind} {name};")
            if kind == "Variable" and args:
                self.add(f"{name} = {self.scalar(args[0])};")
            elif kind == "Variable":
                self.uninitialized.add(name)
        elif kind == "Func":
            return self.function(name, args)
        elif kind == "Loop":
            return self.loop(name, *args)
        else:
            raise ValueError(f"unsupported CCU binding {kind}")
        return _Resource(name, kind, 4096 if kind == "CcuBuffer" else 0)

    def scalar(self, expr):
        if isinstance(expr, tirx.Var):
            return self.get(expr, "Variable").name
        return str(_number(expr, 0, 2**63 - 1))

    def assign(self, target, expr):
        dst = self.get(target, "Variable").name
        self.uninitialized.discard(dst)
        if isinstance(expr, (tirx.Add, tirx.Sub)):
            left = self.get(expr.a, "Variable").name
            # 950PR rejects the immediate-add encoding during registration.
            right = self.scalar(expr.b) if isinstance(expr.b, tirx.Var) else f"Scalar({self.scalar(expr.b)})"
            op = "+" if isinstance(expr, tirx.Add) else "-"
            self.add(f"{dst} = {left} {op} {right};")
        else:
            self.add(f"{dst} = {self.scalar(expr)};")

    def transfer(self, fn, args):
        args = list(args)
        channel, peer = [], None
        if not fn.startswith("Local"):
            peer = self.peer(args.pop(0))
            channel = [f"args.channels[{peer}]"]
        reduce = []
        if fn.endswith("Reduce"):
            mode = _literal(args.pop(), ("sum", "min", "max"))
            reduce = ["HCCL_DATA_TYPE_FP32", f"HCCL_REDUCE_{mode.upper()}"]
        dst, src, length, event, mask = args
        done = [self.get(event, "Event").name, _number(mask, 1)]
        out = self.get(dst)
        if fn == "LocalReduce" and out.kind == "CcuBuffer[]":
            count = _number(src, 2, min(out.capacity, 8))
            size = _number(length, 1, 4096)
            if size % 4:
                raise ValueError("FP32 reduce length must be a multiple of four bytes")
            self.check(fn, f"&{out.name}[0]", count, reduce[0], *reduce, f"Scalar({size})", *done)
            return
        inp = self.get(src)
        self.endpoints(fn, peer, out, inp)
        size = _number(length, 1, min(out.capacity, inp.capacity))
        if reduce and size % 4:
            raise ValueError("FP32 reduce length must be a multiple of four bytes")
        self.check(fn, *channel, out.name, inp.name, f"Scalar({size})", *reduce, *done)

    @staticmethod
    def endpoints(fn, peer, dst, src):
        local = ("LocalAddr",) if fn.endswith("Reduce") else ("LocalAddr", "CcuBuffer")
        for obj, remote in ((dst, fn.startswith("Write")), (src, fn.startswith("Read"))):
            if remote and (obj.kind != "RemoteAddr" or obj.peer != peer):
                raise ValueError("CCU channel and remote address must agree on peer")
            if not remote and obj.kind not in local:
                raise ValueError(f"{fn} expected local operand of type {local}")
        if not dst.writable or dst.kind == src.kind == "CcuBuffer":
            raise ValueError("invalid CCU transfer destination")

    def sync(self, fn, args):
        mask = _number(args[-1], 1)
        if fn in ("EventRecord", "EventWait"):
            self.check(fn, self.get(args[0], "Event").name, mask)
        elif fn in ("LocalNotifyRecord", "LocalNotifyWait"):
            tag = args[0].value if isinstance(args[0], tirx.StringImm) else ""
            if not re.fullmatch(r"[A-Za-z0-9_]{1,63}", tag):
                raise ValueError("invalid CCU notify tag")
            # CANN 9.2 wraps CcuLocalNotify* as the string overloads of Event*.
            self.check(fn.replace("LocalNotify", "Event"), f'"{tag}"', mask)
        else:
            if mask & 0xC003:
                raise ValueError("reserved CCU notification mask")
            channel = f"args.channels[{self.peer(args[0])}]"
            slots = list(args[1:-1])
            values = []
            if fn == "WriteVariableWithNotify":
                values.append(self.get(slots.pop(0), "Variable").name)
            self.check(fn, channel, *values, *(_number(v, 0, 0) for v in slots), mask)

    def begin(self, kind, suffix="}"):
        self.scopes.append((kind, suffix, self.resources.copy()))

    def control(self, fn, args):
        if fn == "end":
            if not self.scopes:
                raise ValueError("unmatched CCU scope")
            self.last_closed, suffix, self.resources = self.scopes.pop()
            self.add(suffix)
            return
        if fn == "CCU_ELSE":
            if self.last_closed != "CCU_IF":
                raise ValueError("CCU_ELSE requires an adjacent CCU_IF")
            self.add("CCU_ELSE {")
            self.begin(fn)
            return
        expr = args[0]
        op = _CONDITIONS.get(type(expr))
        if not op or isinstance(expr.b, tirx.Var):
            raise ValueError("950PR CCU branches require == or != against an immediate")
        var = self.get(expr.a, "Variable")
        cond = f"({var.name} {op} {_number(expr.b, 0, 2**63 - 1)})"
        if fn == "CCU_DO":
            self.add("CCU_DO {")
            self.begin(fn, "} CCU_WHILE" + cond + ";")
        else:
            self.add(fn + cond + " {")
            self.begin(fn)

    def function(self, name, args):
        if self.scopes:
            raise ValueError("define CCU functions at top level")
        params = [self.get(v, "Variable").name for v in args]
        if len(set(params)) != len(params):
            raise ValueError("duplicate CCU formal")
        signature = ", ".join(f"ccu::Variable {p}" for p in params)
        # CallFunc uses a reference template argument. One registration per rank/process.
        self.add(f"static ccu::Func {name}([=]({signature}) {{")
        self.begin("Func", "});")
        return _Resource(name, "Func", len(params))

    def loop(self, name, body, count, stride):
        func = self.get(body, "Func")
        if func.capacity:
            raise ValueError("Loop requires a no-argument Func")
        config = f"ccu::LoopConfig{{{_number(stride, 0, 2**32 - 1)}, {_number(count, 1)}}}"
        self.add(f"ccu::Loop {name}({config}, {func.name});")
        return _Resource(name, "Loop")

    def invoke(self, fn, args):
        if fn == "LoopGroup":
            loops = [self.get(v, "Loop").name for v in args]
            if not loops:
                raise ValueError("empty LoopGroup")
            names = ", ".join(loops)
            self.add(f"ccu::LoopGroup g{len(self.lines)}(ccu::LoopGroupConfig{{}}, {len(loops)}, {{{names}}});")
        else:
            func = self.get(args[0], "Func")
            if func.capacity != len(args) - 1:
                raise ValueError("CCU function arity mismatch")
            self.check(f"CallFunc<{func.name}>", *(self.get(v, "Variable").name for v in args[1:]))

    def action(self, fn, args):
        if fn in _MOVES:
            self.transfer(fn, args)
        elif fn in (
            "EventRecord",
            "EventWait",
            "LocalNotifyRecord",
            "LocalNotifyWait",
            "NotifyRecord",
            "NotifyWait",
            "WriteVariableWithNotify",
        ):
            self.sync(fn, args)
        elif fn == "assign":
            self.assign(*args)
        elif fn == "LoadArg":
            slot = _number(args[1])
            var = self.get(args[0], "Variable").name
            if slot in self.slots or var not in self.uninitialized or self.scopes:
                raise ValueError("LoadArg requires a fresh Variable() and unique top-level slot")
            self.slots.add(slot)
            self.uninitialized.remove(var)
            self.check(fn, var, slot)
        elif fn in ("Load", "Store"):
            self.memory(fn, *args)
        elif fn in ("CallFunc", "LoopGroup"):
            self.invoke(fn, args)
        elif fn in ("CCU_IF", "CCU_ELSE", "CCU_WHILE", "CCU_DO", "end"):
            self.control(fn, args)
        else:
            raise ValueError(f"unsupported raw CCU statement {fn}")

    def event(self, token, mask, wait):
        name = token.value if isinstance(token, tirx.StringImm) else self.get(token, "Event").name
        key = isinstance(token, tirx.StringImm), self.aliases.get(name, name)
        mask = _number(mask, 1)
        if wait:
            if self.events[key] & mask != mask:
                raise ValueError("unmatched raw CCU EventWait")
            self.events[key] &= ~mask
        else:
            if self.events[key] & mask:
                raise ValueError("reused raw CCU event bit before wait")
            self.events[key] |= mask

    def validate(self, op):
        fn, args = op.kind, op.args
        if fn in _MOVES:
            index = -3 if fn.endswith("Reduce") else -2
            self.event(args[index], args[index + 1], False)
        elif fn in ("LocalNotifyRecord", "LocalNotifyWait", "EventRecord", "EventWait"):
            self.event(*args, fn.endswith("Wait"))
        elif fn in ("NotifyRecord", "NotifyWait", "WriteVariableWithNotify"):
            if self.scopes:
                raise ValueError("raw cross-rank notifications must be statically ordered")
            peer = self.peer(args[0])
            wait = fn == "NotifyWait"
            pair = (peer, self.rank) if wait else (self.rank, peer)
            self.messages.append((wait, pair, _number(args[-1], 1)))
        elif fn in ("CCU_IF", "CCU_WHILE", "CCU_DO", "Func", "end") and any(self.events.values()):
            raise ValueError("complete raw events before crossing a control-flow boundary")

    def lower(self, ops):
        for op in ops:
            self.validate(op)
            if op.result is None:
                self.action(op.kind, op.args)
            else:
                res = self.resource(op.kind, op.args)
                self.resources[op.result] = res
                if op.kind == "Func":
                    self.scopes[-1][2][op.result] = res
                if op.kind == "item":
                    self.aliases[res.name] = (self.get(op.args[0]).name, _number(op.args[1]))
            if op.kind != "end":
                self.last_closed = None
        if self.scopes or any(self.events.values()):
            raise ValueError("unclosed raw scope or missing CCU event wait")
        for index, name, slot in self.load_args:
            self.lines[index] = f"CHECK_CCU(ccu::LoadArg({name}, {2 * len(self.buffers) + slot}));"


def _notifications(ranks):
    sent = defaultdict(int)
    streams = [iter(r.messages) for r in ranks]
    blocked = {s: next(s, None) for s in streams}
    while any(blocked.values()):
        progress = False
        for stream, item in blocked.items():
            if not item:
                continue
            wait, pair, mask = item
            if wait and sent[pair] & mask != mask:
                continue
            if not wait and sent[pair] & mask:
                raise ValueError("duplicate raw notification mask")
            sent[pair] ^= mask
            blocked[stream] = next(stream, None)
            progress = True
        if not progress:
            raise ValueError("unmatched or cyclic raw CCU notifications")
    if any(sent.values()):
        raise ValueError("raw CCU notification has no receiver")


def lower_raw(func, plans):
    ranks = [RawRank(func, i, len(plans)) for i in range(len(plans))]
    for rank, ops in zip(ranks, plans, strict=True):
        rank.lower(ops)
    _notifications(ranks)
    count = len(ranks[0].slots)
    if any(rank.slots != set(range(count)) for rank in ranks):
        raise ValueError("LoadArg slots must be contiguous from zero and identical on every rank")
    layouts = tuple((*sorted(r.buffers), *range(count)) for r in ranks)
    return (plans,), layouts, tuple(r.lines for r in ranks), count
