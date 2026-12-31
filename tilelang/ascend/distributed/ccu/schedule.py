"""Check cross-rank order and lower channel groups/Tasks to explicit CCU events."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod

from tvm import arith, tirx

from .ir import Move
from .static import _int, _op


@dataclass(frozen=True)
class Span:
    rank: int
    tensor: int
    offset: int
    size: int


@dataclass(frozen=True)
class Transfer:
    kind: str
    route: tuple
    src: Span
    dst: Span
    reduction: str | None
    bit: int
    length_var: str | None


@dataclass(frozen=True)
class Instruction:
    kind: str
    args: tuple


class Protocol:
    def __init__(self):
        self.writes = defaultdict(list)
        self.ready = {}  # destination -> (issuer, phase)
        self.sent = {}
        self.consumed = set()
        self.count = defaultdict(int)
        self.scalars = set()

    def issue(self, dst, reduction, rank, phase):
        if reduction:
            initial = self.ready.pop(dst, None)
            if initial is None or (initial[0] != rank and initial[1] >= phase):
                raise ValueError("CCU reduction needs completed initialization and a barrier between issuers")
            if dst.rank != rank and initial[1] >= phase:
                raise ValueError("write_reduce requires a barrier after initialization")
        else:
            writes = self.writes[dst.rank]
            if any(d.offset < dst.offset + dst.size and dst.offset < d.offset + d.size for d in writes):
                raise ValueError(f"overlapping CCU destinations on rank {dst.rank}")
            writes.append(dst)

    def publish(self, key, value):
        if key in self.sent:
            raise ValueError(f"duplicate CCU message {key} in one barrier interval")
        channel = key[:3]  # phase, sender, receiver. Logical lanes share the physical notify.
        index = self.count[channel]
        if index >= 12:
            raise ValueError("CCU notification mask exhausted")
        if value is not None:
            if channel in self.scalars or not 0 <= value < 2**31:
                raise ValueError("one nonnegative int32 scalar per physical channel per barrier interval")
            self.scalars.add(channel)
        self.count[channel] += 1
        mask = 4 << index
        self.sent[key] = mask, value
        return mask


def _span(region, buf, rank, tensor):
    if _op(region) != "tl.region":
        raise ValueError("expected GM region")
    load, _, *extents = region.args
    if not load.buffer.data.same_as(buf.data):
        raise ValueError("standalone CCU expects sources in X and destinations in Y")
    offset, count = 0, 1
    for index, size, extent in zip(load.indices, buf.shape, extents, strict=True):
        start, dim, length = _int(index), _int(size), _int(extent)
        if start < 0 or length <= 0 or start + length > dim:
            raise ValueError("CCU transfer outside tensor")
        if count > 1 and length != dim:
            raise ValueError("noncontiguous CCU region")
        offset, count = offset * dim + start, count * length
    return Span(rank, tensor, 4 * offset, 4 * count)


class Rank:
    def __init__(self, rank, buffers, protocol):
        self.rank, self.buffers, self.protocol = rank, buffers, protocol
        self.phase = 0
        self.staged = defaultdict(list)
        self.flight = {}
        self.known, self.names = {}, {}
        self.code = []

    def emit(self, kind, *args):
        self.code.append(Instruction(kind, args))

    def resolve(self, expr):
        return tirx.stmt_functor.substitute(expr, self.known) if self.known else expr

    def transfer(self, move, bit):
        peer = move.route[0]
        src_rank = peer if move.kind.startswith("Read") else self.rank
        dst_rank = peer if move.kind.startswith("Write") else self.rank
        src = _span(self.resolve(move.src), self.buffers[0], src_rank, 0)
        dst = _span(self.resolve(move.dst), self.buffers[1], dst_rank, 1)
        if src.size != dst.size:
            raise ValueError("unequal CCU transfer lengths")
        self.protocol.issue(dst, move.reduction, self.rank, self.phase)
        length = arith.Analyzer().simplify(prod(move.src.args[2:]))
        var = self.names.get(length) if isinstance(length, tirx.Var) else None
        return Transfer(move.kind, move.route, src, dst, move.reduction, bit, var)

    def issue(self, move):
        used = sum(t.bit for t in self.flight.values())
        if used == 0xFFFF:
            raise ValueError("CCU event exhausted: at most 16 outstanding transfers")
        key = move.task if move.task is not None else len(self.code)
        if key in self.flight:
            raise ValueError("duplicate outstanding CCU Task")
        transfer = self.transfer(move, (used + 1) & ~used)
        self.flight[key] = transfer
        self.code.append(transfer)
        if move.kind == "LocalCopy" and move.task is None:
            self.wait([key])

    def wait(self, keys):
        mask = 0
        for key in keys:
            if key not in self.flight:
                raise ValueError("unknown or already waited CCU Task")
            transfer = self.flight.pop(key)
            mask |= transfer.bit
            self.protocol.ready[transfer.dst] = self.rank, self.phase
        if mask:
            self.emit("EventWait", mask)

    def control(self, op):
        if op.kind == "commit":
            group = self.staged.pop(op.args, [])
            if not group:
                raise ValueError("empty CCU commit")
            for move in group:
                self.issue(move)
        elif op.kind == "drain":
            self.wait([k for k, t in self.flight.items() if t.route == op.args])
        elif op.kind in ("wait", "wait_all"):
            self.wait(op.args)
        else:
            raise ValueError(f"unsupported CCU action {op.kind}")

    def message(self, op):
        (peer, lane), key, *values = op.args
        if op.kind in ("signal", "send_value"):
            value = _int(self.resolve(values[0])) if values else None
            mask = self.protocol.publish((self.phase, self.rank, peer, lane, key), value)
            self.emit(op.kind, peer, mask, value)
            return
        message = self.phase, peer, self.rank, lane, key
        yield message
        mask, value = self.protocol.sent[message]
        if message in self.protocol.consumed or (value is None) != (op.kind == "wait_peer"):
            raise ValueError(f"mismatched CCU notification {message}")
        self.protocol.consumed.add(message)
        self.emit("NotifyWait", peer, mask)
        if value is not None:
            name = f"received{len(self.code)}"
            self.emit("recv_value", peer, name)
            self.known[op.result] = tirx.const(value, "int32")
            self.names[op.result] = name

    def finish(self):
        if self.staged:
            raise ValueError(f"missing commit on rank {self.rank}")
        if self.flight:
            raise ValueError(f"missing wait or drain on rank {self.rank}")

    def walk(self, ops):
        for op in ops:
            if isinstance(op, Move):
                if op.commit:
                    self.issue(op)
                else:
                    self.staged[op.route].append(op)
            elif op.kind == "barrier":
                self.finish()
                yield "barrier"
                self.emit("Fence", 0x4000 << (self.phase % 2))
                self.phase += 1
            elif op.kind in ("signal", "send_value", "wait_peer", "recv_value"):
                yield from self.message(op)
            else:
                self.control(op)
        self.finish()


def schedule(plans, buffers):
    protocol = Protocol()
    ranks = [Rank(i, buffers, protocol) for i in range(len(plans))]
    streams = [r.walk(ops) for r, ops in zip(ranks, plans, strict=True)]
    blocked = {s: next(s, None) for s in streams}
    while any(blocked.values()):
        ready = [s for s, msg in blocked.items() if msg in protocol.sent]
        if all(m == "barrier" for m in blocked.values()):
            ready = streams
        if not ready:
            raise ValueError(f"unmatched or cyclic CCU waits/barriers: {list(blocked.values())}")
        for stream in ready:
            blocked[stream] = next(stream, None)
    if protocol.sent.keys() != protocol.consumed:
        raise ValueError("CCU notification has no receiver")
    return tuple(tuple(r.code) for r in ranks)
