"""Static dav-3510 UB placement and per-queue CommRW demand for a single launch."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tvm import tirx

from tilelang.ascend.language.annotations import _BUFFER_PLACEMENT_SCOPES

from .communication_dependencies import _instances, _Unresolved


@dataclass(frozen=True, kw_only=True)
class QueueBudget:
    """Limits for each idle queue. Costs are (SQ units, CQ units if signaled) per request kind."""

    sq_depth: int
    cq_depth: int
    costs: Mapping[str, tuple[int, int]]
    sq_reserved: int = 0
    cq_reserved: int = 0
    drain_reclaims: bool = False

    def __post_init__(self):
        for depth, reserved in ((self.sq_depth, self.sq_reserved), (self.cq_depth, self.cq_reserved)):
            if type(depth) is not int or type(reserved) is not int or not 0 <= reserved < depth:
                raise ValueError("Queue reservation must be nonnegative and smaller than the depth")
        if type(self.drain_reclaims) is not bool:
            raise TypeError("drain_reclaims must be a boolean")
        for kind, cost in self.costs.items():
            if kind not in ("read", "write", "write_notify", "write_value"):
                raise ValueError(f"Unknown CommRW request kind {kind}")
            if not isinstance(cost, tuple) or len(cost) != 2 or any(type(n) is not int or n < 1 for n in cost):
                raise ValueError(f"Expected positive SQ and CQ costs for {kind}")
        object.__setattr__(self, "costs", MappingProxyType(dict(self.costs)))

    @property
    def sq_available(self):
        return self.sq_depth - self.sq_reserved

    @property
    def cq_available(self):
        return self.cq_depth - self.cq_reserved


def _ub_usage(kernel, unknown):
    # LowerDeviceKernelLaunch records the byte size of the merged shared.dyn
    # allocation, including explicit placement, buffer versions and reuse.
    alignment, capacity = _BUFFER_PLACEMENT_SCOPES["shared.dyn"]
    size = kernel.attrs.get("dyn_shared_memory_buf", 0)
    allocated = remaining = None
    if isinstance(size, (tirx.IntImm, int)):
        allocated = (int(size) + alignment - 1) // alignment * alignment
        remaining = capacity - allocated
        if remaining < 0:
            unknown.append(f"UB allocation exceeds available storage by {-remaining} bytes")
    else:
        unknown.append(f"Dynamic UB allocation: {size}")
    return dict(capacity_bytes=capacity, allocated_bytes=allocated, remaining_bytes=remaining)


def _queue_events(kernel, world, sites, graph):
    if graph["nodes"]:
        for node in graph["nodes"]:
            if node["site"] is not None and "workspace" in sites[node["site"]]:
                yield node["rank"], node["block"], node["site"], node.get("peer")
        return

    # An unresolved signal epoch or data offset need not obscure queue demand.
    for node, args, integer in _instances(kernel, world, sites, queues_only=True):
        peer = None
        if "drain_id" in sites[node["site"]]:
            peer = integer(args[2].args[1])
            if not 0 <= peer < world or peer == node["rank"]:
                raise _Unresolved(f"Invalid queue peer {peer} on rank {node['rank']}")
        yield node["rank"], node["block"], node["site"], peer


def resource_facts(kernel, world, sites, graph):
    """Cache only static facts. Queue depths and SDK costs belong to the caller."""
    if not sites:
        return {}
    unknown = []
    facts = dict(ub=_ub_usage(kernel, unknown), queues=[], unverified=unknown)
    if not any("drain_id" in site for site in sites):
        return facts

    # _lane_count has proved lane == block on every active path. Bind selects
    # lane * world + peer regardless of which workspace issues the transfer.
    queues = defaultdict(list)
    owners = {}
    try:
        for rank, lane, index, peer in _queue_events(kernel, world, sites, graph):
            site = sites[index]
            if site["kind"] == "commit":
                continue
            if site["kind"] == "drain":
                peer = owners.pop((rank, lane, index))
            else:
                owners[rank, lane, site["drain_id"]] = peer
            queues[rank, lane, peer].append(index)
    except _Unresolved as exc:
        unknown.append(f"Unresolved CommRW queue demand: {exc}")
        return facts
    facts["queues"] = [dict(rank=r, lane=l, peer=p, sites=indices) for (r, l, p), indices in sorted(queues.items())]
    return facts


def _queue_usage(queue, sites, budget, unknown):
    rank, lane, peer = queue["rank"], queue["lane"], queue["peer"]
    label = f"rank {rank}, lane {lane}, peer {peer}"
    requests = commits = drains = 0
    live = signaled = peak = peak_signaled = 0
    peak_site = None
    sq = cq = peak_sq = peak_cq = 0
    pending = defaultdict(list)
    missing = set()
    for index in queue["sites"]:
        site = sites[index]
        kind = site["kind"]
        if kind == "drain":
            drains += 1
            # Credit only the requests covered by this logical drain. Another
            # workspace may still have live requests on the same queue.
            for signal, sq_cost, cq_cost in pending.pop(index):
                live -= 1
                signaled -= signal
                if budget and budget.drain_reclaims:
                    sq -= sq_cost
                    cq -= cq_cost
            continue
        requests += 1
        commits += site.get("mode") == "tail"
        # kIntermediate suppresses the CQE only for non-tail staged operations.
        signal = site.get("mode") != "staged"
        live += 1
        signaled += signal
        if live > peak:
            peak, peak_site = live, index
        peak_signaled = max(peak_signaled, signaled)
        sq_cost = cq_cost = 0
        if budget:
            if kind not in budget.costs:
                missing.add(kind)
            else:
                sq_cost, cq_cost = budget.costs[kind]
                if not signal:
                    cq_cost = 0
                sq += sq_cost
                cq += cq_cost
                peak_sq = max(peak_sq, sq)
                peak_cq = max(peak_cq, cq)
        pending[site["drain_id"]].append((signal, sq_cost, cq_cost))

    result = dict(
        rank=rank,
        lane=lane,
        peer=peer,
        requests=requests,
        commits=commits,
        drains=drains,
        peak_requests=peak,
        peak_site=peak_site,
        peak_signaled=peak_signaled,
        sq_required=None,
        cq_required=None,
    )
    if missing:
        unknown.append(f"Missing queue costs for {', '.join(sorted(missing))} on {label}")
    elif budget:
        result.update(sq_required=peak_sq, cq_required=peak_cq)
        for name, required, available in (("SQ", peak_sq, budget.sq_available), ("CQ", peak_cq, budget.cq_available)):
            if required > available:
                unknown.append(f"{name} on {label} requires {required} units, only {available} available")
    return result


def resource_report(facts, sites, queue_budget=None):
    if not facts:
        return {}
    unknown = list(facts["unverified"])
    if facts["queues"] and queue_budget is None:
        unknown.append("Provide a calibrated QueueBudget to verify SQ and CQ capacities")
    queues = [_queue_usage(queue, sites, queue_budget, unknown) for queue in facts["queues"]]
    report = dict(ub=dict(facts["ub"]), queues=queues, unverified=unknown)
    if queue_budget is not None:
        report["queue_budget"] = dict(
            sq_available=queue_budget.sq_available, cq_available=queue_budget.cq_available, drain_reclaims=queue_budget.drain_reclaims
        )
    return report
