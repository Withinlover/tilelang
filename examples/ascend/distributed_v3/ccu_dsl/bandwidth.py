"""Measure standalone CCU payload bandwidth. The report command needs only Python."""

import argparse
import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns


@dataclass(frozen=True)
class Case:
    name: str
    size: int  # bytes in each rank's FP32 input
    op: str = ""
    quarter_count: int = 0

    @property
    def choice(self):
        return self.size // 16 * self.quarter_count or None

    def payload(self, world):
        """Independent count per rank. ReadReduce and WriteReduce transfer one operand."""
        if self.name == "ring":
            return self.size
        if self.name in ("all_gather", "all_reduce"):
            return (world - 1) * self.size
        if self.name == "reductions":
            return 2 * self.size
        if self.name == "exchange":
            return 4 * self.choice + 3 * self.size // 4
        raise ValueError(self.name)

    def compile(self, world):
        from examples.ascend.distributed_v3.ccu_dsl import standalone
        from tilelang.ascend.distributed import compile_ccu

        builder = standalone.make_ring if self.name == "ring" else getattr(standalone, self.name)
        options = {"op": self.op} if self.op else {}
        prim = builder(world, elements=self.size // 4, **options)
        choices = (self.size // 16, 3 * self.size // 16) if self.choice else ()
        program = compile_ccu(prim, choices=choices)
        index = choices.index(self.choice) if choices else 0
        check_payload(program.lowered[index], self.payload(world))
        return program


def cases():
    yield Case("ring", 4096)
    yield Case("all_gather", 256)
    for op in ("sum", "min", "max"):
        yield Case("all_reduce", 256, op)
        yield Case("reductions", 256, op)
    for count in (1, 3):
        yield Case("exchange", 256, quarter_count=count)
    for size in (65536, 1 << 20, 8 << 20, 32 << 20):
        yield Case("ring", size)
    size = 8 << 20
    yield Case("all_gather", size)
    yield Case("all_reduce", size, "sum")
    yield Case("reductions", size, "sum")
    yield Case("exchange", size, quarter_count=1)
    yield Case("exchange", size, quarter_count=3)


def check_payload(plans, expected):
    from tilelang.ascend.distributed.ccu.schedule import Transfer

    for rank, instructions in enumerate(plans):
        moves = [t for t in instructions if isinstance(t, Transfer) and t.src.rank != t.dst.rank]
        if any(t.src.size != t.dst.size for t in moves) or sum(t.src.size for t in moves) != expected:
            raise ValueError(f"rank {rank} remote byte count does not agree with the algorithm")


def reference(case, inputs, rank):
    import numpy as np

    left = inputs[rank - 1]
    if case.name == "ring":
        return left
    if case.name == "all_gather":
        return inputs
    if case.name == "all_reduce":
        return getattr(inputs, case.op)(axis=0)
    if case.name == "reductions":
        op = {"sum": np.add, "min": np.minimum, "max": np.maximum}[case.op]
        right = inputs[(rank + 1) % len(inputs)]
        return np.stack((op(inputs[rank], right), op(inputs[rank], left)))
    n = len(left)
    y = np.full((3, n), -777, np.float32)
    y[0, : case.choice] = left[: case.choice]
    y[1, n // 4 : 3 * n // 4] = left[n // 2 :]
    y[2, : n // 4] = left[n // 4 : n // 2]
    return y


def measure(case, config):
    import numpy as np
    from tilelang.ascend.distributed import CcuGroup

    program = case.compile(config.world)
    shape = (config.world, case.size // 4)
    inputs = np.random.default_rng(2026).integers(-64, 65, shape, dtype=np.int16).astype(np.float32)
    ready = Barrier(config.world, timeout=90)

    def worker(ctx):
        kernel = ctx.register_program(program)
        x = ctx.tensor(inputs[ctx.rank])
        y = ctx.tensor(np.full(program.shapes[1], -777, np.float32))
        expected = reference(case, inputs, ctx.rank)
        times = []
        for i in range(config.warmup + config.repeat):
            ready.wait()
            start = perf_counter_ns()
            ctx.launch(kernel, x, y, choice=case.choice)
            ctx.synchronize()
            times.append((start, perf_counter_ns()))
            if i == 0:
                np.testing.assert_array_equal(y.numpy(), expected)
        np.testing.assert_array_equal(y.numpy(), expected)
        np.testing.assert_array_equal(x.numpy(), inputs[ctx.rank])
        if ctx.registration_count != 1 or ctx.launch_count != len(times):
            raise RuntimeError("unexpected CCU registration/launch count")
        return times

    ranks = CcuGroup(config.world).run(worker)
    # Shared process monotonic clock. Exclude the Python rendezvous before each iteration.
    times = [(max(t[1] for t in step) - min(t[0] for t in step)) / 1000 for step in zip(*ranks, strict=True)]
    return dict(case=asdict(case), payload=case.payload(config.world), key=program.key, host_us=times)


def run(config):
    if config.warmup < 1 or config.repeat < 2:
        raise ValueError("need at least one warm-up and two measured launches")
    data = dict(world=config.world, warmup=config.warmup, repeat=config.repeat, runs=[])
    selected = list(cases())
    if config.index is not None:
        selected = [selected[config.index]]
    for case in selected:
        print("starting", case, flush=True)
        result = measure(case, config)
        data["runs"].append(result)
        config.output.write_text(json.dumps(data, indent=2))
        print("validated", case, "remote bytes/rank", result["payload"], flush=True)


def _read_session(path, world, count):
    ranks = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["kernel_type"].strip() != "CCU_LAUNCH":
                continue
            duration = float(row["task_time(us)"])
            start = Decimal(row["task_start(us)"])
            if not start.is_finite() or not math.isfinite(duration) or duration <= 0:
                raise ValueError("invalid CCU duration")
            ranks.setdefault(int(row["Device_id"]), []).append((start, duration))
    counts = {rank: len(samples) for rank, samples in ranks.items()}
    if len(ranks) != world or set(counts.values()) != {count}:
        raise ValueError(f"incomplete CCU trace, expected {world} x {count}, found {counts}")
    ordered = []
    for rank in sorted(ranks):
        records = sorted(ranks[rank])
        if len({r[0] for r in records}) != count:
            raise ValueError("ambiguous launch ordering")
        ordered.append([r[1] for r in records])
    starts = [start for series in ranks.values() for start, _ in series]
    return min(starts), max(starts), set(ranks), [max(step) for step in zip(*ordered, strict=True)]


def device_samples(folder, world, cases_count, steps):
    paths = list(folder.rglob("task_time_*.csv"))
    if len(paths) not in (1, cases_count):
        raise ValueError(f"expected one session or one per case, found {len(paths)}")
    # aclFinalize can end a profiling session at every CcuGroup teardown.
    count = cases_count * steps if len(paths) == 1 else steps
    sessions = [_read_session(path, world, count) for path in paths]
    sessions.sort(key=lambda s: s[0])
    for previous, current in zip(sessions, sessions[1:]):
        if previous[1] >= current[0] or previous[2] != current[2]:
            raise ValueError("ambiguous session order or device set changed")
    return [duration for session in sessions for duration in session[3]]


def summarize(samples, payload):
    if not samples or any(v <= 0 or not math.isfinite(v) for v in samples):
        raise ValueError("expected finite positive samples")
    median = statistics.median(samples)
    p90 = sorted(samples)[math.ceil(0.9 * len(samples)) - 1]
    return median, p90, payload / (1000 * median)


def report(config):
    clean, trace = (json.loads(path.read_text()) for path in (config.clean, config.traced))
    if any(clean[k] != trace[k] for k in ("world", "warmup", "repeat")):
        raise ValueError("timing protocols differ")
    warm, world = clean["warmup"], clean["world"]
    steps = warm + clean["repeat"]
    if not clean["runs"]:
        raise ValueError("empty benchmark")
    samples = device_samples(config.profile, world, len(clean["runs"]), steps)
    rows = []
    for i, (a, b) in enumerate(zip(clean["runs"], trace["runs"], strict=True)):
        case = Case(**a["case"])
        if any(a[k] != b[k] for k in ("case", "key", "payload")) or case.payload(world) != a["payload"]:
            raise ValueError(f"mismatched trace for {case}")
        if len(a["host_us"]) != steps or len(b["host_us"]) != steps:
            raise ValueError("unexpected number of launches")
        dev = samples[i * steps + warm : (i + 1) * steps]
        host = a["host_us"][warm:]
        d50, d90, bw = summarize(dev, a["payload"])
        h50, h90, end = summarize(host, a["payload"])
        rows.append(
            dict(
                world=world,
                **a["case"],
                bytes_per_rank=a["payload"],
                device_us=d50,
                device_p90_us=d90,
                rank_GBs=bw,
                group_GBs=bw * world,
                host_us=h50,
                host_p90_us=h90,
                end_to_end_GBs=end,
            )
        )
        a["slowest_device_us"] = dev
    with config.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config.output.with_suffix(".samples.json").write_text(json.dumps(clean, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    bench = sub.add_parser("run")
    bench.set_defaults(func=run)
    bench.add_argument("--world", type=int, choices=[2, 4], required=True)
    bench.add_argument("--warmup", type=int, default=5)
    bench.add_argument("--repeat", type=int, default=25)
    bench.add_argument("--index", type=int)
    parse = sub.add_parser("report")
    parse.set_defaults(func=report)
    for arg in ("clean", "traced", "profile"):
        parse.add_argument("--" + arg, type=Path, required=True)
    for command in (bench, parse):
        command.add_argument("--output", type=Path, required=True)
    config = parser.parse_args()
    config.func(config)


if __name__ == "__main__":
    main()
