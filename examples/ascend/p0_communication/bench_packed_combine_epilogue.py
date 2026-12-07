"""Check a two-contributor packed MoE epilogue and time local split and fused implementations."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import tilelang
from packed_combine_epilogue import packed_combine

CASES = ((1, 512), (31, 512), (32, 512), (33, 512), (64, 512), (128, 512), (32, 2048), (64, 7168))


def partials(rows, hidden, seed):
    gen = torch.Generator().manual_seed(seed)
    shape = (rows, hidden)
    a, b = [torch.randn(shape, generator=gen).to(torch.bfloat16) for _ in range(2)]
    weights = torch.randn(rows, 2, generator=gen)
    weights[0, 0] = -0.0
    owners = torch.randint(0, 2, weights.shape, generator=gen)
    packets = []
    for rank, values in enumerate((a, b)):
        packet = torch.zeros(rows, hidden // 2 + 8, dtype=torch.int32)
        packet[:, : hidden // 2] = values.view(torch.int32)
        packet[:, hidden // 2 : hidden // 2 + 2] = torch.where(owners == rank, weights, 0.0).view(torch.int32)
        packets.append(packet.npu())
    return packets, (a.float() + b.float()).bfloat16().view(torch.int32), weights.view(torch.int32)


def guarded(rows, cols):
    # Aligned start and room on both sides to detect a rounded-up last store.
    storage = torch.empty(64 + rows * cols, dtype=torch.int32, device="npu")
    return storage, storage[32:-32].view(rows, cols)


def exercise(rows, hidden, samples, batch, reverse=False):
    kernels = {s: tilelang.compile(packed_combine(rows, hidden, stage=s), target="ascend") for s in ("reduce", "unpack", "fused")}
    packet = torch.empty((rows, hidden // 2 + 8), dtype=torch.int32, device="npu")
    f_store, f = guarded(rows, hidden // 2)
    w_store, w = guarded(rows, 2)
    canary = 0x5A1379BC

    def split():
        kernels["reduce"](left, right, packet)
        kernels["unpack"](packet, f, w)

    def fused():
        kernels["fused"](left, right, f, w)

    def check(seed):
        nonlocal left, right
        (left, right), features, scores = partials(rows, hidden, seed)
        for run in (split, fused):
            for storage in (f_store, w_store):
                storage.fill_(canary)
            packet.fill_(canary)
            run()
            torch.testing.assert_close(f.cpu(), features, rtol=0, atol=0)
            torch.testing.assert_close(w.cpu(), scores, rtol=0, atol=0)
            for storage in (f_store, w_store):
                assert (storage[:32].cpu() == canary).all() and (storage[-32:].cpu() == canary).all()

    left = right = None
    check(910)
    check(145)
    if samples == 0:
        return
    timings = {k: [] for k in ("split", "fused")}
    wall = {k: [] for k in timings}
    events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    # One replay submits the entire batch. Host-side Python gaps between kernel
    # calls would otherwise dominate the device interval for small shapes.
    graphs = {}
    for name, run in (("split", split), ("fused", fused)):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(batch):
                run()
        graphs[name] = graph
        expected_f, expected_w = f.cpu(), w.cpu()
        f_store.fill_(canary)
        w_store.fill_(canary)
        graph.replay()
        torch.testing.assert_close(f.cpu(), expected_f, rtol=0, atol=0)
        torch.testing.assert_close(w.cpu(), expected_w, rtol=0, atol=0)
    for i in range(-6, samples):
        order = (("split", split), ("fused", fused))
        if (i + reverse) % 2:
            order = order[::-1]
        for name, run in order:
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            run()
            torch.npu.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1000
            events[0].record()
            graphs[name].replay()
            events[1].record()
            events[1].synchronize()
            if i >= 0:
                wall[name].append(elapsed)
                timings[name].append(events[0].elapsed_time(events[1]) * 1000 / batch)
    check(2026)
    print(f"PASS {rows=} {hidden=} wall_us=" + str({k: round(statistics.median(v), 2) for k, v in wall.items()}), flush=True)
    return dict(rows=rows, hidden=hidden, batch=batch, checks="PASS", wall_us=wall, graph_batch_us=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=2, type=int, action="append", metavar=("ROWS", "HIDDEN"))
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.batch) < 1:
        parser.error("samples and batch must be positive")
    results = []
    for rows, hidden in args.shape or CASES:
        results.append(exercise(rows, hidden, args.samples, args.batch, args.reverse))
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + "\n")
