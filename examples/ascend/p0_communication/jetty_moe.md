# TileLang MoE EP feasibility spike

This is an independent dispatch/expert/combine kernel, not a port of the
DeepEP-Ascend Python API. The host supplies top-2 expert IDs and weights. It
does not build packets, compute expert outputs, or synchronize between the
dispatch and combine phases. See [DeepEP-Ascend EPBuffer](https://github.com/deepseek-ai/DeepEP-Ascend#ep-usage-in-training-and-inference)
for the wider feature and performance contract.

## What it exercises

- Two ranks, one AIV and one exclusive Jetty per rank; eight tokens per rank,
  hidden size 16, four experts. Input/weights use exact integer arithmetic.
- Dispatch packs one activation per token per destination rank, with the
  selected expert IDs, weights, and original token ID. The packet order differs
  from the original token order. Two explicit WQEs share one Jetty commit.
- Local expert work is placed after the dispatch doorbell and before waiting
  on incoming data. This is the intended overlap window, not a measured speedup.
- The destination evaluates the selected affine expert stand-ins, accumulates
  weighted contributions per token and sends them back with `TD.hcomm.write`.
  `TD.signal` and `TD.wait_signal` provide ordered handoff and read visibility;
  a final ACK allows the next generation to reuse the receive buffers.
- The host oracle independently checks the received activation/route/weight
  packets, the final weighted outputs in original token order, and guard
  values. One generation includes two remote experts on one rank, mixed
  local/remote, and dropped assignments. The second includes an empty-traffic
  direction at the routing level and a skewed reverse direction. The test
  still transmits fixed-size padded buffers, even for an empty direction.

The communications use the existing three DSL tiers without any new TD
intrinsic or bespoke device communication kernel. The source does explicitly
use an Ascend C DDR fence and TileLang's scalar GM-bypass store helper for
locally produced outboxes before posting the Jetty WQE. This is a candidate
for a separate producer-side visibility abstraction; receiver Acquire does
not cover it.

## Reproduce

Export with `python examples/ascend/p0_communication/jetty_moe.py build/jetty-moe --compile`
against the matching SDK. Build the shared host runner as described in
[jetty_protocol.md](jetty_protocol.md), and append `--moe` to its invocation:

```sh
ASCEND_RT_VISIBLE_DEVICES=6,7 timeout -k 4s 45s build/jetty/runner \
    tcp://127.0.0.1:29968 build/jetty-moe/jetty_protocol.aibin --moe
```

## Observed on 950PR

The Ascend C export compiled to a device AIBIN with CANN 9.3.0. Visible
devices 6 and 7 both passed two generations:

| Rank | Incoming active tokens (epoch 0, 1) | Dispatch mismatches | Combine mismatches | Guard mismatches |
| --- | --- | ---: | ---: | ---: |
| 0 | 5, 6 | 0 | 0 | 0 |
| 1 | 6, 0 | 0 | 0 | 0 |

The local Ascend distributed regression was 75 passed and 5 skipped.

## Before making a performance claim

The prototype does not implement expert-major compact packing, variable-length
traffic, per-peer/per-AIV queue scheduling, distributed layout handles,
BF16/FP8 payloads, grouped GEMM or deferred epilogues. The next useful step is
compacted variable-length dispatch plus a reusable inverse map, then EP4/EP8
with multiple queues and BF16 over the same hardware and input shapes as the
reference. Measure dispatch/return bandwidth and end-to-end latency separately,
including or excluding epilogues consistently. The public DeepEP-Ascend
readme uses Ascend 950DT and a configured HDK; its published numbers are not a
fair comparison for this 950PR correctness spike.
