# Ascend Jetty protocol spike

The Jetty AOT export is selected with `export_source(func, backend="jetty")`.
Legacy AIN/UB_MEM exports remain as regression controls; neither is silently
substituted for Jetty. The normal JIT and the UB_MEM Python launcher do not know
the Jetty launch ABI.

## Three TIR levels

1. Semantic: `get`, `put`, `wait`, `signal` (IR: `signal_epoch`), and
   `wait_signal`. A signal writes an exact uint64 generation and carries no
   payload. It accepts zero requests, one Put Work, or a static tuple of Put
   Work to the same rank. `wait_signal` accepts zero or more local regions to
   acquire. Its exact-generation wait is not a threshold wait.
2. Plan: retains the read/write regions, explicit join of Put requests,
   and receive-side acquire regions. It runs after the normal device passes.
3. Jetty target: enqueue read/write/inline signal, publish SQ entries, wait on
   CQ, release prior writes and poll/acquire local regions. The initial policy
   rings the doorbell per request (does not serialize the two Puts on CQ).
   One conservative CQ drain may complete more requests than just the
   dependencies. Each dependency is still verified. This is not a
   performance-optimized batch lowering.

One AIV, two ranks, one exclusively owned UBC_CTP queue and one registered GM
allocation per rank. Window entries are offsets into that allocation. Inputs
must be GM-visible before publication; do not overwrite active transfers. Use
one producer per signal slot and a separate acknowledgement before reusing a
slot. All received ranges acquired by the AIV must consist of exclusively
owned, clean 64-byte cache lines on this AIV. No dirty aliases, mixed AIC consumer,
multi-queue behavior, or inter-node guarantee is asserted. READ is a
version-bound WQE adapter following the asc-comm UBC_CTP READ and direct Jetty
WRITE layouts; no stable READ helper is assumed. The subset that requires Get,
ordered release, or payload acquire is enabled for hardware experiments only
via `compile_device(..., experimental_jetty=True)`; builds do not certify
visibility. The kernel has bounded signal and CQ polls.

## Reproduce

- Export from a build of this branch:
  `python examples/ascend/p0_communication/jetty_protocol.py build/jetty --compile`.
  Source-only export omits `--compile`. Source uses the real Ascend codegen and
  the AIBIN uses the selected SDK's Bisheng. CANN 9.3 includes the Jetty headers;
  a base CANN 9.1 SDK without them cannot compile this export unmodified.
- The AOT host test reuses the asc-comm SDK example's resource setup (one
  process per rank, explicit registration, and a UBC_CTP channel), not its
  device kernel. With asc-comm revision
  `f2d58cd5415ec774eb69bb46a96cf20f6f925bbf` in `ASC_COMM` and CANN 9.3 sourced:

  ```sh
  bisheng --npu-arch=dav-3510 -Isrc -I"$ASCEND_HOME_PATH/asc/include/comm_api/aicore" \
    -I"$ASC_COMM/examples/aicore" -I"$ASC_COMM/examples/aicore/jetty/01_hcomm_jetty_write" \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
    -Wl,--no-as-needed -lhcomm -lhccl_v2 \
    examples/ascend/p0_communication/jetty_protocol_runner.asc -o build/jetty/runner
  ASCEND_RT_VISIBLE_DEVICES=5,6 timeout -k 5s 60s build/jetty/runner \
    tcp://127.0.0.1:29968 build/jetty/jetty_protocol.aibin
  ```

  Choose two healthy, low-load visible devices and a free localhost port.
  The runner validates both shards on both ranks, ordinary and DCache-bypass
  loads, old payload before transmission, guard bytes, full-width generation
  matching (both generations have the same low 32 bits), and Get results.
  There is no host rendezvous between kernel-side signal polling and reading
  the payload. This fixture is a correctness test, not a benchmark.

## 950PR verification

CANN 9.3.0 (V100R001C13B060), 950PR physical devices 5 and 7, two
ranks/one AIV per rank: both ranks passed the two-generation Push and Get
checks, including all ordinary and cache-bypass reads, and the runner exited
0. An earlier run with a 512-byte acquire stride read stale data on 224 of
256 ordinary reads per generation and rank while the GM-bypass reads were
all correct. Using `AscendC::CACHE_LINE_SIZE` (64 on this target) fixed it.

There were intermittent environment failures before kernel launch
(`TsdOpenNetService` / HCCL root info) on a separate run. The successful
data-path run still logged `ubCqDestroy failed` on communicator teardown;
it does not establish a clean production resource lifecycle.

## Explicit Jetty schedule

The same kernel can opt into batching just its two payload writes:

```python
a = TD.jetty.enqueue_write(Src[r, 0:128], TD.remote(Inbox[0:128], peer=peer))
b = TD.jetty.enqueue_write(Src[r, 128:256], TD.remote(Inbox[128:256], peer=peer))
TD.jetty.commit(a, b)
ready = TD.signal(TD.remote(Flag[64], peer=peer), epoch, after=(a, b))
TD.wait(ready)
TD.wait_signal(Flag[64], epoch, acquire=(Inbox[0:128], Inbox[128:256]))
```

Run the same fixture with `--batch-writes` to select this schedule. The
explicit requests retain their region effects through the normal Ascend
passes. The late planner validates a closed straight-line batch of 1–8
consecutive writes to the same peer. The lowering uses the same
`jetty_write` target command as ordinary Put, but emits one
`jetty_commit_batch` (one doorbell for nonempty payload), rather than a
`jetty_commit` per write. CQ completion, release and acquire still use
the common target commands. A commit is not a wait, release or acquire.
Both schedules share the same AOT launch record and runner. The batch
entry point requires the Jetty backend and the experimental compile flag.

This intentionally does not expose arbitrary WQE fields, raw addresses,
cross-block scheduling or shared/multiple queues. The same extension
pattern could accept a separate Hcomm-level schedule into the planner, but
Hcomm channel/batch handles and queue ownership would require their own
legality checks and have not been implemented or hardware-tested here.

On 950PR cards 5 and 7 under CANN 9.3.0, both the ordinary Put path and
the explicit batch path compiled to device AIBIN and passed every
two-generation and Get check on both ranks using the same runner. This
confirms schedule control and equivalent protocol behavior for this
fixture; it is not a throughput measurement.

## Explicit read, inline signal, and visibility controls

The experimental `TD.jetty` namespace now exposes three staged request
kinds, `enqueue_write`, `enqueue_read`, and `enqueue_signal`. A straight-line
batch can mix independent requests for one peer and publishes them with
`commit(*works)`, one doorbell for nonempty payload. The planner rejects
partial/reordered commits, missing commits, and intervening statements
between staged requests and commit. It is not a protocol verifier.

`TD.jetty.wait(work)` waits for transport completion but does not acquire
payload. For Read, follow it with `TD.jetty.acquire(dst)` before an ordinary
load, or use `TD.wait(work)` instead, which retains automatic acquire.
`TD.jetty.release(remote_slot, *writes)` orders committed writes before
a later notification but does not update the slot. Publish a dependent
ready generation separately after release. `TD.jetty.poll(slot, epoch)`
checks an exact generation but does not acquire payload; use explicit
`acquire(*regions)` afterwards. The caller owns payload/flag correspondence
and reuse, and must supply exclusively owned, clean, aligned cache lines.

Use `python examples/ascend/p0_communication/jetty_explicit_protocol.py
build/jetty-explicit --compile` to build the all-explicit fixture with the
same launch record and runner. It checks two generations, two payload
writes per batch, exact-width signals, warmed-cache visibility, and two
Read WQEs in one batch. Arbitrary WQE fields, multiple queues, multi-SGE,
atomics, notify and inter-node or mixed-core execution are not covered.

The all-explicit fixture passed on both ranks on 950PR (visible device
IDs 4 and 6, CANN 9.3.0), with zero warmed, ordinary, bypass, or Get
mismatches. This is correctness coverage for one exclusive queue; queue
wrap-around stress and throughput are not covered by this run.
