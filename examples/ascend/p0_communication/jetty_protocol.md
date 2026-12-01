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
