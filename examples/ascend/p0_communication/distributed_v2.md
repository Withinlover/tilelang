# TileLang Distributed v2 alignment spike

This branch preserves existing `TD.*` examples as compatibility fixtures.
New Ascend DSL uses `import tilelang.ascend.language as T`. It does not change
the CUDA dialect or fold the separate communication semantics into one op.

## 1. Ascend surface and visibility

`with T.Kernel(mesh=(2, 2), blocks=28) as (row, col, bx)` binds logical
row-major rank coordinates and a local block ID. Ordinary `T.Kernel(N)` and
`T.MixedKernel(N, sids=...)` keep their existing binding behavior. Mesh export
still uses the UB_MEM Pull-only backend, not the EP2 Jetty ABI.

- `T.get` + `T.wait` makes the local destination readable on the issuing core.
- `T.read` or `T.enqueue_read` + `T.wait` waits only for transport. Do
  `T.acquire(dst)` before ordinary loads on the consuming core.
- `T.signal(..., after=(w0, w1))` publishes only an epoch, after the committed
  writes to that peer are ordered. `T.wait_signal(..., acquire=...)` acquires
  the listed payload. `T.read_signal` only samples the flag.
- `T.quiet` drains published work on the current submitter's queue. It
  neither publishes staged entries nor acquires payload.

## 2. EP2 queue and Host gating

Only `T.queue(0, owner=0, exclusive=True)` is implemented: one issuing AIV,
one peer, one SQ/CQ per rank. The compiler resolves `T.commit(q)` to the
contiguous, ordered SSA Work list. An empty/open batch, unsupported owner or
alias crossing multiple queues is not a supported scheduling mode. The
explicit bound channel is currently for `T.enqueue_*`; an unbound logical
`T.channel(peer)` supplies `T.read/write/notify`.

The Python CTP Host accepts a context from `dist.init(config=...)` for
allocation, launch and finalization. Ranks agree on validation success, the
artifact identity and window layout before native launch. This pilot still
checks layout collectively on every call. It does not yet implement real
multi-SQ/CQ binding, generation caching, external window import, borrowed
communicators or a unified artifact loader. Do not interpret a one-peer
queue as a validation of multiple peers sharing one physical queue.

The intranode litmus uses two warmed-cache push epochs (two writes per
batch, one release notification, receiver acquire, then ACK), followed by
one high-level Get and one queued Read. Build with
`jetty_v2_protocol.py OUTPUT --jetty-include SDK_JETTY_HEADERS`, then launch
with `jetty_host_smoke.py --library HOST_ADAPTER --aibin OUTPUT/jetty_protocol.aibin --rounds 3`.
See `jetty_host.md` for SDK setup.

## 3. MC2 compiler probe

`T.mc2_all_gather(x, y)`, `T.mc2_commit(w)` and `T.mc2_wait(w)` carry
their own task handle and lower to the SDK Hccl device API, without any
Jetty effects. The current probe accepts one EP2 AllGather of int32/float32
with static compact GM sizes and repeat=1; Commit and Wait must use that
same handle in one straight-line block. `backend="mc2_aicpu_ts"` or
`backend="mc2_ccu"` selects the device template at AOT export. Neither may
be combined with AIV communication effects in the same pilot kernel.

**Compiler evidence only.** CANN 9.3.T1's CCU path needs
`-fno-strict-aliasing`: without it, Bisheng at `-O2` eliminated the
communication instructions in this fixture. With it, the emitted code is
not the same loop-only artifact; correctness still requires a hardware run.
This does not add an MC2 Host launch route.
The Host must provision engine/algorithm-specific resources, build matching
vendor tiling, bind the private launch record and manage the server life
cycle. A generated AIBIN does not prove that an engine operates. Before
expanding the API, first establish a working EP2 AllGather and check output
on both ranks, then repeat the launch on a reused communicator.

Other open scope: world synchronization, remote atomics, real logical queue
binding across physical SQ/CQ, and other native MC2 collectives.
