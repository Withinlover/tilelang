# CANN 9.1 vendor AllGather + MatMul comparison

This runner benchmarks the stock CANN fusion against ordinary, ordered
`HcclAllGather → aclnnMm` on the **same stream** (no host sync inserted between
the two operations). It tests the shipped OPP implementation, not a rebuilt copy
of the Ascend C guide's `AllGatherMatmulCustom` sample. The separate TileLang and
handwritten Ascend C experiments implement a matched schedule for the P0
UB_MEM Pull path; the stock vendor operator has a different backend and GEMM.

- Per rank A: [2048, 256] FP16; weight: [N, 256] FP16 storage, viewed via two-axis
  transpose as [256, N]; Y: [4096, N] FP16 and rank ordered, no bias.
- Checks all outputs against exact dyadic FP32 sums rounded to FP16, for a
  fingerprint and a dense non-sparse input. The separate AllGather checks the
  entire gathered activation, as does any successful fusion using `full`.
- Workspaces and repeatable executors are prepared once. The timing statistic is
  max of two device event durations per sample, divided by 8 launches, followed
  by median of 24 samples. Four warmups are excluded, two variants alternate
  order on paired runs. This is stream-visible latency, which can include gaps
  between queued operations. No initialization, first-phase workspace query, or
  host-to-device inputs are timed.
- `empty` requests no external gathered activation from the fused op (empty
  [0, K] tensor descriptor); this does not rule out internal staging. `full`
  additionally requests the complete gathered activation. `null` is diagnostic.

Build from checkout in a 9.1 SDK:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
mkdir -p build/p0-official
g++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread \
  examples/ascend/p0_communication/ag_vendor_bench.cpp \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
  -Wl,--no-as-needed -lascendcl -lhccl -lopapi_transformer -lopapi_nn -lnnopbase \
  -o build/p0-official/ag_vendor
```

Check both devices are healthy and available before submitting any job.
On the tested container the logical IDs mapped to physical 2 and 3; substitute
your own IDs. Use only bounded runs on shared devices.

```bash
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=30
HCCL_BUFFSIZE=8 timeout -k 5s 100s build/p0-official/ag_vendor 2 3 256 empty serial
HCCL_BUFFSIZE=8 timeout -k 5s 100s build/p0-official/ag_vendor 2 3 256 empty both
AG_VENDOR_INIT_ALL=1 timeout -k 5s 100s build/p0-official/ag_vendor 2 3 256 full both
AG_VENDOR_CCU=1 AG_VENDOR_INIT_ALL=1 timeout -k 5s 100s build/p0-official/ag_vendor 2 3 256 empty fused
```

Default route: V1, `aclnnAllGatherMatmul`, and two independent rank processes
with `HcclCommInitRootInfo`. `AG_VENDOR_INIT_ALL=1` uses the official sample's
same-process `HcclCommInitAll` and a worker per rank. `AG_VENDOR_CCU=1` switches
to the documented 950 V2 CCU mode, with no scales or quantization.

References: [CANN 9.1 V1](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnAllGatherMatmul.md)
and [CANN 9.1 V2](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnAllGatherMatmulV2.md).


## Verified results: physical 2/3, two Ascend 950PR, CANN 9.1.0

Each successful serial test checked both ranks and both deterministic inputs;
all 1,048,576 (`N=256`) or 524,288 (`N=128`) FP16 output elements per rank
and case matched exactly (`max_abs=0`), and the full gathered input also matched.

| N | HCCL AllGather → ACLNN Mm p50 | Sample range |
|--:|--:|--:|
| 256 | 163.502 µs | 162.534–174.175 µs |
| 128 | 160.619 µs | 159.651–161.882 µs |

**No valid production fused timing.** These failures are scoped to the tested
environment and indicate distinct launch stages, not that the chips generally
do not support the operator:

- V1 N=256 accepted workspace and launch but synchronization then reported
  ACL 507018 / AICPU task error 0x2a. Observed both with rank-per-process and
  with the same-process communicator from the official example. Empty and
  full gathered outputs were both attempted. Host CANN logs on the process case
  identified `MC2_CLIENT_A5_AICPU`, algorithm
  `InsAllGatherMesh1DUBX`, and successful HCCL channel/context acquisition.
- V2 N=256 with documented `commMode="ccu"`, same-process communicator, and
  full gatherOut accepted workspace sizing, then failed in second-phase
  launch, ACLNN 561000 at `HcclAllocComResourceByTiling`, whose return 4 is
  generic `HCCL_E_INTERNAL` in the installed header. There was no evidence
  identifying device-pair topology, incompatibility or CCU hardware failure
  as the cause. A fresh V2 fused-only run with an empty gatherOut, no prior
  serial operation and the same communicator setup reproduced the same error.
  Neither failed case enters the timing loop, so no speedup should be inferred
  for the shipped fusion.

Raw run logs and per-run quiet-card gate snapshots:
`build/p0-official/*.log`. The stock serial path is an end-to-end comparator
to the P0 pull path, not an isolated scheduling control; different GEMM
implementations, communication engines, launch counts, and intermediate storage
are part of that comparison.
