# Ascend distributed examples

## Two- and four-card AllGather + GEMM (Python)

Build TileLang once with the matching CANN SDK enabled, using its normal
source build. The reusable native adapter is compiled by that build, not by
any kernel example:

```bash
source "$CANN_ROOT/set_env.sh"
cmake -S . -B build -DUSE_ASCEND=ON -DTILELANG_ASCEND_DISTRIBUTED_HOST=ON
cmake --build build -j
export PYTHONPATH="$PWD"
```

In an existing build directory reuse its generator and previous configure
options. If CANN was discovered after the initial configure, also pass
`-DTILELANG_ASCEND_DISTRIBUTED_SDK="$ASCEND_HOME_PATH"`. A source install can
pass the same CMake options to the build backend. The adapter lands in
`build/lib` or the package's `tilelang/lib`. No manual adapter path is needed.

With two healthy and low-occupancy logical NPU IDs (0 and 1 are examples):

```bash
python examples/ascend/p0_communication/ag_gemm_2card.py --devices 0 1
```

The script compiles the TileLang kernels into device binaries, initializes an
owned UB_MEM mesh, checks a device-side peer copy, then launches
AllGather + GEMM and compares every rank output against a CPU reference.
No C++ executable, per-operator Host library, or prebuilt AIBIN is required.
The native adapter does not build or launch arbitrary Host code. The selected
CANN runtime must match the SDK used to build TileLang; a compatible peer link
and a successful HCCL channel initialization are still required.

On a shared server, if HCCL reports that its default NPU listener (16666)
is already bound, select process-local dynamic NPU ports. For example, the
four-card correctness run on 950DT + CANN 9.2.1 uses:

```bash
HCCL_NPU_SOCKET_PORT_RANGE=auto \
  python examples/ascend/p0_communication/ag_gemm_distributed.py --devices 0 1 2 3
```

Do not stop another workload or change system port settings. Use the logical
IDs of four healthy, low-load devices. Dynamic ports resolve a listen-port
conflict, not a missing UB_MEM link. The mesh requires a link to every peer;
HCCL initialization succeeding does not by itself prove the windows work.
See [HCCL NPU socket port settings](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md).

The C++ runners and historical cases below remain useful for profiling,
serial vs. overlap controls, or transport diagnosis. This example does not
change the Jetty or MC2 runtime.

## Historical P0 and diagnostic workflows


本目录对应 `design/distributed-interface-design.md` 的 P0。TileLang
基线为 PR #4399 的 `c53d14b9`；接口后端按设计文档使用 HCCL
（CANN 9.2.0）。第 1 步只交付前端和 Host 透传；后续进展分节记录。

## 第 1 步：查看设计附录的 TIR

先激活独立虚拟环境并安装此 checkout，然后在仓库根执行：

```bash
python examples/ascend/p0_communication/ag_gemm_frontend.py
python -m pytest -q testing/python/language/test_ascend_distributed_p0.py \
  testing/python/runtime/test_ascend_distributed_p0_host.py
```

示例在 Python Host 上构造 `PrimFunc`，没有设备 launch。`.script()` 输出是
诊断用的 TIR 文本（不是可以直接重新执行的 DSL）；需要持久化 IR 时用
`tvm.ir.save_json`。附录用例保留以下语句顺序：

```text
T.get(remote A) -> Work
local T.copy / T.gemm
T.wait(Work)
T.copy from local Inbox / T.gemm
```

## Host 侧

`from tilelang.ascend import distributed as dist` 提供设计中的七项接口。
启动器先绑定本地 NPU、准备同一份 HCCL root-info（或提供借用的 HcclComm）、
准备非持有的 Tensor importer，然后调用 `dist.configure_hccl(...)` 和
`dist.init()`。同目录 `host_launcher.py` 给出可选的 TorchNPU importer，
基于 [TorchNPU v2.7.1 from_blob](https://github.com/Ascend/pytorch/blob/v2.7.1/torch_npu/csrc/aten/common/from_blob.h)。
扩展在进入集合初始化前加载；不打包 SDK 或替换系统 CANN。启动器也可直接
提供已有的 importer。它不得复制、重新分配或接管窗口内存所有权。
不要 resize 返回的 Tensor；close/finalize 后本 Tensor 及切片均不可再访问。

分配由 HCOMM 持有并按对称窗口注册。逻辑空窗口仍同序分配并注册非零物理
容量，信号在发布给应用前清零。Host barrier 在实际流上排入，HostWork
由尾随 ACL event 表示。当前只处理单 world、连续 GM、P0 的 int32/float32
和 uint64 信号。跨流事件、同序分配、跨 rank 的故障协调及在关闭之前完成
远端消费仍由启动器/调用方保证。

本机的 Host 测试用调用替身检查参数、流、事件、生命周期和失败传播，
不替代双卡实测。离线检查中，本机 CANN 9.2 的 HCOMM/ACL 库导出了全部的
16 个所需 C 符号；本机 CANN 9.1 的 `libhcomm.so` 没有导出
`HcommMemAlloc/HcommMemFree`。本机也缺 NPU 驱动依赖，不能把看到导出
符号当成真实 API 调用或设备兼容证明。

## 第 2 步的验收边界

需要另行核对原有 Pass 对不透明调用、描述范围里的零长度、Work 的定义和
使用、以及本地搬运与信号语句相对顺序的处理；并做普通单卡算子回归。
不透明 TIR 标注不等于 Pass 已知跨核依赖，更不等于已实现 Ready/ACK 的
设备内存顺序。第 2 步开始前等确认。

## 第 2 步：AscendC Pass 兼容

用 `lower_to_host_device_ir` 和设备 CodeGen 前的 TIR 准备 Pass 检查产物，
不调用设备代码生成。原本默认流水线虽然能跑完，但局部自动调度会把
接收区的读取移到等待 Ready 之前，也会把本地 GEMM 移到发送提交之前。
对出现 `tl.distributed.*` 的 PrimFunc 只使用已有的保序/手动调度路径，跳过假设所有
依赖都在本地可建模的 AutoSchedule 段。同一 IRModule 中不含 `tl.distributed.*` 的
PrimFunc 仍走原路径。P0 暂不支持跟 `T.dual_copy` 混用或 PTO 目标。

`tl.distributed.region(base, offset, count, access)` 是进入 CodeGen 前的
地址描述符：保留注册窗口的 GM 基指针、元素偏移、连续元素数和方向，
不会真的读取基址上的数据，也不会把零长度发布变为 NOOP。信号槽可能
被对端写入，不作为只读参数。最终 TIR 仍保留远端 peer、uint64 信号代次
和 Work 的独立定义/使用关系。设备后续如何选提交核、安排计算流水
完成与 ACK、用什么 CANN 语义实现 release/acquire，要在第 3/4 步处理。

从仓库根目录运行回归：

```bash
python -m pytest -q testing/ascend/transform \
  testing/python/language/test_ascend_distributed_p0.py \
  testing/python/runtime/test_ascend_distributed_p0_host.py
```

第 2 步过程中生成的 TIR 对照在 `build/p0-step2/`：
`baseline-auto.tir.py`、`fixed-auto.tir.py`、`fixed-manual.tir.py`。
本地变换和 P0 回归：696 通过，8 跳过。此结果验证编译器保序与兼容，
并不验证芯片执行的完成/可见性，亦不代表已经观测到通算重叠。

## 第 3 步：AscendC CodeGen 与 CANN 9.2 AIN

`tilelang.ascend.distributed.codegen.export_source` 沿用第 2 步的 TIR，
通过专用 AscendC CodeGen 导出源码与设备参数表，不改写普通 TileLang JIT
或默认 ABI。普通 JIT 遇到 `tl.distributed.*` 会诊断，避免漏传通信上下文。模板
`src/tl_templates/ascend/distributed_p0.h` 直接调用安装版 AIN：

| TIR | AscendC / AIN |
|---|---|
| rank / world_size | 读启动参量中的逻辑 rank 和 world |
| region / remote | 根据 GM 基参数匹配已注册窗口，保留对端 rank，元素偏移及长度按类型换成字节 |
| put / get | 非阻塞 `Ain::Put/Get`，零载荷不提交 |
| put_signal / signal | 带 `AinSignalAdd` 的 Put 或独立 Signal；零载荷也恰好发布一次 |
| wait | `FlushAsync(team, peer) → Wait(channel)`，只复用当前提交者持有的通道；已完成的 Work 再等是空操作 |
| wait_until | 原生只支持 64 位 `WaitSignal(RELAX)`；严格导出拒绝，诊断导出才允许 |

单次 AIN Put/Get 的上限是 256 MiB。模板会拆段，前段逐次排空，保留最后一段
为异步 Work；只有最后一段附加远端信号。不把 Work 完成等同于远端已经消费。
当前范围是 Ascend950（`dav-3510`），`UB_CTP`，context 0，一个 block、一个
AIV 提交者，同一时刻最多一个未完成 Work，只访问非本 rank 的 peer。
分给 AIN 的前 512B UB 不得
与用户 UB、自定义 C 前导或 VF 混用。原生 AIN 的这些接口是 void，
离线编译不验证设备执行、错误上报、可见性或重叠。

同形状的 FP32 AllGather + GEMM 对照：

- **Pull / 不依赖 RELAX 的验证候选** `ag_gemm_pull_p0_kernel`：AIV 从
  对端只读窗口 Get，提交后放行 AIC 的本地 GEMM，等本地 Get 完成后才
  放行 AIC 读取本地 Inbox。收到 AIC 完成通知才允许复用槽。这里不用
  跨 rank Ready/ACK，前提是每个 rank 的 A 在此 launch 开始前对对端
  可读，且在所有 rank 完成前保持不变。跨核交接仍需第 4 步在真机验收。
- `region_p0_kernel` checks int32 offsets, seven-element tails and empty Put/Get.

The old AIN Push/RELAX diagnostics are no longer active DSL examples.
Use [the Jetty protocol](jetty_protocol.md) for generation signals and payload acquire.

### 编译复现与启动 ABI

在隔离 venv 中使用匹配的 **已安装** CANN 9.2.0（此机位于
`~/opt/ascend-cann-9.2.0/cann-9.2.0`，未替换系统 9.1）：

```bash
source ../.venv-tilelang-p0/bin/activate
source ~/opt/ascend-cann-9.2.0/cann-9.2.0/set_env.sh
python examples/ascend/p0_communication/ag_gemm_codegen.py --compile
python -m pytest -q testing/ascend/target/test_distributed_p0_codegen.py
```

`build/p0-step3/` 包含 `.asc/.json/.aibin`。JSON 中的 `device_params`
是设备调用次序，不是 Python 源参数次序。额外最后一个参数是含
`team/rank/world/windows[16]` 的 272 字节 GM 记录（结构见模板）。
`window_params` 指出哪些设备参数需要绑定以其实际 GM 基地址注册的
对称窗口；每项均为 device 侧窗口句柄与注册字节数，其余清零。下一步
的启动适配需在各 rank 同序注册、创建 AIV AIN team、上传此记录后才启动，
并在所有设备任务完成后按反序清理。这些融合核都限定恰好两个 rank。
普通 JIT 和第 1 步 Host API 不自动创建或传入这个记录。

第 4 步优先在匹配版本的两张 950 上核对短尾和完整 AG + GEMM 输出，
先跑 Pull，保留有超时的进度保护。若要将 Push 纳入严格验收，需要先有
可说明的 payload 发布/获取契约，不能用单次精度通过替代内存序保证。


## CANN 9.1.0 Pull-only spike (950PR, two ranks on one host)

The opt-in `aiv_ub_mem` export uses an HCCL AIV channel with `COMM_PROTOCOL_UB_MEM`.
Each rank has its own process, selects a UB_MEM endpoint pair from the HCCL rank graph, and
prepares its communicator buffer before either rank runs. Both keep their input immutable until both ranks finish.
The AIV moves peer GM → private UB → local Inbox GM; `wait(work)` waits for that local MTE3 store.
A group-local AIV-to-AIC intra-block flag orders the consumer load; there are no cross-rank readiness or Put operations.
For this 9.1 benchmark only, the Cube uses explicit barriers rather than the original L0 mutex pipeline.
These choices apply equally to serial and overlap controls.
The private 392-byte launch record is not compatible with the existing AIN ABI.
There is one active AIV issuer, one outstanding work, at most 128 KiB per transfer, and 32-byte-aligned offsets and lengths.

From the TileLang checkout:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
PYTHONPATH=. python examples/ascend/p0_communication/ag_gemm_codegen.py \
  --backend aiv_ub_mem --compile --output build/p0-pull-910
g++ -std=c++20 -pthread -O2 -Wall -Wextra -Werror \
  -I"$ASCEND_HOME_PATH/include" examples/ascend/p0_communication/pull_910_runner.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -Wl,--no-as-needed -lascendcl -lhccl -lhcomm -lc_sec \
  -o build/p0-pull-910/pull_910_runner
```

Use two healthy devices authorized for this job (prefer a low-load window when shared) and replace `DEV0 DEV1` with their process-visible IDs.
The runner prints user ID → physical ID and requires distinct physical devices.
Use the minimal copy gate before running the mixed-kernel comparison:

```bash
# Optional: two-rank HCCL baseline, not a test of device-side UB_MEM.
timeout -k 5s 120s build/p0-pull-910/pull_910_runner build/p0-pull-910 DEV0 DEV1 collective
timeout -k 5s 120s build/p0-pull-910/pull_910_runner build/p0-pull-910 DEV0 DEV1 copy
timeout -k 5s 120s build/p0-pull-910/pull_910_runner build/p0-pull-910 DEV0 DEV1 bench
```

On the tested 950PR container, use an unmasked device mapping and pass the two logical device IDs
explicitly; do not use busy or unhealthy devices. The tests used `HCCL_BUFFSIZE=8`,
`HCCL_CONNECT_TIMEOUT=120`, and `HCCL_EXEC_TIMEOUT=30` as process-local settings.
Some device pairs failed during driver P2P mapping even though the HCCL graph exposed a UB_MEM link.
Do not run the mixed pair if the exact-copy gate fails on the chosen pair.

The copy gate checks 16 exact elements with unequal source/destination offsets, destination canaries,
and an empty work. The mixed case checks every output element against independent CPU references
(rank/tile/row fingerprint and dense dyadic values) for both variants on both ranks.
For each paired performance sample, the runner uses the maximum duration of the two ranks.
It discards four warmup rounds, alternates variant order over 24 rounds, and prints raw pairs and medians.
The source-level A/B change moves the flag enabling local GEMM from before Get to after Wait.
Numerical success and elapsed-time differences are independent; a shorter kernel is not by itself
a direct trace of overlapping intervals. The `profile` mode repeats each checked variant under a profiler
without using the instrumented run for the latency numbers. Report direct overlap only if the collected
profile actually separates the AIV communication and Cube work on the same device timeline.


### 9.1 Pull sweep: communication/compute ratio and cross-tile prefetch

`--sweep-shape ROWS N` specializes the same two-rank P0 AG+GEMM. Each
rank still exposes 2048 rows of FP32 input, with K=128. Every variant
pulls all 2048 peer rows and computes both local and peer outputs in the
same layout. Each Get moves `ROWS * 128 * 4` bytes and the number of Get
calls is `2048 / ROWS`. Change N at fixed ROWS to vary useful GEMM work
without changing activation traffic. Change ROWS at fixed N to vary
communication and GEMM granularity without changing total work.

- **serial:** within a tile, release local GEMM after Get + Wait.
- **overlap:** release local GEMM before the same tile's Get. Ready
  gates the peer load; AIV waits for the tail credit before the next Get.
- **prefetch:** after AIC consumes tile i's Ready, it grants AIV credit
  for tile i+1 before loading/consuming tile i. Tile i+1 goes in the
  other Inbox slot, last used by tile i−1 which AIC has finished.
  Ready is signaled only after the AIV's Wait. Only one Get is in flight;
  there is no cross-rank signal, no Put, and no credit in the final tile.
- **comm / local:** timing-only controls for the isolated Get + Wait
  loop and the isolated local Cube path (load/compute/store). Their
  ratio is a calibration, not an in-kernel overlap duration.

The idea is similar to the
[Ascend C AllGatherMatmulCustom example](https://www.hiascend.com/doc_center/source/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_10034.html):
enqueue a multi-round gather, compute the local shard independently,
then wait and compute on remote tiles a round at a time. This P0 variant
keeps its existing device-side Pull transport and one outstanding Get;
it does not use the sample's high-level HCCL AllGather batching API.

```bash
ROWS=256 N=64
out="build/p0-sweep/r${ROWS}-n${N}"
PYTHONPATH=. python examples/ascend/p0_communication/ag_gemm_codegen.py \
  --backend aiv_ub_mem --sweep-shape "$ROWS" "$N" --compile --output "$out"
timeout -k 5s 100s build/p0-pull-910/pull_910_runner "$out" DEV0 DEV1 sweep "$ROWS" "$N"
```

Use the same compiler, process environment, and quiet-device gate as
above. The runner checks each fused variant against both CPU references,
then interleaves timing samples and reports max-rank medians.

#### 950PR measurements (CANN 9.1.0)

Physical devices 2/3 on a shared host; both devices were healthy and showed
0% utilization in the pre-run snapshots. Each row uses 24 interleaved rounds
and reports the median of the slower rank, per launch, in microseconds.
All three fused variants on both ranks matched both CPU references exactly.
The last column compares prefetch with overlap on the raw paired rounds.

| Rows/Get | N | Run | Isolated comm/local | Serial µs | Overlap µs | Prefetch µs | Prefetch faster / 24 |
|--:|--:|:--|--:|--:|--:|--:|--:|
| 256 | 16 | balance | 1.662 | 91.17 | 72.70 | 67.83 | 8 |
| 256 | 16 | repeat | 1.654 | 91.36 | 72.92 | 71.57 | 13 |
| 256 | 32 | first | 1.171 | 112.39 | 94.20 | 94.16 | 13 |
| 256 | 32 | balance | 1.166 | 112.30 | 93.94 | 94.26 | 8 |
| 256 | 64 | sweep | 0.733 | 155.43 | 137.18 | 137.25 | 11 |
| 256 | 128 | sweep | 0.417 | 244.34 | 221.02 | 225.13 | 8 |
| 256 | 192 | sweep | 0.293 | 330.20 | 315.82 | 314.45 | 17 |
| 256 | 256 | pilot | 0.226 | 424.25 | 404.00 | 405.29 | 10 |
| 128 | 256 | sweep | 0.232 | 437.14 | 407.03 | 406.93 | 15 |
| 128 | 512 | sweep | 0.118 | 864.33 | 836.12 | 836.29 | 12 |
| 64 | 256 | sweep | 0.274 | 477.99 | 426.34 | 426.54 | 7 |

At 256 rows/Get, the 128 KiB transfer size is constant. N=32 puts isolated
communication and local compute close to 1:1; overlap reduced same-shape
serial latency by about 16% in both runs. The deliberately narrow N=16
case has more communication pressure; prefetch reduced serial p50 by
about 22–26%, but its incremental improvement over same-tile overlap
was not consistent across the paired rounds. Do not make prefetch the default
on this evidence. With N=256, finer row tiles can improve the relative gap
to their own serial baseline yet increase absolute kernel latency.

These are scheduling A/B comparisons within one P0 kernel family, not
comparisons against production HCCL + GEMM or measurements of precise
hardware-active overlap. The local raw logs and pre-run load snapshots are
in `build/p0-sweep/receipts/`.

### FP16 matched comparison: vendor baseline, handwritten Ascend C, and TileLang

The matched shape is two ranks, `M=2048` rows per rank, `K=256`, and
`N=128` or `256`. Input/output use FP16 with FP32 accumulation. Weights
are physically `[N,K]` and consumed as a transposed view; the output is
`[4096,N]` in rank order. Each rank exchanges 1 MiB; the Pull controls use
eight aligned 128 KiB slices. The runners use the same rank-dependent
FP16 dyadic inputs and compare every element for dense and fingerprint weights.

The independent [Ascend C AllGatherMatmulCustom design example](https://www.hiascend.com/doc_center/source/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_10034.html)
starts communication for multiple rounds, computes the local shard, then consumes
completed peer tiles one by one. `ag_gemm_official_schedule.py` reproduces that
dependence order, not the vendor API, communication engine, or core count:

- `pull_serial`: same device-side Pull, but local GEMM waits until all remote
  pulls complete. This is a scheduling control, not a stock HCCL collective.
- `interleaved`: prior same-tile order, with a credit after each peer GEMM.
- `local_first`: AIV0 moves remote slices without per-slice credits while
  AIC computes all local slices. AIC then waits for each peer slice before
  reading it. Distinct mode-4 readiness flags and separate Inbox positions
  avoid generation loss and premature reuse. Only one Get is in flight.
- `native_serial` / `native_local_first`: handwritten Ascend C using the same
  UB_MEM transfer helper, one mixed block, Cube GEMM helper, and staging
  contract. This isolates scheduling and generated vs handwritten code;
  it is **not** the official library performance.

The hand-written and generated fixtures alias the FP16 input and staging
allocations with compact INT32 wire views (two FP16 elements per word).
The payload is unchanged and there is no pack/unpack operation; Get copies
raw bits, while Cube consumes the FP16 view. This keeps the existing Pull
DSL, transport ABI, and the default FP32 example unchanged. Full per-peer
staging uses 1 MiB per rank instead of the old two-slice 256 KiB Inbox.

Build/run in the same CANN 9.1.0 environment as above:

```bash
out=build/p0-official-tilelang
PYTHONPATH=. python examples/ascend/p0_communication/ag_gemm_official_schedule.py \
  --cols 256 --compile --output "$out"
# Reuse the existing pull copy artifact for the link gate, and rebuild the runner.
cp build/p0-pull-910/pull_copy_910_p0_kernel.aibin "$out"/
timeout -k 5s 100s build/p0-pull-910/pull_910_runner "$out" DEV0 DEV1 official_shape 256
```

The vendor comparison uses `HcclAllGather` followed by `aclnnMm` on the
same stream as the stock serial baseline. It also tests the installed
`aclnnAllGatherMatmul` path, independently of the handwritten control.
Compare vendor and prototype as whole implementations; they differ in
transport, GEMM implementation and core use. The fused calls are timed
only after exact output validation; a failing call has no latency data.

#### Matched on-device result (CANN 9.1.0, two 950PRs)

Physical devices 2/3 were healthy and showed 0% utilization in the
pre-run snapshots. Each value is the p50 of 24 interleaved samples
using the slower rank, divided by eight launches per sample, in µs.
Both rank outputs matched both CPU references exactly for every variant.

| N | Run | TileLang Pull serial | TileLang interleaved | TileLang local-first | Handwritten Pull serial | Handwritten local-first |
|--:|:--|--:|--:|--:|--:|--:|
| 256 | First | 127.464 | 109.714 | 93.089 | 127.644 | 92.986 |
| 256 | Repeat | 127.919 | 110.420 | 93.306 | 127.835 | 92.861 |
| 128 | First | 98.944 | 80.674 | 71.654 | 98.889 | 71.530 |
| 128 | Repeat | 99.516 | 80.416 | 72.468 | 99.241 | 72.432 |

Local-first lowered TileLang latency by 27.0–27.6% versus the Pull-serial
control and by 9.9–15.5% versus the same-tile interleaved schedule, with all
96 paired rounds favoring local-first against both controls.
Handwritten Ascend C gained 27.0–27.7% against its matching Pull-serial
control, also 96/96. The absolute p50 difference between handwritten and
generated local-first was 0.04–0.45 µs. This does not claim performance
parity with the production fusion or directly measure engine overlap.

Raw paired timings and load snapshots are under
`build/p0-official-tilelang/receipts/`. See
[the vendor benchmark notes](README_VENDOR_AG_BENCH.md) for the separate
stock HCCL/ACLNN runs.

## Experimental mesh launch: 4 ranks × 32 local blocks (CANN 9.1)

`T.Kernel(mesh=(4,), blocks=32, mixed=True)` binds `(rank, bx)`; a two-axis
shape such as `mesh=(2, 2)` binds `(group, local_rank, bx)`. The caller must
order the communicator in row-major mesh order. The coordinates describe
placement, not physical link topology, and `bx` is a local logical block ID.
The device launch is still one kernel per rank. A mixed block is one AIC group
with one active AIV issuer; the other hardware AIV lane is inactive in the DSL.

This opt-in `aiv_ub_mem_mesh` AOT backend exports 2–16 ranks and 1–32 local
blocks. The launcher must check target capacity and make all remote input
windows accessible and immutable before launch. It does not provide a
cross-rank barrier or a network transport. The existing two-rank ABI and
export guards are unchanged. Each block owns its Inbox slices and keeps at
most one Get in flight. Its AIV signals a group-local flag after Wait; the
paired AIC consumes only after that flag. AIC first computes its local tile,
independent of the remote transfers. The fixture checks capability and
precision, not peak performance or hardware overlap.

GEMM processes **32 logical tiles per source shard**. The launcher queries
each device, selects 32 mixed blocks only when all ranks expose at least
32 AIC / 64 AIV, and otherwise uses the 28-block geometry (at least
28 AIC / 56 AIV) on all ranks. On the 28-group variant, blocks 0–3 also
process tiles 28–31 using a second set of local ready flags. The pure AIV
copy probe always launches exactly 32 blocks.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
out=build/p0-mesh
PYTHONPATH=. python examples/ascend/p0_communication/ag_gemm_mesh.py --compile --output "$out"
g++ -std=c++20 -pthread -O2 -Wall -Wextra -Werror \
  -Isrc -I"$ASCEND_HOME_PATH/include" examples/ascend/p0_communication/ag_gemm_mesh_runner.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -Wl,--no-as-needed -lascendcl -lhccl -lhcomm -lc_sec \
  -o "$out/ag_gemm_mesh_runner"

# Pick four healthy, low-load process-visible device IDs on one host.
# Device-list order is the mesh rank order. The runner verifies that binding.
export HCCL_BUFFSIZE=8 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=30
# Optional independent HCCL diagnostic, not a requirement of Get/Wait.
timeout -k 5s 145s "$out/ag_gemm_mesh_runner" "$out" DEV0 DEV1 DEV2 DEV3 collective
# Force 28 mixed blocks per rank; "gemm" instead selects from device capacity.
timeout -k 5s 145s "$out/ag_gemm_mesh_runner" "$out" DEV0 DEV1 DEV2 DEV3 gemm28
```

The `collective` mode uses only stock HCCL. The `gemm` and `gemm28` modes first run the
independent 2×2 logical-grid copy probe; it does not proceed on a mismatch.
Run `copy` for only that probe. Every rank checks 32 tagged slices in the copy
probe and, for GEMM, all 1,048,576 output elements against a CPU dot-product
reference, with an output tail canary in both cases.

If the four-rank setup fails before launch, run the same binaries on one
healthy device using `"$out/ag_gemm_mesh_runner" "$out" DEV0 local`. This uses
four synthetic rank roles in sequence, with separate device-local GM windows
in place of peer memory. It tests actual block execution and precision,
not HCCL, inter-device DMA, or communication/computation overlap.

## Python Host runtime spike (standalone CANN 9.1 UB_MEM)

The same copy and 4×28 GEMM device kernels can run from Python without an
operator-specific C++ executable. The only native component is a shared ABI
shim for typed HCCL channel discovery and the device launch record; it uses
the same channel setup as the original C++ reference runner.

Build from the checkout with an existing TileLang dev installation:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
out=build/p0-mesh-python
mkdir -p "$out"
g++ -std=c++17 -shared -fPIC -O2 -Wall -Wextra -Werror \
  -Isrc -I"$ASCEND_HOME_PATH/include" tilelang/ascend/distributed/_mesh_native.cpp \
  -L"$ASCEND_HOME_PATH/lib64" -lhccl -lhcomm -lascendcl -lc_sec -Wl,-z,defs \
  -o "$out/libtilelang_mesh_host.so"
PYTHONPATH=. python examples/ascend/p0_communication/ag_gemm_mesh_python.py --build --output "$out"
export HCCL_BUFFSIZE=8 HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=30
for case in copy gemm28; do
  PYTHONPATH=. timeout -k 5s 145s python examples/ascend/p0_communication/ag_gemm_mesh_python.py \
    --output "$out" --library "$out/libtilelang_mesh_host.so" \
    --devices DEV0 DEV1 DEV2 DEV3 --case "$case" || break
done
```

Use four healthy, low-load, process-visible devices on one host. The copy
case uses a logical (2, 2) mesh and checks a nonzero offset inside the peer
windows; the GEMM case uses (4,) with 28 mixed groups and checks every output.
Python callers can use:

```python
from tilelang.ascend import distributed as dist

kernel = dist.load_mesh("gemm28.aibin")  # or dist.compile_mesh(prim_func)
mesh = dist.init_mesh([0, 1, 2, 3], kernel.mesh_shape, library="libtilelang_mesh_host.so")
try:
    a = dist.alloc_window((2048, 128), "float32", mesh=mesh)
    w = dist.alloc_local((128, 128), "float32", mesh=mesh)
    inbox = dist.alloc_local((6144, 128), "float32", mesh=mesh)
    out = dist.alloc_local((8192, 128), "float32", mesh=mesh)
    for rank in range(4):
        a.copy_from(rank, inputs[rank])
        w.copy_from(rank, weights[rank])
    dist.wait(dist.launch(kernel, a, w, inbox, out, mesh=mesh))
    result = out.numpy(0)
finally:
    dist.finalize(mesh=mesh)
```

- Build emits a trusted AOT bundle (.aibin and its .aibin.json manifest).
  Pass arguments in original DSL order; the launcher handles permutation
  and selects remotely read parameters from compiler metadata.
- Window allocations reserve the same aligned offset on all ranks in the
  HCCL arena; rank-local buffers use ACL allocations. Copy helpers use
  contiguous CPU NumPy arrays and complete synchronously. This spike owns
  ACL for the process and cannot be mixed with an initialized framework or
  a legacy dist world; framework-tensor interop and torchrun are not implemented.
- The launcher prepares all records before submission, submits every rank,
  then returns a work token. A single request can be outstanding. Buffer
  access, release or reuse is rejected until the entire mesh completes.
  dist.host.barrier(mesh=mesh) is a synchronous rendezvous of the runtime's
  private streams, not a call to HcclBarrier. No HCCL collective is used in
  either kernel case. This is a correctness spike, not a performance baseline.

950PR smoke result on CANN 9.1.0, devices 0–3: the Python copy and GEMM
processes both exited successfully. All four ranks matched the peer copy
reference and the GEMM output matched all 1,048,576 FP32 elements on each
rank. Both device binaries had the same SHA256 as the C++ runner experiment.
