# Standalone Ascend CCU programs

Use `T.CCU_kernel` to describe communication that the host can launch without
a compute kernel. `compile_ccu` specializes a TileLang PrimFunc for each rank
and emits an HCOMM registration callback. `CcuGroup` runs one host thread per
rank and binds device addresses and memory tokens at each launch.

## Exchange two buffers

Each rank writes two slices to its peer. The drain waits for both writes.
All ranks rendezvous at program entry and exit.

```python
import numpy as np
from tilelang.ascend import language as T
from tilelang.ascend.distributed import CcuGroup, compile_ccu


@T.prim_func
def ring(x: T.Tensor((1024,), "float32"), y: T.Tensor((1024,), "float32")):
    with T.CCU_kernel(mesh=(2,)) as rank:
        peer = 1 - rank
        ch = T.channel(peer, protocol="ub_ctp")
        T.write(ch, x[:512], T.remote(y[:512], peer=peer))
        T.write(ch, x[512:], T.remote(y[512:], peer=peer))
        T.drain(ch)


program = compile_ccu(ring)


def run(ctx):
    kernel = ctx.register_program(program)
    x = ctx.tensor(np.full(1024, ctx.rank + 1, np.float32))
    y = ctx.tensor(np.zeros(1024, np.float32))
    ctx.launch(kernel, x, y)
    ctx.synchronize()
    np.testing.assert_array_equal(y.numpy(), 2 - ctx.rank)


CcuGroup(2).run(run)
```

## Choose the completion model

- Use `T.read`, `T.write` and `T.copy` for region transfers. Stage a channel
  group with `commit=False` and publish it with `T.commit(ch)`. `T.drain(ch)`
  waits for already published operations on that peer and lane.
- Use `T.ccu` for task waits, local and remote reductions, notifications,
  scalar exchange and barriers. The scheduler manages up to 16 in-flight
  transfers per rank. Logical lanes share a physical channel with 12 message
  bits and one scalar per direction between barriers.
- Use `T.ccu.raw` in a separate program for explicit events, buffers,
  variables and control flow. Transfers are destination-first with lengths
  in bytes on lane 0. The author owns buffer initialization, loop termination
  and address hazards.

The current interface uses two non-aliasing contiguous FP32 tensors with
static shapes. For an optional int32 input, pass a finite `choices` tuple
at compilation and select the same `choice` on every rank at launch.
Keep buffers alive and unmodified until synchronization. Complete input
production on other streams before launching. Registration is reusable
within a rank context. Closing that context invalidates its handles.

## Run on Ascend 950PR

Use a matching TileLang build, the CANN 9.2 host environment and a C++17
compiler. Each rank needs UB_CTP links to every peer on one local die.
Set `ASCEND_RT_VISIBLE_DEVICES` and `TL_CCU_RANK_TABLE` to matching devices
and a local rank table in rank order. Run the following from the repository
root with the two selected devices available.

```bash
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
python -m examples.ascend.distributed_v3.ccu_dsl.standalone --world 2
TL_CCU_TEST_WORLD=2 python -m pytest testing/ascend/target/test_ccu_*.py
```

Without `TL_CCU_TEST_WORLD` the tests exercise compilation and diagnostics
without opening a communication domain. See [standalone.py](standalone.py)
for AllGather, AllReduce and dynamic exchange. The [benchmark](bandwidth.py)
compares the remote bytes in the compiled transfers with an independent
payload count. Its report separates CCU task durations from host launch
through stream synchronization. Use a fresh profile directory per run.

```bash
d=examples.ascend.distributed_v3.ccu_dsl.bandwidth
out=$(mktemp -d)
python -m "$d" run --world 2 --output "$out/clean.json"
msprof --application="python -m $d run --world 2 --output $out/trace.json" --output="$out/prof"
python -m "$d" report --clean "$out/clean.json" --traced "$out/trace.json" \
    --profile "$out/prof" --output "$out/result.csv"
```
