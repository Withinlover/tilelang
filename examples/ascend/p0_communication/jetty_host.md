# Experimental Python Host path for the Jetty EP2 spike

This is a one-rank-per-process, single-host CTP path. The supported explicit
configuration is (ubc_ctp, hccl_comm, per_peer), with exactly two ranks and
one queue owner per rank. The legacy no-config path and standalone UB_MEM mesh
are unchanged. A requested unsupported configuration raises; there is no fallback.

The launcher selects and initializes the ACL device, exchanges native root info and
passes it to dist.configure_hccl. Configure dist.InitConfig with the native adapter,
workspace size, and a bounded rank-order allgather callback (tag, value) -> (rank0, rank1).
The adapter owns the HCCL communicator and a private ACL stream, allocates one registered
workspace per rank, builds a UBC_CTP channel and queries the peer by tag. Python uses
dist.init(config=...), dist.alloc_window / dist.alloc_signal, dist.launch, dist.wait,
dist.close(window), and dist.finalize(). The test launcher is not a torchrun integration.

Windows are aligned, fixed-offset views in the registered arena, not Torch tensors.
Closing a view revokes the view without making its offset reusable. All ranks must
use matching ordered windows and call launches and finalization collectively.
The Host rendezvous checks the layout and ensures both ranks have drained before
freeing the registered allocation. One AIBIN and one in-flight launch per context
are supported. JettyKernel expects a trusted previously-generated private ABI v1
AIBIN and the exact ordered window shape/dtype contract given by its export.
The current implementation uses a C++ adapter compiled against target SDK headers;
pyhccl and borrowed Torch communicators are not required by this first spike.

Example build from the source checkout (tested target: CANN 9.3.T1):

    source "$CANN_ROOT/set_env.sh"
    g++ -std=c++17 -O2 -fPIC -shared -I"$CANN_ROOT/include" -Isrc \
      tilelang/ascend/distributed/_jetty_native.cpp \
      -L"$CANN_ROOT/lib64" -Wl,--no-undefined,--no-as-needed \
      -lhcomm -lhccl_v2 -lascendcl -lc_sec -o /tmp/libtilelang_jetty_host.so

Use the existing mixed-layer artifact from jetty_protocol.py --mixed-layers --compile.
With the configured TileLang Python environment and two healthy visible devices:

    python examples/ascend/p0_communication/jetty_host_smoke.py \
      --library /tmp/libtilelang_jetty_host.so \
      --aibin build/layers-mixed/jetty_protocol.aibin --rounds 3

This validates the Python lifecycle and reuses the existing device code. It does not
benchmark the Python control path, change the compiler ABI, or enable HCOMM endpoint
shared queues, EP4, or BF16 DeepEP compatibility.
