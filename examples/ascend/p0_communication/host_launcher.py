"""Optional TorchNPU adapter for a launcher that already owns HCCL bootstrap."""

from pathlib import Path


def load_tensor_importer():
    """Build/load on the Host before any rank enters collective initialization."""
    import torch_npu
    from torch.utils.cpp_extension import load

    npu = Path(torch_npu.__file__).resolve().parent
    lib = npu / "lib"
    ext = load(
        name="tilelang_p0_hcomm_tensor_view",
        sources=[str(Path(__file__).with_name("torch_npu_tensor_view.cpp"))],
        extra_include_paths=[str(npu / "include")],
        extra_ldflags=[f"-L{lib}", f"-Wl,-rpath,{lib}", "-ltorch_npu"],
    )
    return ext.tensor_from_address


def init_from_launcher(*, rank, world_size, root_info=None, communicator=None, stream=None):
    """Use the launcher's current NPU device and root-info or borrowed HcclComm."""
    from tilelang.ascend import distributed as dist

    dist.configure_hccl(
        rank=rank,
        world_size=world_size,
        root_info=root_info,
        communicator=communicator,
        tensor_from_address=load_tensor_importer(),
    )
    dist.init(stream=stream)
