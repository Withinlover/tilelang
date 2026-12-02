import pytest

from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed import _jetty


class FakeNative:
    def __init__(self, library):
        self.calls = []
        self.memory = bytearray(65536)
        self.last_layout = None
        self.open_status = 0

    check = staticmethod(_jetty._Native.check)

    def record(self, call):
        self.calls.append(call)
        return 0

    def open(self, rank, root, length, size, out):
        out._obj.value = 7
        self.record("open")
        return self.open_status

    def close(self, handle):
        return self.record("close")

    def sync(self, handle, timeout_ms):
        return self.record("sync")

    def load(self, handle, elf, size, symbol):
        return self.record("load")

    def launch(self, handle, offsets, sizes, count):
        self.last_layout = tuple(zip(offsets, sizes, strict=True))
        return self.record("launch")

    def copy(self, handle, offset, host, size, upload):
        if upload:
            self.memory[offset : offset + size] = host.raw
        else:
            host.raw = bytes(self.memory[offset : offset + size])
        return self.record("copy")


@pytest.fixture
def configure(monkeypatch):
    monkeypatch.setattr(dist, "_world", None)
    monkeypatch.setattr(dist, "_launch", None)
    native = FakeNative(None)
    monkeypatch.setattr(_jetty, "_Native", lambda path: native)
    dist.configure_hccl(rank=0, world_size=2, root_info=bytes(dist.ROOT_INFO_BYTES))
    return native


def config(agree=lambda tag, value: (value, value), **kwargs):
    return dist.InitConfig("ubc_ctp", "hccl_comm", "per_peer", "test.so", agree, **kwargs)


def test_public_ctp_lifecycle(configure, tmp_path):
    dist.init(config=config(workspace_bytes=256))
    signal = dist.alloc_signal((1,))
    data = dist.alloc_window((3,), "float32")
    assert (signal.offset, data.offset) == (0, 64)
    with pytest.raises(MemoryError):
        dist.alloc_window((64,), "int32")
    signal.copy_from(b"\0" * 8)
    assert signal.to_bytes() == b"\0" * 8
    elf = tmp_path / "fixture.aibin"
    elf.write_bytes(b"fake")
    kernel = dist.JettyKernel(elf, (((1,), "uint64"), ((3,), "float32")))
    with pytest.raises(ValueError, match="ABI"):
        dist.launch(kernel, data, signal)
    first = dist.launch(kernel, signal, data)
    with pytest.raises(RuntimeError, match="pending"):
        dist.launch(kernel, signal, data)
    assert configure.last_layout == ((0, 8), (64, 12))
    dist.wait(first)
    dist.wait(first)
    dist.launch(kernel, signal, data)
    dist.finalize()  # Drains before native context teardown.
    assert configure.calls == ["open", "copy", "copy", "load", "launch", "sync", "launch", "sync", "close"]
    with pytest.raises(ValueError, match="another"):
        dist.wait(first)
    with pytest.raises(RuntimeError, match="closed"):
        data.to_bytes()


def test_config_fails_without_fallback(configure):
    with pytest.raises(NotImplementedError, match="per_aiv_shared"):
        dist.init(config=dist.InitConfig("ubc_ctp", "hcomm_endpoint", "per_aiv_shared"))
    assert configure.calls == []
    assert dist._world is None


def test_remote_config_disagreement_before_create(configure):
    with pytest.raises(RuntimeError, match="disagree at config"):
        dist.init(config=config(lambda tag, value: (value, "not the same")))
    assert configure.calls == []


def test_init_unwinds_registered_native_state(configure):
    configure.open_status = 19
    with pytest.raises(RuntimeError, match="native status 19"):
        dist.init(config=config())
    assert configure.calls == ["open", "close"]
    assert dist._world is None


def test_launch_layout_disagreement_never_enqueues(configure, tmp_path):
    def allgather(tag, value):
        return (value, ()) if tag == "launch" else (value, value)

    dist.init(config=config(allgather))
    data = dist.alloc_window((16,), "int32")
    elf = tmp_path / "fixture.aibin"
    elf.write_bytes(b"fake")
    kernel = dist.JettyKernel(elf, (((16,), "int32"),))
    with pytest.raises(RuntimeError, match="disagree at launch"):
        dist.launch(kernel, data)
    dist.close(data)
    with pytest.raises(ValueError, match="live window"):
        dist.launch(kernel, data)
    dist.finalize()
    assert configure.calls == ["open", "load", "close"]
