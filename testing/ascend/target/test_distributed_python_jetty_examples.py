"""Check the Python compilation entry without requiring device headers."""

import runpy
from pathlib import Path

import pytest

from tilelang.ascend import distributed as dist
from tilelang.ascend.distributed import codegen

EXAMPLES = Path(__file__).resolve().parents[3] / "examples/ascend/p0_communication"


@pytest.mark.parametrize("case", ["protocol", "explicit", "moe"])
def test_python_jetty_examples_compile_to_in_memory_image(case, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    example = runpy.run_path(str(EXAMPLES / "jetty_distributed.py"))
    calls = []

    def compile_device(artifact, *, experimental_jetty):
        calls.append((artifact.backend, experimental_jetty))
        return bytearray(b"device image")

    monkeypatch.setattr(codegen, "compile_device", compile_device)
    kernel = dist.compile_jetty(example["PROGRAMS"][case], experimental=True)
    assert calls == [("jetty", True)]
    assert kernel.path == b"device image"
    assert kernel.windows == example["WINDOWS"]
    assert kernel.symbol == "jetty_protocol_kernel"


def test_jetty_921_accepts_staged_device_headers(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    compiler = sdk / "bin" / "bisheng"
    compiler.parent.mkdir(parents=True)
    compiler.touch()
    staged = tmp_path / "comm_api" / "aicore"
    header = staged / "jetty" / "hcomm_jetty.h"
    header.parent.mkdir(parents=True)
    header.touch()
    monkeypatch.setenv("TILELANG_ASCEND_JETTY_INCLUDE", str(staged))
    monkeypatch.setattr(codegen.bisheng, "get_cann_home", lambda: str(sdk))
    monkeypatch.setattr(codegen.bisheng, "get_cann_version", lambda _home: "9.2.1")
    monkeypatch.setattr(codegen.bisheng, "find_bisheng_path", lambda: str(compiler))
    calls = []
    monkeypatch.setattr(codegen.bisheng, "compile_ascend", lambda _src, **kw: calls.append(kw) or b"image")
    artifact = codegen.P0Source("source", "kernel", (), (), False, backend="jetty")

    assert codegen.compile_device(artifact) == b"image"
    assert calls[0]["options"][0] == f"-I{staged}"
    assert "-U__cpp_concepts" in calls[0]["options"]
    with pytest.raises(RuntimeError, match="jetty/hcomm_jetty.h not found"):
        codegen.compile_device(artifact, jetty_include=sdk)
