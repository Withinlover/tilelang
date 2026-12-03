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
