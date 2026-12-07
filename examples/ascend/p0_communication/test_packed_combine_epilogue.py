"""Regression coverage for short weight stores and the wide-row vector function."""

import pytest
import torch

import tilelang
import tilelang.testing
from bench_packed_combine_epilogue import exercise, guarded
from packed_combine_epilogue import packed_combine


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("rows,hidden", [(1, 64), (33, 512), (6, 2112), (3, 8192)])
def test_packed_combine_epilogue(rows, hidden):
    exercise(rows, hidden, samples=0, batch=1)


@tilelang.testing.requires_ascend
def test_reused_packets_change_owner():
    rows, hidden = 5, 64
    words = hidden // 2
    kernel = tilelang.compile(packed_combine(rows, hidden), target="ascend")
    packets = [torch.empty((rows, words + 8), dtype=torch.int32, device="npu") for _ in range(2)]
    features_store, features = guarded(rows, words)
    weights_store, weights = guarded(rows, 2)
    canary = 0x5A1379BC
    for storage in (features_store, weights_store):
        storage.fill_(canary)

    # The producer overwrites both packets on every call, including zero contributions.
    # -1 denotes an absent slot. The output buffers retain the previous result.
    for epoch, owners in enumerate(((0, 1), (0, 0), (1, 1), (-1, 1), (-1, -1), (1, 0))):
        values = torch.arange(rows * hidden, dtype=torch.float32).reshape(rows, hidden) % 13 + epoch + 1
        slots = (values.bfloat16(), (-2 * values - 1).bfloat16())
        weights_cpu = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2) / 8 + epoch + 1
        weights_cpu[0, 0] = -0.0
        expected_x = torch.zeros_like(values)
        expected_w = torch.zeros(rows, 2, dtype=torch.int32)
        for rank, packet in enumerate(packets):
            payload = torch.zeros(rows, words + 8, dtype=torch.int32)
            partial = torch.zeros_like(values)
            for j, owner in enumerate(owners):
                if owner == rank:
                    partial += slots[j].float()
                    expected_x += slots[j].float()
                    expected_w[:, j] = weights_cpu.view(torch.int32)[:, j]
                    payload[:, words + j] = expected_w[:, j]
            payload[:, :words] = partial.bfloat16().view(torch.int32)
            packet.copy_(payload)
        kernel(*packets, features, weights)
        torch.testing.assert_close(features.cpu(), expected_x.bfloat16().view(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(weights.cpu(), expected_w, rtol=0, atol=0)
        for storage in (features_store, weights_store):
            assert (storage[:32].cpu() == canary).all() and (storage[-32:].cpu() == canary).all()
