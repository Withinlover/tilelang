"""Regression coverage for short weight stores and the wide-row vector function."""

import pytest

import tilelang.testing
from bench_packed_combine_epilogue import exercise


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("rows,hidden", [(1, 64), (33, 512), (6, 2112), (3, 8192)])
def test_packed_combine_epilogue(rows, hidden):
    exercise(rows, hidden, samples=0, batch=1)
