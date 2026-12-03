"""Deterministic inputs and independent CPU oracles for the EP2 examples."""

import numpy as np

CANARY = -1777
FINAL_EPOCH = 4294967297
ROUTES = np.asarray(
    [
        [
            [(0, 2, 1, 3), (2, 3, 3, 1), (0, 1, 2, 2), (3, -1, 4, 0), (1, 2, 3, 1), (-1, -1, 0, 0), (3, 0, 2, 2), (1, 3, 1, 3)],
            [(2, 1, 2, 2), (0, 1, 1, 3), (2, 3, 1, 3), (1, -1, 4, 0), (3, 0, 3, 1), (3, 2, 2, 2), (3, 1, 2, 2), (-1, -1, 0, 0)],
        ],
        [
            [(0, 1, 3, 1), (1, 0, 1, 3), (0, -1, 4, 0), (1, -1, 4, 0), (-1, -1, 0, 0), (0, 1, 2, 2), (1, 0, 2, 2), (0, -1, 4, 0)],
            [(0, 1, 2, 2), (0, 1, 1, 3), (2, 1, 3, 1), (1, 0, 3, 1), (3, 1, 2, 2), (0, 3, 1, 3), (2, 3, 2, 2), (-1, -1, 0, 0)],
        ],
    ],
    dtype=np.int32,
)


def protocol_input(rank, iteration):
    return (rank + 1) * 1000000 + iteration * 10000 + 1000 * np.arange(2, dtype=np.int32)[:, None] + np.arange(256, dtype=np.int32)


def moe_input(rank, iteration):
    src = np.full((2, 256), CANARY, dtype=np.int32)
    for epoch in range(2):
        tokens = np.arange(8, dtype=np.int32)[:, None]
        hidden = np.arange(16, dtype=np.int32)
        src[epoch, :128] = (4 * (100 * rank + 64 * epoch + 7 * tokens + 3 * hidden + 16 * iteration - 91)).ravel()
        src[epoch, 128:160] = ROUTES[epoch, rank].ravel()
    return src


def verify_protocol(rank, iteration, out, pull):
    first, second = protocol_input(1 - rank, iteration)
    np.testing.assert_array_equal(out[:7], [np.full(256, CANARY), first, first, first, second, second, second])
    np.testing.assert_array_equal(pull, second)


def verify_moe(rank, iteration, out, pull):
    local, remote = moe_input(rank, iteration), moe_input(1 - rank, iteration)
    remote_tokens = []
    for epoch in range(2):
        combined = np.zeros((8, 16), dtype=np.int32)
        packets = np.full((8, 32), CANARY, dtype=np.int32)
        count = 0
        for token in range(8):
            remote_x = remote[epoch, :128].reshape(8, 16)[token]
            local_x = local[epoch, :128].reshape(8, 16)[token]
            r = ROUTES[epoch, 1 - rank, token]
            active = [(e >= 0 and e // 2 == rank) for e in r[:2]]
            count += any(active)
            packet = packets[(token + 3 + epoch) % 8]
            packet[:16] = remote_x if any(active) else 0
            packet[16:18] = [e if use else -1 for e, use in zip(r[:2], active, strict=True)]
            packet[18:20] = [w if use else 0 for w, use in zip(r[2:], active, strict=True)]
            packet[20] = token
            route = ROUTES[epoch, rank, token]
            for expert, weight in zip(route[:2], route[2:], strict=True):
                if expert >= 0:
                    combined[token] += weight * ((expert + 2) * local_x + 16 * (expert + 1))
        np.testing.assert_array_equal(out[epoch + 4], packets.ravel())
        np.testing.assert_array_equal(out[epoch + 2, :128], (combined // 4).ravel())
        np.testing.assert_array_equal(out[epoch + 2, 128:], CANARY)
        remote_tokens.append(count)
    np.testing.assert_array_equal(pull[128:], CANARY)
    return remote_tokens
