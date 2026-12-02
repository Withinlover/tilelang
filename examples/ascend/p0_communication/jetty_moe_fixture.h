// Independent host oracle for the TileLang-only two-rank MoE fixture.
constexpr size_t kTokens = 8, kHidden = 16, kPacket = 32;
struct MoeRoute {
    int32_t expert0, expert1, weight0, weight1;
};

constexpr MoeRoute kRoutes[2][2][kTokens] = {
    {
        {{0,2,1,3}, {2,3,3,1}, {0,1,2,2}, {3,-1,4,0}, {1,2,3,1}, {-1,-1,0,0}, {3,0,2,2}, {1,3,1,3}},
        {{2,1,2,2}, {0,1,1,3}, {2,3,1,3}, {1,-1,4,0}, {3,0,3,1}, {3,2,2,2}, {3,1,2,2}, {-1,-1,0,0}},
    },
    {
        // Rank 0 is all local this epoch; rank 1 sends six distinct tokens.
        {{0,1,3,1}, {1,0,1,3}, {0,-1,4,0}, {1,-1,4,0}, {-1,-1,0,0}, {0,1,2,2}, {1,0,2,2}, {0,-1,4,0}},
        {{0,1,2,2}, {0,1,1,3}, {2,1,3,1}, {1,0,3,1}, {3,1,2,2}, {0,3,1,3}, {2,3,2,2}, {-1,-1,0,0}},
    },
};

int32_t MoeInput(uint32_t rank, size_t epoch, size_t t, size_t j) {
    return 4 * (static_cast<int32_t>(100 * rank + 64 * epoch + 7 * t + 3 * j) - 91);
}

void FillMoe(std::vector<uint8_t>& bytes, uint32_t rank) {
    for (size_t e = 0; e < 2; ++e) {
        auto row = kSrc + e * kBytes;
        for (size_t t = 0; t < kTokens; ++t) {
            const auto r = kRoutes[e][rank][t];
            const int32_t meta[] = {r.expert0, r.expert1, r.weight0, r.weight1};
            for (size_t j = 0; j < kHidden; ++j)
                Store(bytes, row + (t * kHidden + j) * 4, MoeInput(rank, e, t, j));
            for (size_t j = 0; j < 4; ++j)
                Store(bytes, row + (128 + 4 * t + j) * 4, meta[j]);
        }
    }
}

int32_t VerifyMoe(const std::vector<uint8_t>& bytes, uint32_t rank) {
    size_t dispatch_errors = 0, combine_errors = 0, guard_errors = 0;
    size_t remote_tokens[2] = {};
    auto read = [&](size_t row, size_t i) { return Load<int32_t>(bytes, kOut + row * kBytes + i * 4); };
    auto check = [&](int32_t actual, int32_t expected, size_t& errs, size_t e, size_t t, size_t j) {
        if (actual == expected)
            return;
        if (errs++ < 4)
            std::fprintf(stderr, "[rank %u] epoch=%zu token=%zu field=%zu got=%d want=%d\n", rank, e, t, j,
                         actual, expected);
    };
    for (size_t e = 0; e < 2; ++e) {
        for (size_t t = 0; t < kTokens; ++t) {
            const auto sent = kRoutes[e][1 - rank][t];
            const int32_t experts[] = {sent.expert0, sent.expert1};
            const int32_t weights[] = {sent.weight0, sent.weight1};
            bool active[2] = {};
            for (size_t a = 0; a < 2; ++a)
                active[a] = experts[a] >= 0 && experts[a] / 2 == static_cast<int32_t>(rank);
            remote_tokens[e] += active[0] || active[1];
            size_t packet = ((t + 3 + e) % kTokens) * kPacket;
            for (size_t j = 0; j < kHidden; ++j)
                check(read(e + 4, packet + j), active[0] || active[1] ? MoeInput(1 - rank, e, t, j) : 0,
                      dispatch_errors, e, t, j);
            for (size_t a = 0; a < 2; ++a) {
                check(read(e + 4, packet + 16 + a), active[a] ? experts[a] : -1, dispatch_errors, e, t, 16 + a);
                check(read(e + 4, packet + 18 + a), active[a] ? weights[a] : 0, dispatch_errors, e, t, 18 + a);
            }
            check(read(e + 4, packet + 20), static_cast<int32_t>(t), dispatch_errors, e, t, 20);
            for (size_t j = 21; j < kPacket; ++j)
                check(read(e + 4, packet + j), kCanary, guard_errors, e, t, j);
            const auto local = kRoutes[e][rank][t];
            for (size_t j = 0; j < kHidden; ++j) {
                int32_t expected = 0;
                const int32_t x = MoeInput(rank, e, t, j);
                // Global top-2 oracle independent of packet permutation and rank-local reduction.
                if (local.expert0 >= 0)
                    expected += local.weight0 * ((local.expert0 + 2) * x + 16 * (local.expert0 + 1));
                if (local.expert1 >= 0)
                    expected += local.weight1 * ((local.expert1 + 2) * x + 16 * (local.expert1 + 1));
                check(read(e + 2, t * kHidden + j), expected / 4, combine_errors, e, t, j);
            }
        }
    }
    for (size_t j = 128; j < 256; ++j)
        guard_errors += read(2, j) != kCanary || read(3, j) != kCanary || Load<int32_t>(bytes, kPull + 4*j) != kCanary;
    for (size_t slot : {size_t{0}, size_t{64}, size_t{128}})
        guard_errors += Load<uint64_t>(bytes, kFlag + slot * 8) != 4294967297ULL;
    bool ok = dispatch_errors == 0 && combine_errors == 0 && guard_errors == 0;
    std::printf("[rank %u] remote_tokens=%zu,%zu dispatch=%zu combine=%zu guard=%zu %s\n", rank,
                remote_tokens[0], remote_tokens[1], dispatch_errors, combine_errors, guard_errors, ok ? "PASS" : "FAIL");
    return ok ? SUCCESS : FAILURE;
}
