// Project Maya - qwen4moe
//
// The routing profile's merge at save time (q4_expert_profile_merge, q4_dev_tiers.h/.cpp):
//   - no seeded profile (or a size mismatch): the session's counts are written unchanged;
//   - seeded counts and no new picks: the seeded profile is kept instead of being halved (a probe or a crash must
//     not decay the learned profile);
//   - new picks: the prior is faded in proportion to the session's use (half when the session adds as much use as
//     the profile holds, mostly kept for a small session) and the session's picks are added on top.
// Host-only, no model or device.

#include "q4_dev_tiers.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using counts_t = std::vector<uint64_t>;

}  // namespace

int main() {
    const counts_t counts{ 500, 0, 1250, 7 };

    // no prior profile: the session's counts pass through
    CHECK(q4_expert_profile_merge({}, counts, 123, 2) == counts);
    CHECK(q4_expert_profile_merge({ 1, 2 }, counts, 123, 2) == counts);

    // seeded profile, no picks this session: keep the prior, do not commit seed_counts' halving
    {
        const counts_t prior{ 1000, 0, 2000, 500 };
        counts_t       seeded{ 500, 0, 1000, 250 };  // prior / 2, as seed_counts loads it
        CHECK(q4_expert_profile_merge(prior, seeded, 0, 2) == prior);
    }

    // a session that adds half as much use as the profile holds fades the prior to 0.75 (exact binary factor)
    {
        const counts_t prior{ 1000, 1000, 1000, 1000 };  // sum 4000, 2 planned layers
        counts_t       seeded{ 500, 500, 500, 500 };
        seeded[2] += 2000;  // 2000 picks on layer 1 expert 2
        const counts_t out = q4_expert_profile_merge(prior, seeded, 2000, 2);
        const counts_t want{ 750, 750, 2750, 750 };
        CHECK(out == want);
    }

    // a session adding as much use as the profile holds fades it by half (and never below half)
    {
        const counts_t prior{ 1000, 1000, 1000, 1000 };
        counts_t       seeded{ 500, 500, 500, 500 };
        seeded[0] += 4000;
        const counts_t half{ 4500, 500, 500, 500 };
        CHECK(q4_expert_profile_merge(prior, seeded, 4000, 2) == half);
        seeded[0] += 6000;  // 10000 picks: the fade saturates at 0.5
        const counts_t more{ 10500, 500, 500, 500 };
        CHECK(q4_expert_profile_merge(prior, seeded, 10000, 2) == more);
    }

    // a profile of all zeros seeded: only the session's picks count
    {
        const counts_t prior{ 0, 0, 0, 0 };
        counts_t       seeded{ 0, 0, 0, 0 };
        seeded[3] = 17;
        CHECK(q4_expert_profile_merge(prior, seeded, 17, 2) == seeded);
    }

    // max_prior scales a too-large history down uniformly (order unchanged), and makes new picks count against the
    // capped mass
    {
        const counts_t prior{ 1000, 1000, 1000, 1000 };  // sum 4000
        counts_t       seeded{ 500, 500, 500, 500 };
        const counts_t capped{ 500, 500, 500, 500 };
        CHECK(q4_expert_profile_merge(prior, seeded, 0, 2, 2000) == capped);
        seeded[2] += 2000;
        const counts_t want{ 250, 250, 2250, 250 };
        CHECK(q4_expert_profile_merge(prior, seeded, 2000, 2, 2000) == want);
    }

    if (g_fail == 0) {
        std::puts("test_profile: OK");
    }
    return g_fail ? 1 : 0;
}
