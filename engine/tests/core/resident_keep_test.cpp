// STRATA_RESIDENT_MEMFD: the header of the kept RAM copy (strata/core/resident_keep.hpp).  The next engine may skip
// copying an expert only when the header is whole, of the same fingerprint (model files, layout, engine version), and
// says that expert sits exactly where the new plan puts it.  No GPU, no model: header-only rules on a byte buffer.
#include "strata/core/resident_keep.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strata::core;
namespace rk = strata::core::resident_keep;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

std::vector<uint8_t> fingerprint(const char* path, uint64_t mtime) {
    rk::Fingerprint fp;
    fp.text("strata-resident-keep-v1");
    fp.text("0.1.70");
    fp.u64(2);    // layers
    fp.u64(4);    // experts
    fp.list({100, 100});
    rk::FileId f;
    f.path = path;
    f.size = 12345;
    f.mtime_ns = mtime;
    rk::add_file(fp, f);
    return fp.bytes;
}

// a memfd's contents, in a buffer: the header, then `data` bytes
std::vector<uint8_t> memfd_with(const std::vector<uint8_t>& fp, const std::vector<uint64_t>& offsets, uint64_t data) {
    std::vector<uint8_t> m((size_t) (rk::header_bytes(fp.size(), offsets.size()) + data), 0xcd);
    rk::write_header(m.data(), fp, offsets, data);
    return m;
}
}  // namespace

int main() {
    const uint64_t N = rk::kNoPlace;
    const std::vector<uint8_t> fp = fingerprint("/models/m.gguf", 1);
    // 2 layers x 4 experts, 100 bytes each; the plan holds 5 experts
    const std::vector<uint64_t> plan{0, 100, N, N, 200, N, 300, 400};
    const std::vector<uint64_t> blob{100, 100};
    auto m = memfd_with(fp, plan, 500);
    std::vector<uint8_t> keep;

    // the data starts on a page
    CHECK(rk::header_bytes(fp.size(), plan.size()) % 4096 == 0);

    // the same plan: every expert is kept
    rk::Existing e = rk::read_header(m.data(), m.size(), fp, plan.size());
    CHECK(e.usable);
    CHECK(e.data_bytes == 500);
    CHECK(rk::reuse_plan(e, plan, blob, 4, keep) == 500);
    CHECK(keep[0] && keep[1] && keep[4] && keep[6] && keep[7] && !keep[2]);

    // a changed plan: an expert moved from the GPU into RAM shifts the ones after it; only the ones still at their
    // place are kept
    const std::vector<uint64_t> shifted{0, 100, 200, N, 300, N, 400, 500};
    CHECK(rk::reuse_plan(e, shifted, blob, 4, keep) == 200);   // experts 0 and 1
    CHECK(keep[0] && keep[1] && !keep[2] && !keep[4] && !keep[6] && !keep[7]);
    // a place past the old data is never kept, even if the table says so
    const std::vector<uint64_t> past{0, 100, N, N, 200, N, 300, 450};
    CHECK(rk::reuse_plan(e, past, blob, 4, keep) == 400);

    // a changed model (another modification time) refuses everything
    const std::vector<uint8_t> fp2 = fingerprint("/models/m.gguf", 2);
    CHECK(!rk::read_header(m.data(), m.size(), fp2, plan.size()).usable);
    CHECK(rk::reuse_plan(rk::read_header(m.data(), m.size(), fp2, plan.size()), plan, blob, 4, keep) == 0);
    // ... another file
    CHECK(!rk::read_header(m.data(), m.size(), fingerprint("/models/other.gguf", 1), plan.size()).usable);
    // ... another layout (offsets count)
    CHECK(!rk::read_header(m.data(), m.size(), fp, plan.size() + 4).usable);

    // an incomplete copy (cleared before a rebuild; a crash mid-copy leaves it so) refuses everything
    rk::mark_incomplete(m.data());
    e = rk::read_header(m.data(), m.size(), fp, plan.size());
    CHECK(!e.usable);
    CHECK(rk::reuse_plan(e, plan, blob, 4, keep) == 0);
    rk::write_header(m.data(), fp, plan, 500);
    CHECK(rk::read_header(m.data(), m.size(), fp, plan.size()).usable);

    // a memfd shorter than its header says, an empty one, one with no header
    CHECK(!rk::read_header(m.data(), m.size() - 1, fp, plan.size()).usable);
    CHECK(!rk::read_header(m.data(), 0, fp, plan.size()).usable);
    std::vector<uint8_t> zeros(8192, 0);
    CHECK(!rk::read_header(zeros.data(), zeros.size(), fp, plan.size()).usable);

    // an adaptive swap: expert 5 takes expert 4's place.  Between drop and set, nobody claims it; after, 5 does
    uint64_t* table = (uint64_t*) (m.data() + 8 * rk::offsets_word(fp.size()));
    rk::drop(table, 4);
    e = rk::read_header(m.data(), m.size(), fp, plan.size());
    CHECK(rk::reuse_plan(e, plan, blob, 4, keep) == 400 && !keep[4]);    // (a crash here: expert 4 copied again)
    rk::set(table, 5, 200);
    const std::vector<uint64_t> swapped{0, 100, N, N, N, 200, 300, 400};
    e = rk::read_header(m.data(), m.size(), fp, plan.size());
    CHECK(rk::reuse_plan(e, swapped, blob, 4, keep) == 500);             // the plan after the swap: all in place
    CHECK(rk::reuse_plan(e, plan, blob, 4, keep) == 400 && !keep[4]);    // the original plan: 4 is copied back
    rk::drop(nullptr, 0);                                                // no kept copy: nothing happens

    // the sticky plan.  The kept copy: experts 0,1,4,6,7 at 0,100,200,300,400 (500 bytes)
    rk::write_header(m.data(), fp, plan, 500);
    e = rk::read_header(m.data(), m.size(), fp, plan.size());
    {   // a reordered profile: the same experts in another order -> every one stays where it is
        std::vector<uint64_t> fresh{100, 0, N, N, 400, N, 200, 300};
        CHECK(rk::sticky_plan(e, fresh, blob, 4, 1000) == 500);
        CHECK(fresh == plan);
        CHECK(rk::reuse_plan(e, fresh, blob, 4, keep) == 500);
    }
    {   // an expert moved from the GPU into RAM (2) and one the other way (6): 2 takes 6's gap, the rest stay
        std::vector<uint64_t> fresh{0, 100, 200, N, 300, N, N, 400};
        CHECK(rk::sticky_plan(e, fresh, blob, 4, 1000) == 500);
        const std::vector<uint64_t> want{0, 100, 300, N, 200, N, N, 400};
        CHECK(fresh == want);
        CHECK(rk::reuse_plan(e, fresh, blob, 4, keep) == 400 && !keep[2]);   // only expert 2 is copied
    }
    {   // one more expert than before: appended after the end
        std::vector<uint64_t> fresh{0, 100, 200, N, 300, N, 400, 500};
        CHECK(rk::sticky_plan(e, fresh, blob, 4, 1000) == 600);
        CHECK(fresh[2] == 500 && fresh[0] == 0 && fresh[7] == 400);
        // ... past the limit: the fresh plan is kept
        std::vector<uint64_t> again{0, 100, 200, N, 300, N, 400, 500};
        CHECK(rk::sticky_plan(e, again, blob, 4, 550) == 0);
        CHECK(again[2] == 200);
    }
    {   // the result never overlaps and holds every expert of the fresh plan
        std::vector<uint64_t> fresh{N, 0, 100, 200, 300, 400, N, 500};
        const uint64_t total = rk::sticky_plan(e, fresh, blob, 4, 1000);
        CHECK(total == 600);
        std::vector<uint8_t> used(total, 0);
        int n = 0;
        for (size_t i = 0; i < fresh.size(); ++i) {
            if (fresh[i] == N) continue;
            ++n;
            for (uint64_t b = 0; b < 100; ++b) { CHECK(used[fresh[i] + b] == 0); used[fresh[i] + b] = 1; }
        }
        CHECK(n == 6 && fresh[0] == N && fresh[6] == N);
    }
    {   // not usable (another model): unchanged
        std::vector<uint64_t> fresh{100, 0, N, N, 400, N, 200, 300};
        const std::vector<uint64_t> before = fresh;
        CHECK(rk::sticky_plan(rk::read_header(m.data(), m.size(), fp2, plan.size()), fresh, blob, 4, 1000) == 0);
        CHECK(fresh == before);
    }

    if (failed == 0) std::printf("resident_keep_test: PASS\n");
    return failed == 0 ? 0 : 1;
}
