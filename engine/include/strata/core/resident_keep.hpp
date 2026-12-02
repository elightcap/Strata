#pragma once
// STRATA_RESIDENT_MEMFD: the resident RAM copy of the experts (the cache complement) kept across engine processes.
//
// The server makes one memfd and names it to every engine it starts (/proc/<server pid>/fd/<n>).  The engine maps it
// MAP_SHARED instead of allocating the complement, so after an unload the next engine finds the experts already in RAM
// and only page-locks them again.  The memfd starts with a header that proves what the arena holds:
//
//   u64 magic, u64 valid, u64 fingerprint bytes, u64 offsets count, u64 data bytes, u64 header bytes,
//   fingerprint (padded to 8 bytes), offsets (one u64 per layer x expert: where that expert sits in the data,
//   kNoPlace when it is not there), then zero padding up to `header bytes` (a page multiple).  The data follows.
//
// `valid` is 1 only while the offsets table is true: it is cleared before a rebuild starts and set after the copy has
// finished.  The adaptive swaps that rewrite the arena at run time keep the table true expert by expert: an expert's
// entry is cleared before its place is written, and set after the write.  A crash in between leaves the place claimed by
// no expert, so the next engine copies that expert again.  The fingerprint is the model files' identity, the expert
// layout and the engine version: any change and the arena is rebuilt in place.
//
// Header-only and free of GPU calls, so the rules are tested without a card (tests/core/resident_keep_test.cpp).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core::resident_keep {

constexpr uint64_t kMagic = 0x3150454b41525453ull;   // "STRAKEP1", little-endian
constexpr uint64_t kNoPlace = ~0ull;                   // the same value as detail::kNoCacheComplement
constexpr uint64_t kFixedWords = 6;
constexpr uint64_t kPage = 4096;

/// One u64 of the shared header, stored so that a process that ends right after it leaves it whole and in order.
inline void store_word(uint64_t* at, uint64_t v) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint64_t*) at = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

/// The fingerprint, built in order.  Every piece goes in with its length, so two different lists never concatenate to
/// the same bytes.
struct Fingerprint {
    std::vector<uint8_t> bytes;
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back((uint8_t) (v >> (8 * i)));
    }
    void text(const std::string& s) {
        u64((uint64_t) s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void list(const std::vector<uint64_t>& v) {
        u64((uint64_t) v.size());
        for (uint64_t x : v) u64(x);
    }
};

/// The model file's identity, as it goes into the fingerprint: path, device, inode, size and modification time.
struct FileId {
    std::string path;
    uint64_t dev = 0, ino = 0, size = 0, mtime_ns = 0;
};

inline void add_file(Fingerprint& fp, const FileId& f) {
    fp.text(f.path);
    fp.u64(f.dev);
    fp.u64(f.ino);
    fp.u64(f.size);
    fp.u64(f.mtime_ns);
}

inline uint64_t round_up(uint64_t v, uint64_t to) { return (v + to - 1) / to * to; }

/// The bytes before the data: the fixed words, the fingerprint and the offsets table, rounded up to whole pages (the
/// data must start on a page for cudaHostRegister).
inline uint64_t header_bytes(uint64_t fp_bytes, uint64_t n_offsets) {
    return round_up(8 * kFixedWords + round_up(fp_bytes, 8) + 8 * n_offsets, kPage);
}

/// Where the offsets table starts, in u64 words from the header's start.
inline uint64_t offsets_word(uint64_t fp_bytes) { return kFixedWords + round_up(fp_bytes, 8) / 8; }

/// What an existing memfd holds, read from the start of its contents.  `size`: the bytes there are (the memfd's size).
struct Existing {
    bool usable = false;          ///< the header is whole, valid and of this fingerprint
    const char* why = "";         ///< when not usable: why, for the log
    uint64_t data_bytes = 0;      ///< the data the offsets table describes
    const uint64_t* offsets = nullptr;
};

inline Existing read_header(const uint8_t* p, uint64_t size, const std::vector<uint8_t>& fp, uint64_t n_offsets) {
    Existing e;
    if (p == nullptr || size < 8 * kFixedWords) { e.why = "empty"; return e; }
    uint64_t w[kFixedWords];
    std::memcpy(w, p, sizeof w);
    if (w[0] != kMagic) { e.why = "no header"; return e; }
    if (w[1] != 1) { e.why = "an earlier copy did not finish"; return e; }
    if (w[2] != (uint64_t) fp.size() || w[3] != n_offsets) { e.why = "a different model or layout"; return e; }
    const uint64_t hb = header_bytes(fp.size(), n_offsets);
    if (w[5] != hb || hb > size) { e.why = "a different header size"; return e; }
    if (std::memcmp(p + 8 * kFixedWords, fp.data(), fp.size()) != 0) { e.why = "a different model or layout"; return e; }
    if (w[4] > size - hb) { e.why = "the data is shorter than its header says"; return e; }
    e.usable = true;
    e.data_bytes = w[4];
    e.offsets = (const uint64_t*) (p + 8 * offsets_word(fp.size()));
    return e;
}

/// Marks the header incomplete (before anything in it or the data changes).  `p`: the header's start.
inline void mark_incomplete(uint8_t* p) {
    store_word((uint64_t*) p + 1, 0);
}

/// Writes the whole header for `offsets` and `data_bytes`, `valid` last.
inline void write_header(uint8_t* p, const std::vector<uint8_t>& fp, const std::vector<uint64_t>& offsets,
                         uint64_t data_bytes) {
    mark_incomplete(p);
    uint64_t* w = (uint64_t*) p;
    w[0] = kMagic;
    w[2] = (uint64_t) fp.size();
    w[3] = (uint64_t) offsets.size();
    w[4] = data_bytes;
    w[5] = header_bytes(fp.size(), offsets.size());
    std::memcpy(p + 8 * kFixedWords, fp.data(), fp.size());
    const uint64_t pad = round_up(fp.size(), 8) - fp.size();
    if (pad > 0) std::memset(p + 8 * kFixedWords + fp.size(), 0, (size_t) pad);
    std::memcpy(w + offsets_word(fp.size()), offsets.data(), offsets.size() * 8);
    store_word(w + 1, 1);
}

/// Which experts of the new plan are already in their place: `keep[i]` = 1 when the existing table puts expert i at
/// exactly the offset the new plan gives it, and the whole blob lies inside the old data.  Returns the bytes kept.
/// (The places of a plan never overlap, so an expert copied into its new place never overwrites one that is kept.)
inline uint64_t reuse_plan(const Existing& old, const std::vector<uint64_t>& plan, const std::vector<uint64_t>& layer_blob,
                           uint64_t n_expert, std::vector<uint8_t>& keep) {
    keep.assign(plan.size(), 0);
    if (!old.usable || old.offsets == nullptr || n_expert == 0) return 0;
    uint64_t kept = 0;
    for (size_t i = 0; i < plan.size(); ++i) {
        const uint64_t at = plan[i];
        if (at == kNoPlace || old.offsets[i] != at) continue;
        const size_t layer = i / (size_t) n_expert;
        if (layer >= layer_blob.size()) continue;
        const uint64_t b = layer_blob[layer];
        if (at > old.data_bytes || b > old.data_bytes - at) continue;
        keep[i] = 1;
        kept += b;
    }
    return kept;
}

/// The plan made sticky: the same experts as `plan` (the fresh plan of this start, in the order the profile ranked them),
/// but every one the kept copy holds stays at its old place, and the others go into the gaps the rest left (first fit, in
/// the fresh plan's order), then after the end.  A learned profile saved at every unload reorders the ranking a little,
/// and a GPU cache of another size moves a few experts between the card and RAM: the fresh plan then shifts nearly every
/// place, while this one keeps nearly all of them.  Returns the new data size, or 0 (the plan unchanged) when the old
/// copy is not usable or the sticky layout would need more than `limit` bytes.
inline uint64_t sticky_plan(const Existing& old, std::vector<uint64_t>& plan, const std::vector<uint64_t>& layer_blob,
                            uint64_t n_expert, uint64_t limit) {
    if (!old.usable || old.offsets == nullptr || n_expert == 0) return 0;
    struct Item { uint64_t at, bytes; size_t i; };
    std::vector<Item> kept, rest;
    for (size_t i = 0; i < plan.size(); ++i) {
        if (plan[i] == kNoPlace) continue;
        const size_t layer = i / (size_t) n_expert;
        if (layer >= layer_blob.size()) return 0;
        const uint64_t b = layer_blob[layer];
        const uint64_t at = old.offsets[i];
        if (at != kNoPlace && at <= old.data_bytes && b <= old.data_bytes - at) kept.push_back({at, b, i});
        else rest.push_back({plan[i], b, i});
    }
    std::sort(kept.begin(), kept.end(), [](const Item& a, const Item& b) { return a.at < b.at; });
    // the old table never overlaps; if it ever did, the later place goes to `rest` (copied again, never trusted)
    std::vector<Item> placed;
    uint64_t end = 0;
    for (const Item& k : kept) {
        if (!placed.empty() && k.at < placed.back().at + placed.back().bytes) { rest.push_back({plan[k.i], k.bytes, k.i}); continue; }
        placed.push_back(k);
        end = std::max(end, k.at + k.bytes);
    }
    std::sort(rest.begin(), rest.end(), [](const Item& a, const Item& b) { return a.at < b.at; });   // the fresh order
    struct Gap { uint64_t at, bytes; };
    std::vector<Gap> gaps;
    uint64_t at = 0;
    for (const Item& p : placed) {
        if (p.at > at) gaps.push_back({at, p.at - at});
        at = p.at + p.bytes;
    }
    std::vector<uint64_t> out = plan;
    for (const Item& p : placed) out[p.i] = p.at;
    for (const Item& r : rest) {
        bool done = false;
        for (Gap& g : gaps)
            if (g.bytes >= r.bytes) {
                out[r.i] = g.at;
                g.at += r.bytes;
                g.bytes -= r.bytes;
                done = true;
                break;
            }
        if (!done) {
            out[r.i] = end;
            end += r.bytes;
        }
        if (end > limit) return 0;
    }
    if (end > limit) return 0;
    plan.swap(out);
    return end;
}

/// An adaptive swap's bookkeeping in the shared table: `drop` before the expert's place is written, `set` after.
inline void drop(uint64_t* table, size_t i) {
    if (table != nullptr) store_word(table + i, kNoPlace);
}
inline void set(uint64_t* table, size_t i, uint64_t at) {
    if (table != nullptr) store_word(table + i, at);
}

}  // namespace strata::core::resident_keep
