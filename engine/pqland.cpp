// PARITYQL AND-moment executor (M1 repair R2-AND; guide ROUTE R2).
//
// Requested: parity (odd) counts c_y for detector subsets y (|y| <= 4). Exact identity:
//     c_y = sum over nonempty A subset of y of (-2)^(|A|-1) * m_A,   m_A = #shots in which every detector of A fired.
// The planner forms the subset closure T of the requested masks (every nonempty subset of every request) and computes
// m_A for every A in T inside a blocked executor:
//   |A| = 1 : popcount of the raw column;
//   |A| = 2 : AND of two raw columns (dense);
//   |A| >= 3: from a KEPT parent A \ {d} (a compacted list of the parent's nonzero 64-shot words in this block) and the
//            raw column of d — only the parent's nonzero words are touched. Among the |A| parents (all of them are in T
//            and kept), the executor picks, per block, the one with the fewest nonzero words (dynamic sparsest parent).
// Kept parents live in a per-thread arena for the current block only (block-major execution). With reuse = 0 every
// m_A is computed densely from its raw columns (the "conversion-only" ablation: same identity, no kept intermediates).
// Counts are integers; the conversion is exact in int64.
//
// Data layout as pqlexec.cpp: detector-major 64-shot words cols[d * W + w]; padding bits are zero and the last word is
// additionally masked with the tail mask.
#include <immintrin.h>
#include <omp.h>
#include <parallel/algorithm>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace {

#ifndef PQL_KMAXW
#define PQL_KMAXW 8
#endif
static_assert(PQL_KMAXW == 8 || PQL_KMAXW == 16, "PQL_KMAXW is 8 or 16");
constexpr int kMaxW = PQL_KMAXW;       // max mask weight: 8 (libpqland.so) or 16 (libpqland16.so, W4p on large K)
constexpr uint64_t kNone = 0x7FFFULL;  // detector ids < 32767 (15-bit key fields)

// Sort key of a detector set: weight in the top 8 bits, detectors big-endian in 15-bit fields (unused = kNone).
// Ascending key order = weight-major lexicographic order (the target order of the planner).
typedef unsigned __int128 u128;
#if PQL_KMAXW == 8
typedef u128 Key;
inline Key wkey(int w) { return (u128)(uint64_t)w << 120; }
inline int kweight(const Key& k) { return (int)(uint64_t)(k >> 120); }
inline Key tkey(const int32_t* d, int w) {
  u128 lex = 0;
  for (int i = 0; i < kMaxW; ++i) lex = (lex << 15) | (u128)(i < w ? (uint64_t)d[i] : kNone);
  return wkey(w) | lex;
}
inline int tdecode(const Key& k, int32_t* d) {
  const int w = kweight(k);
  for (int i = 0; i < kMaxW; ++i)
    d[i] = i < w ? (int32_t)(uint64_t)((k >> (15 * (kMaxW - 1 - i))) & (u128)kNone) : -1;
  return w;
}
#else
struct Key {  // hi: weight (bits 120..127) + fields 0..7; lo: fields 8..15
  u128 hi, lo;
  bool operator<(const Key& o) const { return hi < o.hi || (hi == o.hi && lo < o.lo); }
  bool operator==(const Key& o) const { return hi == o.hi && lo == o.lo; }
};
inline Key wkey(int w) { return Key{(u128)(uint64_t)w << 120, 0}; }
inline int kweight(const Key& k) { return (int)(uint64_t)(k.hi >> 120); }
inline Key tkey(const int32_t* d, int w) {
  u128 a = 0, b = 0;
  for (int i = 0; i < 8; ++i) a = (a << 15) | (u128)(i < w ? (uint64_t)d[i] : kNone);
  for (int i = 8; i < 16; ++i) b = (b << 15) | (u128)(i < w ? (uint64_t)d[i] : kNone);
  return Key{((u128)(uint64_t)w << 120) | a, b};
}
inline int tdecode(const Key& k, int32_t* d) {
  const int w = kweight(k);
  for (int i = 0; i < 8; ++i) d[i] = i < w ? (int32_t)(uint64_t)((k.hi >> (15 * (7 - i))) & (u128)kNone) : -1;
  for (int i = 8; i < 16; ++i) d[i] = i < w ? (int32_t)(uint64_t)((k.lo >> (15 * (15 - i))) & (u128)kNone) : -1;
  return w;
}
#endif
inline int64_t find_key(const std::vector<Key>& v, int64_t lo, int64_t hi, const Key& k) {
  auto it = std::lower_bound(v.begin() + lo, v.begin() + hi, k);
  return (it != v.begin() + hi && *it == k) ? (int64_t)(it - v.begin()) : -1;
}
int g_threads = 1;  // planner / store threads (pqland_set_threads)

inline uint64_t popcnt_and2_avx2(const uint64_t* a, const uint64_t* b, int64_t n) {
  const __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3,
                                          1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i low = _mm256_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256i x = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    __m256i lo = _mm256_and_si256(x, low);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low);
    __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
  }
  uint64_t c = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
               (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
  for (; i < n; ++i) c += (uint64_t)__builtin_popcountll(a[i] & b[i]);
  return c;
}

inline uint64_t popcnt_avx2(const uint64_t* a, int64_t n) {
  const __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3,
                                          1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i low = _mm256_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i lo = _mm256_and_si256(x, low);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low);
    __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
  }
  uint64_t c = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
               (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
  for (; i < n; ++i) c += (uint64_t)__builtin_popcountll(a[i]);
  return c;
}

struct Plan {
  int64_t N = 0, M = 0;
  // targets (subset closure), weight-major
  std::vector<int32_t> tw;            // weight
  std::vector<int32_t> td;            // dets, kMaxW per target
  std::vector<int32_t> keep_slot;     // slot id or -1
  std::vector<int32_t> par;           // weight >= 3: kMaxW candidate parent target ids (-1 unused)
  std::vector<int32_t> pmiss;         // missing detector for each candidate parent
  int32_t n_slots = 0;
  int64_t w_begin[kMaxW + 2] = {0};   // targets of weight w are [w_begin[w], w_begin[w+1])
  // conversion CSR: request m -> (target, coeff)
  std::vector<int64_t> cp;
  std::vector<int32_t> rd;  // request dets, kMaxW per request (-1 padded), sorted
  std::vector<int32_t> rwt; // request weight
  std::vector<int32_t> ct;
  std::vector<int64_t> cc;
};


inline __m256i popcnt256(__m256i x) {
  const __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3,
                                          1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i low = _mm256_set1_epi8(0x0f);
  __m256i lo = _mm256_and_si256(x, low);
  __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low);
  __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
  return _mm256_sad_epu8(cnt, _mm256_setzero_si256());
}

inline uint64_t hsum(__m256i acc) {
  return (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
         (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
}

// Harley-Seal popcount (carry-save adder tree over 16 vectors; Mula, Kurz, Lemire 2018) of f(0..nv-1), AVX2.
// g_hs = 1 selects it in every kernel below (B2 fused, trie route); 0 keeps the nibble-lookup popcount per vector.
int g_hs = 0;
inline void csa(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) {
  const __m256i u = _mm256_xor_si256(a, b);
  h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
  l = _mm256_xor_si256(u, c);
}
template <class F>
inline uint64_t hs_pop(F&& f, int64_t nv) {
  const __m256i z = _mm256_setzero_si256();
  __m256i total = z, ones = z, twos = z, fours = z, eights = z, sixteens, twosA, twosB, foursA, foursB, eightsA, eightsB;
  int64_t i = 0;
  for (; i + 16 <= nv; i += 16) {
    __m256i v0 = f(i), v1 = f(i + 1);
    csa(twosA, ones, ones, v0, v1);
    v0 = f(i + 2); v1 = f(i + 3);
    csa(twosB, ones, ones, v0, v1);
    csa(foursA, twos, twos, twosA, twosB);
    v0 = f(i + 4); v1 = f(i + 5);
    csa(twosA, ones, ones, v0, v1);
    v0 = f(i + 6); v1 = f(i + 7);
    csa(twosB, ones, ones, v0, v1);
    csa(foursB, twos, twos, twosA, twosB);
    csa(eightsA, fours, fours, foursA, foursB);
    v0 = f(i + 8); v1 = f(i + 9);
    csa(twosA, ones, ones, v0, v1);
    v0 = f(i + 10); v1 = f(i + 11);
    csa(twosB, ones, ones, v0, v1);
    csa(foursA, twos, twos, twosA, twosB);
    v0 = f(i + 12); v1 = f(i + 13);
    csa(twosA, ones, ones, v0, v1);
    v0 = f(i + 14); v1 = f(i + 15);
    csa(twosB, ones, ones, v0, v1);
    csa(foursB, twos, twos, twosA, twosB);
    csa(eightsB, fours, fours, foursA, foursB);
    csa(sixteens, eights, eights, eightsA, eightsB);
    total = _mm256_add_epi64(total, popcnt256(sixteens));
  }
  total = _mm256_slli_epi64(total, 4);
  total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256(eights), 3));
  total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256(fours), 2));
  total = _mm256_add_epi64(total, _mm256_slli_epi64(popcnt256(twos), 1));
  total = _mm256_add_epi64(total, popcnt256(ones));
  for (; i < nv; ++i) total = _mm256_add_epi64(total, popcnt256(f(i)));
  return hsum(total);
}

// Register-fused popcount of (c0 OP c1 OP ... c_{WT-1}) over n words, no intermediate store. OP 0 = XOR, 1 = AND.
// The last word (if tail_last) is masked with `tail`.
template <int OP, int WT>
inline uint64_t fused(const uint64_t* const* c, int64_t n, bool tail_last, uint64_t tail) {
  const int64_t m = n - (tail_last ? 1 : 0);
  int64_t i = 0;
  uint64_t s;
  if (g_hs) {
    const int64_t nv = m / 4;
    s = hs_pop([&](int64_t v) {
      __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[0] + 4 * v));
      for (int j = 1; j < WT; ++j) {
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[j] + 4 * v));
        x = OP == 0 ? _mm256_xor_si256(x, y) : _mm256_and_si256(x, y);
      }
      return x;
    }, nv);
    i = nv * 4;
  } else {
    __m256i acc = _mm256_setzero_si256();
    for (; i + 4 <= m; i += 4) {
      __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[0] + i));
      for (int j = 1; j < WT; ++j) {
        __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[j] + i));
        x = OP == 0 ? _mm256_xor_si256(x, y) : _mm256_and_si256(x, y);
      }
      acc = _mm256_add_epi64(acc, popcnt256(x));
    }
    s = hsum(acc);
  }
  for (; i < n; ++i) {
    uint64_t x = c[0][i];
    for (int j = 1; j < WT; ++j) x = OP == 0 ? (x ^ c[j][i]) : (x & c[j][i]);
    if (tail_last && i == n - 1) x &= tail;
    s += (uint64_t)__builtin_popcountll(x);
  }
  return s;
}

template <int OP>
inline uint64_t fused_w(const uint64_t* const* c, int w, int64_t n, bool tl, uint64_t tail) {
  switch (w) {
    case 1: return fused<OP, 1>(c, n, tl, tail);
    case 2: return fused<OP, 2>(c, n, tl, tail);
    case 3: return fused<OP, 3>(c, n, tl, tail);
    case 4: return fused<OP, 4>(c, n, tl, tail);
    case 5: return fused<OP, 5>(c, n, tl, tail);
    case 6: return fused<OP, 6>(c, n, tl, tail);
    case 7: return fused<OP, 7>(c, n, tl, tail);
    case 8: return fused<OP, 8>(c, n, tl, tail);
    case 9: return fused<OP, 9>(c, n, tl, tail);
    case 10: return fused<OP, 10>(c, n, tl, tail);
    case 11: return fused<OP, 11>(c, n, tl, tail);
    case 12: return fused<OP, 12>(c, n, tl, tail);
    case 13: return fused<OP, 13>(c, n, tl, tail);
    case 14: return fused<OP, 14>(c, n, tl, tail);
    case 15: return fused<OP, 15>(c, n, tl, tail);
    default: return fused<OP, kMaxW>(c, n, tl, tail);
  }
}

// LUTs for 4-lane 64-bit compaction: permutation (8 x 32-bit indices) and packed lane offsets (4 x uint16).
struct CompactLUT {
  __m256i perm[16];
  uint64_t offs[16];
  CompactLUT() {
    for (int m = 0; m < 16; ++m) {
      int32_t idx[8] = {0, 1, 0, 1, 0, 1, 0, 1};
      uint64_t o = 0;
      int k = 0;
      for (int l = 0; l < 4; ++l)
        if (m >> l & 1) {
          idx[2 * k] = 2 * l;
          idx[2 * k + 1] = 2 * l + 1;
          o |= (uint64_t)l << (16 * k);
          ++k;
        }
      perm[m] = _mm256_setr_epi32(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7]);
      offs[m] = o;
    }
  }
};
const CompactLUT kLUT;

// AND of two columns over n words with compaction of the nonzero words into (v, ix). Needs 4 words of slack in v and
// ix. Returns the number of entries; adds the popcount to *s.
inline int32_t and2_compact(const uint64_t* a, const uint64_t* b, int64_t n, bool tl, uint64_t tail, uint64_t* v,
                            uint16_t* ix, uint64_t* s) {
  const int64_t m = n - (tl ? 1 : 0);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  int64_t i = 0;
  const __m256i zero = _mm256_setzero_si256();
  for (; i + 4 <= m; i += 4) {
    __m256i x = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                 _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    acc = _mm256_add_epi64(acc, popcnt256(x));
    int mk = (~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(x, zero)))) & 0xF;
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + k), _mm256_permutevar8x32_epi32(x, kLUT.perm[mk]));
    uint64_t o = kLUT.offs[mk] + (uint64_t)i * 0x0001000100010001ULL;
    std::memcpy(ix + k, &o, 8);
    k += __builtin_popcount(mk);
  }
  uint64_t c = hsum(acc);
  for (; i < n; ++i) {
    uint64_t x = a[i] & b[i];
    if (tl && i == n - 1) x &= tail;
    v[k] = x;
    ix[k] = (uint16_t)i;
    k += (x != 0);
    c += (uint64_t)__builtin_popcountll(x);
  }
  *s += c;
  return k;
}

}  // namespace

extern "C" {

// masks: M x maxw int32, each row sorted ascending, padded with -1 (an all -1 row = the empty mask, count 0).
// Returns nullptr on error (weight > 4, detector >= min(N, 65535)). err_out[0] gets the error code.
// closure = 0: only the request list (for the B2 kernels; no subset closure, no parents, no conversion).
// Planner (parallel, sort-based; replaces the hash-map closure of attempt 1 - same targets, same order, same
// conversion; keep_slot numbered in target order, which pqland_select renumbers anyway).
void* pqland_plan(const int32_t* masks, int64_t M, int32_t maxw, int64_t N, int32_t* err_out, int32_t closure) {
  *err_out = 0;
  if (N >= (int64_t)kNone || maxw > kMaxW) { *err_out = -1; return nullptr; }
  const int nt = g_threads > 0 ? g_threads : 1;
  auto* P = new Plan();
  P->N = N;
  P->M = M;
  P->rd.assign(M * kMaxW, -1);
  P->rwt.assign(M, 0);
  std::atomic<int> bad{0};
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t m = 0; m < M; ++m) {
    int w = 0;
    int32_t d[kMaxW];
    std::fill(d, d + kMaxW, -1);
    for (int j = 0; j < maxw; ++j) {
      int32_t v = masks[m * maxw + j];
      if (v < 0) continue;
      if (w >= kMaxW || v >= N) { bad.store(1, std::memory_order_relaxed); break; }
      d[w++] = v;
    }
    std::sort(d, d + w);
    for (int j = 0; j < kMaxW; ++j) P->rd[m * kMaxW + j] = d[j];
    P->rwt[m] = w;
  }
  if (bad.load()) { *err_out = -2; delete P; return nullptr; }
  P->cp.assign(M + 1, 0);
  for (int w = 0; w <= kMaxW + 1; ++w) P->w_begin[w] = 0;
  if (!closure) return P;
  // every nonempty subset of every request, in request order (this is also the conversion's term order)
  for (int64_t m = 0; m < M; ++m) P->cp[m + 1] = P->cp[m] + (1 << P->rwt[m]) - 1;
  const int64_t NK = P->cp[M];
  std::vector<Key> keys(NK);
  P->cc.resize(NK);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t m = 0; m < M; ++m) {
    const int w = P->rwt[m];
    const int32_t* d = &P->rd[m * kMaxW];
    int64_t j = P->cp[m];
    for (int s = 1; s < (1 << w); ++s) {
      int32_t sub[kMaxW];
      int k = 0;
      for (int i = 0; i < w; ++i)
        if (s >> i & 1) sub[k++] = d[i];
      keys[j] = tkey(sub, k);
      P->cc[j] = (k & 1) ? (1LL << (k - 1)) : -(1LL << (k - 1));  // (-2)^(k-1)
      ++j;
    }
  }
  std::vector<Key> uq(keys);
  if (nt > 1) __gnu_parallel::sort(uq.begin(), uq.end()); else std::sort(uq.begin(), uq.end());
  uq.erase(std::unique(uq.begin(), uq.end()), uq.end());
  const int64_t T = (int64_t)uq.size();
  P->tw.resize(T);
  P->td.resize(T * kMaxW);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t t = 0; t < T; ++t) P->tw[t] = tdecode(uq[t], &P->td[t * kMaxW]);
  for (int w = 1; w <= kMaxW; ++w)
    P->w_begin[w] = (int64_t)(std::lower_bound(uq.begin(), uq.end(), wkey(w)) - uq.begin());
  P->w_begin[kMaxW + 1] = T;
  // parents of weight >= 3 targets (every one is in T: the closure is subset-closed)
  P->keep_slot.assign(T, -1);
  P->par.assign(T * kMaxW, -1);
  P->pmiss.assign(T * kMaxW, -1);
  std::vector<uint8_t> isp(T, 0);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t t = P->w_begin[3]; t < T; ++t) {
    const int w = P->tw[t];
    const int32_t* d = &P->td[t * kMaxW];
    for (int j = 0; j < w; ++j) {
      int32_t sub[kMaxW];
      int k = 0;
      for (int i = 0; i < w; ++i)
        if (i != j) sub[k++] = d[i];
      const int64_t pid = find_key(uq, P->w_begin[w - 1], P->w_begin[w], tkey(sub, k));
      P->par[t * kMaxW + j] = (int32_t)pid;
      P->pmiss[t * kMaxW + j] = d[j];
      __atomic_store_n(&isp[pid], (uint8_t)1, __ATOMIC_RELAXED);
    }
  }
  for (int64_t t = 0; t < T; ++t)
    if (isp[t]) P->keep_slot[t] = P->n_slots++;
  // conversion CSR: term j of request m -> target id of keys[j]
  P->ct.resize(NK);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t j = 0; j < NK; ++j) {
    const int w = kweight(keys[j]);
    P->ct[j] = (int32_t)find_key(uq, P->w_begin[w], P->w_begin[w + 1], keys[j]);
  }
  return P;
}

void pqland_free(void* p) { delete static_cast<Plan*>(p); }

// info: [targets, kept slots, targets of weight 1..4, conversion terms]
void pqland_info(void* p, int64_t* info) {
  auto* P = static_cast<Plan*>(p);
  info[0] = (int64_t)P->tw.size();
  info[1] = P->n_slots;
  for (int w = 1; w <= kMaxW; ++w) info[1 + w] = P->w_begin[w + 1] - P->w_begin[w];
  info[2 + kMaxW] = (int64_t)P->ct.size();
}

// reuse: 1 = kept compacted parents (the repair); 0 = every m_A dense from raw columns, register-fused (ablation:
// "conversion only", same identity, no kept intermediates).
// out: parity counts per request (M); mout (nullable): AND counts per target (T).
// stats: [secs_exec, secs_convert, peak_arena_bytes_per_thread, touched_parent_words]
// known (nullable): per target, 1 = its AND count is supplied in known_m (requested natively at an earlier level and
// kept as a scalar result); such targets are computed only when kept as a parent column (result-level sharing).
int pqland_exec(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                int32_t reuse, int64_t* out, uint64_t* mout, double* stats, const uint8_t* known,
                const uint64_t* known_m) {
  auto* P = static_cast<Plan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0 || block_words > 65000) return -1;
  const int64_t T = (int64_t)P->tw.size();
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int nt = threads > 0 ? threads : 1;
  std::vector<std::vector<uint64_t>> part(nt);
  std::vector<int64_t> peak(nt, 0), touched(nt, 0);
  const int64_t S = P->n_slots;
  auto t0 = std::chrono::steady_clock::now();
  // reuse == 2 (repair attempt 10, D2a): prefix-DFS order of the targets and subtree ends (charged)
  std::vector<int32_t> dfs, send;
  std::vector<uint8_t> inner;
  if (reuse == 2) {
    dfs.resize(T);
    for (int64_t t = 0; t < T; ++t) dfs[t] = (int32_t)t;
    auto lexless = [&](int32_t a, int32_t b) {
      const int32_t* x = &P->td[(int64_t)a * kMaxW];
      const int32_t* y = &P->td[(int64_t)b * kMaxW];
      for (int j = 0; j < kMaxW; ++j)
        if (x[j] != y[j]) return x[j] < y[j];  // -1 padding first: a prefix precedes its extensions
      return false;
    };
    if (nt > 1) __gnu_parallel::sort(dfs.begin(), dfs.end(), lexless); else std::sort(dfs.begin(), dfs.end(), lexless);
    send.assign(T, (int32_t)T);
    inner.assign(T, 0);
    std::vector<int32_t> st;
    for (int64_t p = 0; p < T; ++p) {
      const int w = P->tw[dfs[p]];
      while (!st.empty() && P->tw[dfs[st.back()]] >= w) { send[st.back()] = (int32_t)p; st.pop_back(); }
      if (p + 1 < T && P->tw[dfs[p + 1]] == w + 1) inner[p] = 1;
      st.push_back((int32_t)p);
    }
  }
#pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    part[tid].assign(T, 0);
    uint64_t* cnt = part[tid].data();
    if (reuse == 2) {
      // live-parent stack: level w holds the compacted block bitmap of the open weight-w node
      std::vector<std::vector<uint64_t>> lv(kMaxW + 1, std::vector<uint64_t>(block_words + 8));
      std::vector<std::vector<uint16_t>> li(kMaxW + 1, std::vector<uint16_t>(block_words + 8));
      std::vector<int32_t> ln(kMaxW + 1, 0);
      int64_t tch = 0;
#pragma omp for schedule(dynamic, 1)
      for (int64_t b = 0; b < nblocks; ++b) {
        const int64_t w0 = b * block_words;
        const int64_t nw = std::min(block_words, W - w0);
        const bool last = (w0 + nw == W);
        auto col = [&](int32_t d) { return cols + (int64_t)d * W + w0; };
        const uint64_t* dense1 = nullptr;
        for (int64_t p = 0; p < T; ++p) {
          const int32_t t = dfs[p];
          const int w = P->tw[t];
          const int32_t* d = &P->td[(int64_t)t * kMaxW];
          const bool kn = known && known[t];
          if (w == 1) {
            dense1 = col(d[0]);
            if (!inner[p]) { if (!kn) { const uint64_t* c[1] = {dense1}; cnt[t] += fused<1, 1>(c, nw, last, tail); } continue; }
            const uint64_t* c[1] = {dense1};
            const uint64_t s = fused<1, 1>(c, nw, last, tail);
            if (!kn) cnt[t] += s;
            if (s == 0) p = send[p] - 1;  // empty column on this block: every superset is zero here
            continue;
          }
          if (w == 2) {
            const uint64_t* c[2] = {dense1, col(d[1])};
            if (!inner[p]) { if (!kn) cnt[t] += fused<1, 2>(c, nw, last, tail); continue; }
            uint64_t s = 0;
            ln[2] = and2_compact(c[0], c[1], nw, last, tail, lv[2].data(), li[2].data(), &s);
            if (!kn) cnt[t] += s;
            if (ln[2] == 0) p = send[p] - 1;
            continue;
          }
          const uint64_t* pv = lv[w - 1].data();
          const uint16_t* pi = li[w - 1].data();
          const int32_t bl = ln[w - 1];
          const uint64_t* cd = col(d[w - 1]);
          tch += bl;
          if (!inner[p]) {
            if (kn) continue;
            uint64_t s = 0;
            for (int32_t e = 0; e < bl; ++e) s += (uint64_t)__builtin_popcountll(pv[e] & cd[pi[e]]);
            cnt[t] += s;
            continue;
          }
          uint64_t* v = lv[w].data();
          uint16_t* ix = li[w].data();
          int32_t n = 0;
          uint64_t s = 0;
          for (int32_t e = 0; e < bl; ++e) {
            const uint64_t x = pv[e] & cd[pi[e]];
            v[n] = x;
            ix[n] = pi[e];
            n += (x != 0);
            s += (uint64_t)__builtin_popcountll(x);
          }
          ln[w] = n;
          if (!kn) cnt[t] += s;
          if (n == 0) p = send[p] - 1;
        }
      }
      touched[tid] = tch;
    } else {
    // arena (bump-allocated per block): slot s holds alen[s] entries (word, word index) starting at aoff[s]
    std::vector<uint64_t> aval(reuse ? (size_t)block_words * 64 + 8 : 0);
    std::vector<uint16_t> aidx(aval.size());
    std::vector<int64_t> aoff(reuse ? S : 0);
    std::vector<int32_t> alen(reuse ? S : 0);
    auto reserve = [&](int64_t pos, int64_t n) {
      if ((size_t)(pos + n + 8) > aval.size()) {
        size_t cap = std::max(aval.size() * 2, (size_t)(pos + n + 8));
        aval.resize(cap);
        aidx.resize(cap);
      }
    };
    std::vector<uint64_t> tmp(block_words);
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      auto col = [&](int32_t d) { return cols + (int64_t)d * W + w0; };
      int64_t used = 0;  // arena entries in use in this block (bump pointer)
      // weight 1 (raw columns are never stored; a known single needs no work)
      for (int64_t t = P->w_begin[1]; t < P->w_begin[2]; ++t) {
        if (known && known[t]) continue;
        const uint64_t* c[1] = {col(P->td[t * kMaxW])};
        cnt[t] += fused<1, 1>(c, nw, last, tail);
      }
      // weight 2 (dense; compacted when kept)
      for (int64_t t = P->w_begin[2]; t < P->w_begin[3]; ++t) {
        const uint64_t* c[2] = {col(P->td[t * kMaxW]), col(P->td[t * kMaxW + 1])};
        const int32_t slot = reuse ? P->keep_slot[t] : -1;
        if (slot < 0 && known && known[t]) continue;
        if (slot < 0) {
          cnt[t] += fused<1, 2>(c, nw, last, tail);
        } else {
          reserve(used, nw);
          aoff[slot] = used;
          uint64_t s = 0;
          int32_t n = and2_compact(c[0], c[1], nw, last, tail, aval.data() + used, aidx.data() + used, &s);
          alen[slot] = n;
          used += n;
          cnt[t] += s;
        }
      }
      // weight >= 3
      for (int64_t t = P->w_begin[3]; t < T; ++t) {
        const int w = P->tw[t];
        const int32_t slot = reuse ? P->keep_slot[t] : -1;
        if (slot < 0 && known && known[t]) continue;
        if (!reuse) {
          const uint64_t* c[kMaxW];
          for (int j = 0; j < w; ++j) c[j] = col(P->td[t * kMaxW + j]);
          cnt[t] += fused_w<1>(c, w, nw, last, tail);
          continue;
        }
        // dynamic sparsest KEPT parent; dense from raw columns if none is kept
        int best = -1;
        int32_t bl = 0;
        for (int j = 0; j < w; ++j) {
          const int32_t ks = P->keep_slot[P->par[t * kMaxW + j]];
          if (ks < 0) continue;
          if (best < 0 || alen[ks] < bl) { bl = alen[ks]; best = j; }
        }
        if (best < 0 && slot < 0) {
          const uint64_t* c[kMaxW];
          for (int j = 0; j < w; ++j) c[j] = col(P->td[t * kMaxW + j]);
          cnt[t] += fused_w<1>(c, w, nw, last, tail);
          continue;
        }
        if (best < 0) {  // kept but no kept parent: dense AND into a temporary, then compact
          tmp.assign(nw, ~0ULL);
          for (int j = 0; j < w; ++j) {
            const uint64_t* cj = col(P->td[t * kMaxW + j]);
            for (int64_t i = 0; i < nw; ++i) tmp[i] &= cj[i];
          }
          if (last) tmp[nw - 1] &= tail;
          reserve(used, nw);
          aoff[slot] = used;
          int32_t n = 0;
          uint64_t s = 0;
          for (int64_t i = 0; i < nw; ++i) {
            aval[used + n] = tmp[i];
            aidx[used + n] = (uint16_t)i;
            n += (tmp[i] != 0);
            s += (uint64_t)__builtin_popcountll(tmp[i]);
          }
          alen[slot] = n;
          used += n;
          cnt[t] += s;
          continue;
        }
        const int32_t ps = P->keep_slot[P->par[t * kMaxW + best]];
        if (slot >= 0) reserve(used, bl);  // may reallocate: take parent pointers after this
        const uint64_t* pv = aval.data() + aoff[ps];
        const uint16_t* pi = aidx.data() + aoff[ps];
        const uint64_t* cd = col(P->pmiss[t * kMaxW + best]);
        touched[tid] += bl;
        uint64_t s = 0;
        if (slot < 0) {
          for (int32_t e = 0; e < bl; ++e) s += (uint64_t)__builtin_popcountll(pv[e] & cd[pi[e]]);
        } else {
          aoff[slot] = used;
          uint64_t* v = aval.data() + used;
          uint16_t* ix = aidx.data() + used;
          int32_t n = 0;
          for (int32_t e = 0; e < bl; ++e) {
            uint64_t x = pv[e] & cd[pi[e]];
            v[n] = x;
            ix[n] = pi[e];
            n += (x != 0);
            s += (uint64_t)__builtin_popcountll(x);
          }
          alen[slot] = n;
          used += n;
        }
        cnt[t] += s;
      }
      if (used > peak[tid]) peak[tid] = used;
    }
    }  // reuse != 2
  }
  auto t1 = std::chrono::steady_clock::now();
  std::vector<uint64_t> m(T, 0);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t t = 0; t < T; ++t) {
    uint64_t v = 0;
    for (int i = 0; i < nt; ++i) v += part[i][t];
    m[t] = (known && known[t]) ? known_m[t] : v;
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t r = 0; r < P->M; ++r) {
    int64_t c = 0;
    for (int64_t j = P->cp[r]; j < P->cp[r + 1]; ++j) c += P->cc[j] * (int64_t)m[P->ct[j]];
    out[r] = c;
  }
  if (mout) std::memcpy(mout, m.data(), T * sizeof(uint64_t));
  auto t2 = std::chrono::steady_clock::now();
  stats[0] = std::chrono::duration<double>(t1 - t0).count();
  stats[1] = std::chrono::duration<double>(t2 - t1).count();
  int64_t pk = 0, tc = 0;
  for (int i = 0; i < nt; ++i) { pk = std::max(pk, peak[i]); tc += touched[i]; }
  stats[2] = (double)pk * 10.0;  // 8 B word + 2 B index per entry
  stats[3] = (double)tc;
  return 0;
}

// B2-fused (a no-sharing executor variant, given to B2 under N8): parity of each request computed directly as a
// register-fused XOR of its raw columns + popcount, block-major, requests in `order` (nullable = plan order).
// op 0 = XOR parity (the workload), 1 = AND count of the request's detectors.
int pqlb2_fused(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                const int32_t* order, int32_t op, int64_t* out, double* secs) {
  auto* P = static_cast<Plan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  const int64_t M = P->M;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int nt = threads > 0 ? threads : 1;
  // worker-local first-touch initialization and a parallel reduction (as PQL's kernels)
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<uint64_t>> part(nt);
#pragma omp parallel num_threads(nt)
  {
    part[omp_get_thread_num()].assign(M, 0);
    uint64_t* cnt = part[omp_get_thread_num()].data();
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      for (int64_t q = 0; q < M; ++q) {
        const int64_t r = order ? order[q] : q;
        const int w = P->rwt[r];
        if (w == 0) continue;
        const uint64_t* c[kMaxW];
        for (int j = 0; j < w; ++j) c[j] = cols + (int64_t)P->rd[r * kMaxW + j] * W + w0;
        cnt[r] += op == 0 ? fused_w<0>(c, w, nw, last, tail) : fused_w<1>(c, w, nw, last, tail);
      }
    }
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t r = 0; r < M; ++r) {
    uint64_t s = 0;
    for (int i = 0; i < nt; ++i) s += part[i][r];
    out[r] = (int64_t)s;
  }
  secs[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Prefix-trie XOR route (column-level sharing for parity requests). Each request y (detectors ascending) is read as
// the sequence r = (y[w-1], ..., y[0]); requests are sorted lexicographically by r, so a request's trie ancestors
// (the suffixes of y) come right before it in a depth-first walk. Per shot block, the walk keeps a stack of at most
// kMaxW block buffers: the column of node r[0..t] is the column of r[0..t-1] XOR one raw column. A request whose
// sequence shares its first `lcp` entries with the previous request costs w - lcp column XORs (B2: w column reads);
// ancestors that were not requested are built (XOR only, no popcount). Exact: same XOR, same popcount, same tail mask.
inline uint64_t xor_pop(const uint64_t* a, const uint64_t* b, uint64_t* dst, int64_t n, bool tail_last,
                        uint64_t tail) {
  const int64_t m = n - (tail_last ? 1 : 0);
  __m256i acc = _mm256_setzero_si256();
  int64_t i = 0;
  if (g_hs) {
    const int64_t nv = m / 4;
    uint64_t h;
    if (dst)
      h = hs_pop([&](int64_t v) {
        __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * v)),
                                     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4 * v)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4 * v), x);
        return x;
      }, nv);
    else
      h = hs_pop([&](int64_t v) {
        return _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * v)),
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4 * v)));
      }, nv);
    i = nv * 4;
    for (; i < n; ++i) {
      uint64_t x = a[i] ^ b[i];
      if (dst) dst[i] = x;
      if (tail_last && i == n - 1) x &= tail;
      h += (uint64_t)__builtin_popcountll(x);
    }
    return h;
  }
  if (dst) {
    for (; i + 4 <= m; i += 4) {
      __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), x);
      acc = _mm256_add_epi64(acc, popcnt256(x));
    }
  } else {
    for (; i + 4 <= m; i += 4) {
      __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
      acc = _mm256_add_epi64(acc, popcnt256(x));
    }
  }
  uint64_t s = hsum(acc);
  for (; i < n; ++i) {
    uint64_t x = a[i] ^ b[i];
    if (dst) dst[i] = x;
    if (tail_last && i == n - 1) x &= tail;
    s += (uint64_t)__builtin_popcountll(x);
  }
  return s;
}

inline void xor_store(const uint64_t* a, const uint64_t* b, uint64_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
  for (; i < n; ++i) dst[i] = a[i] ^ b[i];
}

inline uint64_t pop_tail(const uint64_t* a, int64_t n, bool tail_last, uint64_t tail) {
  const int64_t m = n - (tail_last ? 1 : 0);
  uint64_t s;
  if (g_hs) {
    const int64_t nv = m / 4;
    s = hs_pop([&](int64_t v) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * v)); }, nv);
    for (int64_t i = nv * 4; i < m; ++i) s += (uint64_t)__builtin_popcountll(a[i]);
  } else {
    s = popcnt_avx2(a, m);
  }
  if (tail_last) s += (uint64_t)__builtin_popcountll(a[n - 1] & tail);
  return s;
}

// Sequence key: fields r[0..] big-endian as (detector + 1) in 15 bits, unused = 0, so a prefix sorts before its
// extensions (lexicographic order of r).
inline Key seq_key(const int32_t* r, int w) {
#if PQL_KMAXW == 8
  u128 a = 0;
  for (int i = 0; i < 8; ++i) a = (a << 15) | (u128)(i < w ? (uint64_t)(r[i] + 1) : 0ULL);
  return a;
#else
  u128 a = 0, b = 0;
  for (int i = 0; i < 8; ++i) a = (a << 15) | (u128)(i < w ? (uint64_t)(r[i] + 1) : 0ULL);
  for (int i = 8; i < 16; ++i) b = (b << 15) | (u128)(i < w ? (uint64_t)(r[i] + 1) : 0ULL);
  return Key{a, b};
#endif
}

struct TriePlan {  // the walk program, in walk order
  int64_t M = 0, N = 0;
  std::vector<int32_t> pw, plcp, pseq, pidx;
  std::vector<uint8_t> pstore, pdup;
  int64_t xors = 0, reads = 0, distinct = 0, loads = 0;
};

extern "C" {

// Planning. masks: M x maxw int32 (-1 padded; any detector order within a row), detectors < N. st[0] planning secs,
// st[2] column XORs per block (sum of w - lcp over distinct requests, incl. built ancestors), st[3] B2's column reads
// per block (sum of w), st[4] distinct requests, st[5] raw column loads per block (XORs, plus one when the parent is a
// single raw column). Returns a handle (nullptr on bad input; *err set).
void* pqltrie_plan(const int32_t* masks, int64_t M, int32_t maxw, int64_t N, int32_t threads, double* st,
                   int32_t* err) {
  *err = 0;
  if (maxw > kMaxW || N >= (int64_t)kNone) { *err = -1; return nullptr; }
  const int nt = threads > 0 ? threads : 1;
  auto t0 = std::chrono::steady_clock::now();
  // planning: per-request reversed sequence and key, parallel sort, lcp with the previous entry
  std::vector<std::pair<Key, int32_t>> e(M);
  std::vector<int32_t> rw(M);
  int bad = 0;
#pragma omp parallel for num_threads(nt) schedule(static) reduction(| : bad)
  for (int64_t m = 0; m < M; ++m) {
    int32_t d[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw; ++j)
      if (masks[m * maxw + j] >= 0) d[w++] = masks[m * maxw + j];
    std::sort(d, d + w);
    for (int j = 0; j < w; ++j)
      if (d[j] >= N) bad = 1;
    int32_t r[kMaxW];
    for (int j = 0; j < w; ++j) r[j] = d[w - 1 - j];
    e[m] = {seq_key(r, w), (int32_t)m};
    rw[m] = w;
  }
  if (bad) { *err = -2; return nullptr; }
  __gnu_parallel::sort(e.begin(), e.end(), [](const std::pair<Key, int32_t>& a, const std::pair<Key, int32_t>& b) {
    return a.first < b.first;
  });
  // program in walk order
  auto* T = new TriePlan;
  T->M = M;
  T->N = N;
  auto& pw = T->pw; auto& plcp = T->plcp; auto& pseq = T->pseq; auto& pidx = T->pidx;
  auto& pstore = T->pstore; auto& pdup = T->pdup;
  pw.resize(M); plcp.resize(M); pseq.resize((size_t)M * kMaxW); pidx.resize(M); pstore.resize(M); pdup.resize(M);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t j = 0; j < M; ++j) {
    const int32_t m = e[j].second;
    const int w = rw[m];
    pidx[j] = m;
    pw[j] = w;
    int32_t d[kMaxW];
    int c = 0;
    for (int t = 0; t < maxw; ++t)
      if (masks[(int64_t)m * maxw + t] >= 0) d[c++] = masks[(int64_t)m * maxw + t];
    std::sort(d, d + c);
    for (int t = 0; t < w; ++t) pseq[j * kMaxW + t] = d[w - 1 - t];
  }
  int64_t xors = 0, reads = 0, distinct = 0, loads = 0;
#pragma omp parallel for num_threads(nt) schedule(static) reduction(+ : xors, reads, distinct, loads)
  for (int64_t j = 0; j < M; ++j) {
    int l = 0;
    if (j > 0) {
      const int lim = std::min(pw[j], pw[j - 1]);
      while (l < lim && pseq[j * kMaxW + l] == pseq[(j - 1) * kMaxW + l]) ++l;
    }
    plcp[j] = l;
    pdup[j] = (j > 0 && l == pw[j] && pw[j - 1] == pw[j]) ? 1 : 0;
    if (!pdup[j]) {
      xors += pw[j] - l;
      // raw column loads: a parent at depth 0 is itself a raw column (lcp == 1 saves nothing over B2)
      loads += pw[j] - l + ((l == 1 && pw[j] >= 2) ? 1 : 0);
      ++distinct;
    }
    reads += pw[j];
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t j = 0; j < M; ++j) {
    // keep the node's column when the next distinct entry extends it (or duplicates it)
    pstore[j] = (j + 1 < M && plcp[j + 1] >= pw[j]) ? 1 : 0;
  }
  T->xors = xors; T->reads = reads; T->distinct = distinct; T->loads = loads;
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st[2] = (double)xors;
  st[3] = (double)reads;
  st[4] = (double)distinct;
  st[5] = (double)loads;
  return T;
}

void pqltrie_free(void* p) { delete static_cast<TriePlan*>(p); }

// Execution. cols: N x W (detector-major). out: M counts in request order. st[1] execution secs.
int pqltrie_exec(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                 int64_t* out, double* st) {
  auto* T = static_cast<TriePlan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  const int nt = threads > 0 ? threads : 1;
  const int64_t M = T->M;
  const auto& pw = T->pw; const auto& plcp = T->plcp; const auto& pseq = T->pseq; const auto& pidx = T->pidx;
  const auto& pstore = T->pstore; const auto& pdup = T->pdup;
  auto t1 = std::chrono::steady_clock::now();
  // execution: shot blocks in parallel; per thread a stack of kMaxW block buffers and partial counts
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  std::vector<std::vector<uint64_t>> part(nt);
#pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    part[tid].assign(M, 0);
    uint64_t* cnt = part[tid].data();
    std::vector<uint64_t> buf((size_t)kMaxW * block_words + 4);
    const uint64_t* ptr[kMaxW];
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      for (int64_t j = 0; j < M; ++j) {
        if (pdup[j]) continue;
        const int w = pw[j];
        if (w == 0) continue;
        const int32_t* r = &pseq[j * kMaxW];
        for (int t = plcp[j]; t < w - 1; ++t) {  // ancestors on the path (built, not counted)
          const uint64_t* col = cols + (int64_t)r[t] * W + w0;
          if (t == 0) {
            ptr[0] = col;
          } else {
            uint64_t* dst = buf.data() + (size_t)t * block_words;
            xor_store(ptr[t - 1], col, dst, nw);
            ptr[t] = dst;
          }
        }
        const int t = w - 1;
        const uint64_t* col = cols + (int64_t)r[t] * W + w0;
        if (t == 0) {
          ptr[0] = col;
          cnt[j] += pop_tail(col, nw, last, tail);
        } else if (pstore[j]) {
          uint64_t* dst = buf.data() + (size_t)t * block_words;
          cnt[j] += xor_pop(ptr[t - 1], col, dst, nw, last, tail);
          ptr[t] = dst;
        } else {
          cnt[j] += xor_pop(ptr[t - 1], col, nullptr, nw, last, tail);
        }
      }
    }
  }
  // reduce in walk order, then scatter (duplicates copy the previous entry)
  std::vector<uint64_t> tot(M, 0);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t j = 0; j < M; ++j) {
    uint64_t s = 0;
    for (int i = 0; i < nt; ++i) s += part[i][j];
    tot[j] = s;
  }
  for (int64_t j = 1; j < M; ++j)
    if (pdup[j]) tot[j] = tot[j - 1];
  for (int64_t j = 0; j < M; ++j) out[pidx[j]] = (int64_t)tot[j];
  st[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  return 0;
}

// Repair attempt 20 (d), prereg/M2.md F7 (design review): group-parallel trie walk. The walk-order program is cut at
// complete roots (plcp == 0: a new reversed-sequence first detector, no prefix shared with the previous entry) and
// consecutive small roots are packed into groups whose footprint estimate 50 M_g + 8 b (D_g + d_g) stays within
// gbytes and whose work stays within total / (4 nt). Threads take whole groups (dynamic) and stream all W words of
// a group in blocks of block_words, so each group's metadata, counters and column slices are reused from private
// cache. Every output belongs to one group: counts accumulate in a thread-local segment and are written once (no
// per-thread M-entry arrays, no reduction). Exactness: the same per-block walk as pqltrie_exec within a group (a group
// starts at a root, so no prefix state crosses groups; the retention look-ahead never retains across a root).
// share = 0: the grouped no-sharing evaluator (B2's register-fused XOR of each request's raw columns, the same
// groups and schedule). st[0] grouping secs, st[1] execution secs (incl. scatter), st[2] groups, st[3] largest group's
// share of the estimated work, st[4] share of the work in groups over the footprint budget, st[5] sum_g D_g (upper
// bound) / distinct columns of the call.
int64_t g_gchunk = 0;  // groups per scheduling chunk (0 = auto: G / (16 nt); 1 = the P4 prototype)
void pqltrie_set_gchunk(int64_t c) { g_gchunk = c; }

int pqltrie_exec_grouped(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                         double gbytes, int32_t share, int64_t* out, double* st) {
  auto* T = static_cast<TriePlan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  const int nt = threads > 0 ? threads : 1;
  const int64_t M = T->M;
  const auto& pw = T->pw; const auto& plcp = T->plcp; const auto& pseq = T->pseq; const auto& pidx = T->pidx;
  const auto& pstore = T->pstore; const auto& pdup = T->pdup;
  auto t0 = std::chrono::steady_clock::now();
  // roots: [rs[i], rs[i+1]); work = column XORs (w - lcp) + 1 finalisation per distinct output; D = new raw columns
  std::vector<int64_t> rs;
  std::vector<double> rwork, rcols;
  std::vector<int32_t> rdep;
  double total = 0.0;
  for (int64_t j = 0; j < M; ++j) {
    if (j == 0 || plcp[j] == 0) {
      rs.push_back(j);
      rwork.push_back(0.0);
      rcols.push_back(0.0);
      rdep.push_back(0);
    }
    if (pdup[j] || pw[j] == 0) continue;
    const double x = (double)(share ? pw[j] - plcp[j] : pw[j]);
    rwork.back() += x + 1.0;
    rcols.back() += x;
    if (pw[j] > rdep.back()) rdep.back() = pw[j];
    total += x + 1.0;
  }
  rs.push_back(M);
  const int64_t R = (int64_t)rs.size() - 1;
  const double wcap = total / (4.0 * nt);
  std::vector<int64_t> gs;  // group starts in walk order
  double gmax = 0.0, over = 0.0, sumD = 0.0;
  {
    int64_t i = 0;
    while (i < R) {
      int64_t m = rs[i + 1] - rs[i];
      double wk = rwork[i], dc = rcols[i];
      int dep = rdep[i];
      int64_t k = i + 1;
      auto fp = [&](int64_t mm, double dd, int de) { return 50.0 * mm + 8.0 * block_words * (dd + de); };
      while (k < R) {
        const int64_t m2 = m + (rs[k + 1] - rs[k]);
        const double d2 = dc + rcols[k];
        const int de2 = std::max(dep, rdep[k]);
        if (fp(m2, d2, de2) > gbytes || wk + rwork[k] > wcap) break;
        m = m2; dc = d2; dep = de2; wk += rwork[k]; ++k;
      }
      gs.push_back(rs[i]);
      if (wk > gmax) gmax = wk;
      if (fp(m, dc, dep) > gbytes) over += wk;
      sumD += dc;
      i = k;
    }
    gs.push_back(M);
  }
  const int64_t G = (int64_t)gs.size() - 1;
  const int64_t gchunk = g_gchunk > 0 ? g_gchunk : std::max<int64_t>(1, G / (16 * (int64_t)nt));
  int64_t distinct_cols = 0;
  {
    std::vector<uint8_t> seen((size_t)T->N, 0);
    for (int64_t j = 0; j < M; ++j)
      for (int t = 0; t < pw[j]; ++t) {
        const int32_t d = pseq[j * kMaxW + t];
        if (!seen[d]) { seen[d] = 1; ++distinct_cols; }
      }
  }
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  auto t1 = std::chrono::steady_clock::now();
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  std::vector<uint64_t> tot(M, 0);
#pragma omp parallel num_threads(nt)
  {
    std::vector<uint64_t> buf((size_t)kMaxW * block_words + 4);
    std::vector<uint64_t> loc;
    const uint64_t* ptr[kMaxW];
    // refinement (F7 one profile-justified refinement, P4: groups re-read columns 38-139x): contiguous runs of
    // neighbouring groups per thread, so columns shared by adjacent roots stay in that thread's L2
#pragma omp for schedule(dynamic, gchunk)
    for (int64_t g = 0; g < G; ++g) {
      const int64_t j0 = gs[g], j1 = gs[g + 1];
      loc.assign(j1 - j0, 0);
      uint64_t* cnt = loc.data();  // index j - j0 (no pointer formed before the allocation)
      for (int64_t b = 0; b < nblocks; ++b) {
        const int64_t w0 = b * block_words;
        const int64_t nw = std::min(block_words, W - w0);
        const bool last = (w0 + nw == W);
        for (int64_t j = j0; j < j1; ++j) {
          if (pdup[j]) continue;
          const int w = pw[j];
          if (w == 0) continue;
          const int32_t* r = &pseq[j * kMaxW];
          if (!share) {
            const uint64_t* c[kMaxW];
            for (int t = 0; t < w; ++t) c[t] = cols + (int64_t)r[t] * W + w0;
            cnt[j - j0] += fused_w<0>(c, w, nw, last, tail);
            continue;
          }
          for (int t = plcp[j]; t < w - 1; ++t) {
            const uint64_t* col = cols + (int64_t)r[t] * W + w0;
            if (t == 0) {
              ptr[0] = col;
            } else {
              uint64_t* dst = buf.data() + (size_t)t * block_words;
              xor_store(ptr[t - 1], col, dst, nw);
              ptr[t] = dst;
            }
          }
          const int t = w - 1;
          const uint64_t* col = cols + (int64_t)r[t] * W + w0;
          if (t == 0) {
            ptr[0] = col;
            cnt[j - j0] += pop_tail(col, nw, last, tail);
          } else if (pstore[j]) {
            uint64_t* dst = buf.data() + (size_t)t * block_words;
            cnt[j - j0] += xor_pop(ptr[t - 1], col, dst, nw, last, tail);
            ptr[t] = dst;
          } else {
            cnt[j - j0] += xor_pop(ptr[t - 1], col, nullptr, nw, last, tail);
          }
        }
      }
      std::copy(loc.begin(), loc.end(), tot.begin() + j0);
    }
  }
  for (int64_t j = 1; j < M; ++j)
    if (pdup[j]) tot[j] = tot[j - 1];
  for (int64_t j = 0; j < M; ++j) out[pidx[j]] = (int64_t)tot[j];
  st[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  st[2] = (double)G;
  st[3] = total > 0 ? gmax / total : 0.0;
  st[4] = total > 0 ? over / total : 0.0;
  st[5] = distinct_cols > 0 ? sumD / (double)distinct_cols : 0.0;
  return 0;
}

// Plan + execute (st as in both).
int pqltrie_xor(const int32_t* masks, int64_t M, int32_t maxw, const uint64_t* cols, int64_t N, int64_t W,
                int64_t K, int64_t block_words, int32_t threads, int64_t* out, double* st) {
  int32_t err = 0;
  void* h = pqltrie_plan(masks, M, maxw, N, threads, st, &err);
  if (!h) return err;
  const int rc = pqltrie_exec(h, cols, W, K, block_words, threads, out, st);
  pqltrie_free(h);
  return rc;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Weighted requests (W3: the 100-resample bootstrap). wts: shot-major uint8 weights wts[s * RP + r] (multinomial
// resample counts, each <= 15; lanes r >= R are zero), RP a multiple of 32. The weighted parity count of request y
// under resample r is sum_s wts[s][r] * z_y[s]. Identity (weighted): sum_s w_s z_y[s] = sum over nonempty A subset of
// y of (-2)^(|A|-1) * sum_s w_s AND_A[s] — so the AND route accumulates weighted sums only over the shots where an
// AND set fires (sparse), and shares each AND set's weighted sum across every request containing it.
namespace {

struct WAcc {  // uint16 lane accumulators (flushed to uint64 every 4096 adds: 4096 * 15 < 65536)
  int32_t RP;
  alignas(32) __m256i a[16];  // RP / 16 used (RP <= 256)
  int32_t na;
  int32_t n = 0;
  explicit WAcc(int32_t rp) : RP(rp), na(rp / 16) {}
  inline void clear() { for (int j = 0; j < na; ++j) a[j] = _mm256_setzero_si256(); n = 0; }
  inline void add(const uint8_t* w, uint64_t* dst) {
    for (int32_t j = 0; j < RP / 32; ++j) {
      __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 32 * j));
      a[2 * j] = _mm256_add_epi16(a[2 * j], _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)));
      a[2 * j + 1] = _mm256_add_epi16(a[2 * j + 1], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)));
    }
    if (++n == 4096) flush(dst);
  }
  inline void flush(uint64_t* dst) {
    alignas(32) uint16_t tmp[16];
    for (int j = 0; j < na; ++j) {
      _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), a[j]);
      for (int l = 0; l < 16; ++l) dst[16 * j + l] += tmp[l];
      a[j] = _mm256_setzero_si256();
    }
    n = 0;
  }
};

// add the weights of every set bit of word x (word index wi, absolute) into acc
inline void add_bits(uint64_t x, int64_t wi, const uint8_t* wts, int32_t RP, WAcc& acc, uint64_t* dst) {
  while (x) {
    const int64_t s = wi * 64 + __builtin_ctzll(x);
    acc.add(wts + s * RP, dst);
    x &= x - 1;
  }
}

}  // namespace

extern "C" {

// AND route, weighted. reuse 1 = kept compacted parents; 0 = each AND set dense from raw columns (ablation).
// out: M x R int64 weighted parity counts (row-major); stats as pqland_exec plus [4] = set bits visited.
int pqland_exec_w(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                  int32_t reuse, const uint8_t* wts, int32_t RP, int32_t R, int64_t* out, double* stats) {
  auto* P = static_cast<Plan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0 || block_words > 65000 || RP % 32 || R > RP || RP > 256) return -1;
  const int64_t T = (int64_t)P->tw.size();
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int nt = threads > 0 ? threads : 1;
  // repair attempt 5 (design review, bounded): the per-thread targets x RP accumulators are allocated and zeroed inside
  // the parallel region (each thread its own, first touch), and the reduction and conversion run in parallel.
  std::vector<std::vector<uint64_t>> part(nt);
  std::vector<int64_t> peak(nt, 0), touched(nt, 0), bits(nt, 0);
  const int64_t S = P->n_slots;
  auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    part[tid].assign((size_t)T * RP, 0);
    uint64_t* acc_all = part[tid].data();
    WAcc acc(RP);
    std::vector<uint64_t> aval(reuse ? (size_t)block_words * 64 + 8 : 0);
    std::vector<uint16_t> aidx(aval.size());
    std::vector<int64_t> aoff(reuse ? S : 0);
    std::vector<int32_t> alen(reuse ? S : 0);
    auto reserve = [&](int64_t pos, int64_t n) {
      if ((size_t)(pos + n + 8) > aval.size()) {
        size_t cap = std::max(aval.size() * 2, (size_t)(pos + n + 8));
        aval.resize(cap);
        aidx.resize(cap);
      }
    };
    int64_t nbits = 0;
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      auto col = [&](int32_t d) { return cols + (int64_t)d * W + w0; };
      int64_t used = 0;
      for (int64_t t = 0; t < T; ++t) {
        const int w = P->tw[t];
        uint64_t* dst = acc_all + (size_t)t * RP;
        acc.clear();
        const int32_t slot = reuse ? P->keep_slot[t] : -1;
        if (w == 1 || !reuse || (w == 2 && slot < 0)) {  // dense from raw columns
          const uint64_t* c[kMaxW];
          for (int j = 0; j < w; ++j) c[j] = col(P->td[t * kMaxW + j]);
          for (int64_t i = 0; i < nw; ++i) {
            uint64_t x = c[0][i];
            for (int j = 1; j < w; ++j) x &= c[j][i];
            if (last && i == nw - 1) x &= tail;
            nbits += __builtin_popcountll(x);
            add_bits(x, w0 + i, wts, RP, acc, dst);
          }
        } else if (w == 2) {  // dense AND, compacted into the kept slot
          reserve(used, nw);
          aoff[slot] = used;
          uint64_t s = 0;
          int32_t n = and2_compact(col(P->td[t * kMaxW]), col(P->td[t * kMaxW + 1]), nw, last, tail,
                                   aval.data() + used, aidx.data() + used, &s);
          alen[slot] = n;
          for (int32_t e = 0; e < n; ++e) add_bits(aval[used + e], w0 + aidx[used + e], wts, RP, acc, dst);
          nbits += (int64_t)s;
          used += n;
        } else {  // from the sparsest kept parent (dense if none is kept)
          int best = -1;
          int32_t bl = 0;
          for (int j = 0; j < w; ++j) {
            const int32_t ks = P->keep_slot[P->par[t * kMaxW + j]];
            if (ks < 0) continue;
            if (best < 0 || alen[ks] < bl) { bl = alen[ks]; best = j; }
          }
          if (best < 0) {
            const uint64_t* c[kMaxW];
            for (int j = 0; j < w; ++j) c[j] = col(P->td[t * kMaxW + j]);
            if (slot >= 0) { reserve(used, nw); aoff[slot] = used; }
            int32_t n = 0;
            for (int64_t i = 0; i < nw; ++i) {
              uint64_t x = c[0][i];
              for (int j = 1; j < w; ++j) x &= c[j][i];
              if (last && i == nw - 1) x &= tail;
              if (slot >= 0) { aval[used + n] = x; aidx[used + n] = (uint16_t)i; n += (x != 0); }
              nbits += __builtin_popcountll(x);
              add_bits(x, w0 + i, wts, RP, acc, dst);
            }
            if (slot >= 0) { alen[slot] = n; used += n; }
            acc.flush(dst);
            continue;
          }
          const int32_t ps = P->keep_slot[P->par[t * kMaxW + best]];
          if (slot >= 0) reserve(used, bl);
          const uint64_t* pv = aval.data() + aoff[ps];
          const uint16_t* pi = aidx.data() + aoff[ps];
          const uint64_t* cd = col(P->pmiss[t * kMaxW + best]);
          touched[tid] += bl;
          int32_t n = 0;
          uint64_t* v = slot >= 0 ? aval.data() + used : nullptr;
          uint16_t* ix = slot >= 0 ? aidx.data() + used : nullptr;
          if (slot >= 0) aoff[slot] = used;
          for (int32_t e = 0; e < bl; ++e) {
            uint64_t x = pv[e] & cd[pi[e]];
            if (slot >= 0) { v[n] = x; ix[n] = pi[e]; n += (x != 0); }
            nbits += __builtin_popcountll(x);
            add_bits(x, w0 + pi[e], wts, RP, acc, dst);
          }
          if (slot >= 0) { alen[slot] = n; used += n; }
        }
        acc.flush(dst);
      }
      if (used > peak[tid]) peak[tid] = used;
    }
    bits[tid] = nbits;
  }
  auto t1 = std::chrono::steady_clock::now();
  std::vector<int64_t> m((size_t)T * RP);
  const int64_t mm = (int64_t)m.size();
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t j = 0; j < mm; ++j) {
    int64_t s = 0;
    for (int i = 0; i < nt; ++i) s += (int64_t)part[i][j];
    m[j] = s;
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t q = 0; q < P->M; ++q)
    for (int32_t r = 0; r < R; ++r) {
      int64_t c = 0;
      for (int64_t j = P->cp[q]; j < P->cp[q + 1]; ++j) c += P->cc[j] * m[(size_t)P->ct[j] * RP + r];
      out[q * R + r] = c;
    }
  auto t2 = std::chrono::steady_clock::now();
  stats[0] = std::chrono::duration<double>(t1 - t0).count();
  stats[1] = std::chrono::duration<double>(t2 - t1).count();
  int64_t pk = 0, tc = 0, bt = 0;
  for (int i = 0; i < nt; ++i) { pk = std::max(pk, peak[i]); tc += touched[i]; bt += bits[i]; }
  stats[2] = (double)pk * 10.0;
  stats[3] = (double)tc;
  stats[4] = (double)bt;
  return 0;
}

// B2 weighted, sparse variant (no sharing): per request, register-fused XOR of its raw columns per word and the
// weights of every set bit accumulated. Requests in `order` (nullable).
int pqlb2_fused_w(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                  const int32_t* order, const uint8_t* wts, int32_t RP, int32_t R, int64_t* out, double* secs) {
  auto* P = static_cast<Plan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0 || RP % 32 || R > RP || RP > 256) return -1;
  const int64_t M = P->M;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int nt = threads > 0 ? threads : 1;
  // worker-local first-touch initialization and a parallel reduction (as PQL's weighted route)
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<uint64_t>> part(nt);
#pragma omp parallel num_threads(nt)
  {
    part[omp_get_thread_num()].assign((size_t)M * RP, 0);
    uint64_t* acc_all = part[omp_get_thread_num()].data();
    WAcc acc(RP);
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      for (int64_t q = 0; q < M; ++q) {
        const int64_t r = order ? order[q] : q;
        const int w = P->rwt[r];
        if (w == 0) continue;
        const uint64_t* c[kMaxW];
        for (int j = 0; j < w; ++j) c[j] = cols + (int64_t)P->rd[r * kMaxW + j] * W + w0;
        uint64_t* dst = acc_all + (size_t)r * RP;
        acc.clear();
        for (int64_t i = 0; i < nw; ++i) {
          uint64_t x = c[0][i];
          for (int j = 1; j < w; ++j) x ^= c[j][i];
          if (last && i == nw - 1) x &= tail;
          add_bits(x, w0 + i, wts, RP, acc, dst);
        }
        acc.flush(dst);
      }
    }
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t q = 0; q < M; ++q)
    for (int32_t r = 0; r < R; ++r) {
      uint64_t s = 0;
      for (int i = 0; i < nt; ++i) s += part[i][(size_t)q * RP + r];
      out[q * R + r] = (int64_t)s;
    }
  secs[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return 0;
}

}  // extern "C"

extern "C" {

// Budgeted choice of kept parents (C3 for the AND route). Candidates: targets that are a parent of some target
// (weight 2 .. maxw-1). Per-block cost model (ns), estimated from n_sample evenly spaced sample blocks:
//   dense(A)           = cr * |A| * B     (register-fused AND of |A| raw columns over B words)
//   sparse(A | kept P) = cs * nnz(P)      (P's compacted nonzero words: gather + AND + popcount (+ compaction))
//   size(P)            = 10 B * nnz(P)    (per worker; the arena holds every kept set of the current block)
// Greedy by benefit / size (lazy re-evaluation), benefit(P) = sum over children y of max(0, cur(y) - cs * nnz(P)),
// while the budget beta_bytes allows. Kept sets whose own parents are kept are derived sparsely at run time.
// reuse_all = 1 keeps every candidate (no budget). Sets P->keep_slot / n_slots.
// stats: [sample_secs, select_secs, kept, est_bytes, est_cost_dense_ns, est_cost_plan_ns]
// known / km (nullable): candidates whose AND count is known get nnz estimated without sampling as
// B * (1 - (1 - m/K)^64) (expected nonzero 64-shot words if the set fires independently across shots).
int pqland_select(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, double beta_bytes,
                  int32_t n_sample, double cr, double cs, int32_t reuse_all, double* stats, const uint8_t* known,
                  const uint64_t* km, double cc) {
  // cc: extra cost (ns per block word) of compacting a kept weight-2 set instead of a plain fused AND + popcount.
  auto* P = static_cast<Plan*>(p);
  const int64_t T = (int64_t)P->tw.size();
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<char> cand(T, 0);
  for (int64_t t = P->w_begin[3]; t < T; ++t)
    for (int j = 0; j < P->tw[t]; ++j) cand[P->par[t * kMaxW + j]] = 1;
  if (reuse_all == 1) {  // B3: materialize all (no budget)
    P->n_slots = 0;
    for (int64_t t = 0; t < T; ++t) P->keep_slot[t] = cand[t] ? P->n_slots++ : -1;
    for (int i = 0; i < 6; ++i) stats[i] = 0;
    stats[2] = P->n_slots;
    return 0;
  }
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int ns = (int)std::max<int64_t>(1, std::min<int64_t>(n_sample, nblocks));
  std::vector<double> nnz(T, 0.0);
  std::vector<int64_t> cidx, sidx;
  for (int64_t t = 0; t < T; ++t)
    if (cand[t]) {
      cidx.push_back(t);
      if (known && known[t]) {
        const double d = std::min(1.0, (double)km[t] / (double)K);
        nnz[t] = (double)block_words * (1.0 - std::pow(1.0 - d, 64.0));
      } else {
        sidx.push_back(t);
      }
    }
  int64_t sampled_words = 0;
  for (int si = 0; si < ns && !sidx.empty(); ++si) {
    const int64_t b = (nblocks * (2 * si + 1)) / (2 * ns);
    const int64_t w0 = b * block_words, nw = std::min(block_words, W - w0);
    sampled_words += nw;
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t q = 0; q < sidx.size(); ++q) {
      const int64_t t = sidx[q];
      const int w = P->tw[t];
      int64_t c = 0;
      for (int64_t i = 0; i < nw; ++i) {
        uint64_t x = ~0ULL;
        for (int j = 0; j < w; ++j) x &= cols[(int64_t)P->td[t * kMaxW + j] * W + w0 + i];
        c += (x != 0);
      }
      nnz[t] += (double)c;
    }
  }
  if (sampled_words > 0) {
    const double scale = (double)block_words / (double)sampled_words;  // per-block estimate
    for (auto t : sidx) nnz[t] *= scale;
  }
  auto t1 = std::chrono::steady_clock::now();
  std::vector<std::vector<int32_t>> ch(T);
  for (int64_t t = P->w_begin[3]; t < T; ++t)
    for (int j = 0; j < P->tw[t]; ++j) ch[P->par[t * kMaxW + j]].push_back((int32_t)t);
  std::vector<double> cur(T, 0.0);
  double base = 0.0;
  for (int64_t t = P->w_begin[3]; t < T; ++t) {
    cur[t] = cr * P->tw[t] * (double)block_words;
    base += cur[t];
  }
  if (reuse_all == 2 || reuse_all == 3) {
    // M2 H-b (iv) baselines on the weighted route: B4 = frequency heuristic (candidates by number of children,
    // descending, while the byte budget lasts); B8 = closed-form rule read off the cost model (a candidate is kept iff
    // its standalone saving sum_y max(0, cr w_y bw - cs nnz) minus its compaction cost is positive; plan order;
    // budget-limited). Neither looks at interactions between kept parents.
    std::vector<int64_t> ord(cidx);
    // B4 frequency = number of requests containing the candidate as a proper subset (prereg/M2.md, baseline table),
    // from the conversion CSR (request m -> every subset target of m)
    std::vector<int64_t> freq(T, 0);
    for (int64_t m = 0; m < P->M; ++m)
      for (int64_t j = P->cp[m]; j < P->cp[m + 1]; ++j) {
        const int32_t t = P->ct[j];
        if (P->tw[t] < P->rwt[m]) ++freq[t];
      }
    if (reuse_all == 2)
      std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return freq[a] > freq[b]; });
    std::vector<char> kept(T, 0);
    double used = 0.0;
    for (int64_t t : ord) {
      const double sz = 10.0 * nnz[t];
      if (used + sz > beta_bytes) continue;
      if (reuse_all == 3) {
        double g = 0.0;
        for (int32_t y : ch[t]) g += std::max(0.0, cr * P->tw[y] * (double)block_words - cs * nnz[t]);
        if (P->tw[t] == 2) g -= cc * (double)block_words;
        if (g <= 0.0) continue;
      } else if (freq[t] == 0) {
        continue;
      }
      kept[t] = 1;
      used += sz;
    }
    P->n_slots = 0;
    for (int64_t t = 0; t < T; ++t) P->keep_slot[t] = kept[t] ? P->n_slots++ : -1;
    auto t2 = std::chrono::steady_clock::now();
    stats[0] = std::chrono::duration<double>(t1 - t0).count();
    stats[1] = std::chrono::duration<double>(t2 - t1).count();
    stats[2] = P->n_slots;
    stats[3] = used;
    stats[4] = base;
    stats[5] = base;
    return 0;
  }
  auto benefit = [&](int64_t pidx) {
    double g = 0.0, sc = cs * nnz[pidx];
    for (int32_t y : ch[pidx]) g += std::max(0.0, cur[y] - sc);
    if (P->tw[pidx] == 2) g -= cc * (double)block_words;  // net of the compaction it costs
    return g;
  };
  using E = std::pair<double, int64_t>;
  std::vector<E> heap;
  for (auto t : cidx) heap.push_back({benefit(t) / (10.0 * nnz[t] + 1.0), t});
  std::make_heap(heap.begin(), heap.end());
  std::vector<char> kept(T, 0);
  double used = 0.0, total = base;
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end());
    E e = heap.back();
    heap.pop_back();
    const int64_t t = e.second;
    const double r = benefit(t) / (10.0 * nnz[t] + 1.0);
    if (!heap.empty() && r < heap.front().first - 1e-12) {
      heap.push_back({r, t});
      std::push_heap(heap.begin(), heap.end());
      continue;
    }
    if (r <= 0.0) break;
    const double sz = 10.0 * nnz[t];
    if (used + sz > beta_bytes) continue;
    kept[t] = 1;
    used += sz;
    const double sc = cs * nnz[t];
    for (int32_t y : ch[t])
      if (sc < cur[y]) {
        total -= cur[y] - sc;
        cur[y] = sc;
      }
  }
  P->n_slots = 0;
  for (int64_t t = 0; t < T; ++t) P->keep_slot[t] = kept[t] ? P->n_slots++ : -1;
  auto t2 = std::chrono::steady_clock::now();
  stats[0] = std::chrono::duration<double>(t1 - t0).count();
  stats[1] = std::chrono::duration<double>(t2 - t1).count();
  stats[2] = P->n_slots;
  stats[3] = used;
  stats[4] = base;
  stats[5] = total;
  return 0;
}

}  // extern "C"

extern "C" void pqland_targets(void* p, int32_t* out) {
  auto* P = static_cast<Plan*>(p);
  std::memcpy(out, P->td.data(), P->td.size() * sizeof(int32_t));
}

// ---------------------------------------------------------------------------------------------------------------
// Result-level sharing store: AND counts of every target computed in a session, keyed by the packed mask.
namespace {
struct Known {  // sorted by tkey; parallel lookups, linear merges
  std::vector<Key> k;
  std::vector<uint64_t> v;
  void merge(const std::vector<Key>& nk, const std::vector<uint64_t>& nv) {  // nk sorted unique; new values win
    std::vector<Key> ok;
    std::vector<uint64_t> ov;
    ok.reserve(k.size() + nk.size());
    ov.reserve(k.size() + nk.size());
    size_t i = 0, j = 0;
    while (i < k.size() || j < nk.size()) {
      if (j == nk.size() || (i < k.size() && k[i] < nk[j])) { ok.push_back(k[i]); ov.push_back(v[i]); ++i; }
      else { if (i < k.size() && k[i] == nk[j]) ++i; ok.push_back(nk[j]); ov.push_back(nv[j]); ++j; }
    }
    k.swap(ok);
    v.swap(ov);
  }
  int64_t find(const Key& q) const { return find_key(k, 0, (int64_t)k.size(), q); }
};
inline Key key_of(const int32_t* row, int32_t maxw, int* wout) {
  int32_t d[kMaxW];
  int w = 0;
  for (int j = 0; j < maxw; ++j)
    if (row[j] >= 0 && w < kMaxW) d[w++] = row[j];
  std::sort(d, d + w);
  *wout = w;
  return tkey(d, w);
}
}  // namespace

extern "C" {

void pqland_set_threads(int32_t t) { g_threads = t > 0 ? t : 1; }
void pqland_set_popcount(int32_t hs) { g_hs = hs ? 1 : 0; }
void* pqland_known_new() { return new Known(); }
void pqland_known_free(void* k) { delete static_cast<Known*>(k); }
int64_t pqland_known_size(void* k) { return (int64_t)static_cast<Known*>(k)->k.size(); }

// per target of the plan: flags[t] = 1 and km[t] = count if the target's AND count is known. Returns #known.
int64_t pqland_known_fill(void* p, void* k, uint8_t* flags, uint64_t* km) {
  auto* P = static_cast<Plan*>(p);
  auto* K = static_cast<Known*>(k);
  const int64_t T = (int64_t)P->tw.size();
  int64_t n = 0;
#pragma omp parallel for num_threads(g_threads) schedule(static) reduction(+ : n)
  for (int64_t t = 0; t < T; ++t) {
    const int64_t i = K->find(tkey(&P->td[t * kMaxW], P->tw[t]));
    flags[t] = i >= 0;
    km[t] = i >= 0 ? K->v[i] : 0;
    n += i >= 0;
  }
  return n;
}

// insert every target's AND count (mout from pqland_exec); plan targets are already in key order
void pqland_known_update(void* p, void* k, const uint64_t* mout) {
  auto* P = static_cast<Plan*>(p);
  auto* K = static_cast<Known*>(k);
  const int64_t T = (int64_t)P->tw.size();
  std::vector<Key> nk(T);
#pragma omp parallel for num_threads(g_threads) schedule(static)
  for (int64_t t = 0; t < T; ++t) nk[t] = tkey(&P->td[t * kMaxW], P->tw[t]);
  K->merge(nk, std::vector<uint64_t>(mout, mout + T));
}

// lookup / insert by mask rows (M x maxw, -1 padded)
int64_t pqland_known_get(void* k, const int32_t* masks, int64_t M, int32_t maxw, uint64_t* out, uint8_t* found) {
  auto* K = static_cast<Known*>(k);
  int64_t n = 0;
#pragma omp parallel for num_threads(g_threads) schedule(static) reduction(+ : n)
  for (int64_t i = 0; i < M; ++i) {
    int w;
    const Key q = key_of(masks + i * maxw, maxw, &w);
    if (w == 0) { out[i] = 0; found[i] = 1; ++n; continue; }
    const int64_t j = K->find(q);
    out[i] = j >= 0 ? K->v[j] : 0;
    found[i] = j >= 0;
    n += j >= 0;
  }
  return n;
}

void pqland_known_put(void* k, const int32_t* masks, int64_t M, int32_t maxw, const uint64_t* vals) {
  auto* K = static_cast<Known*>(k);
  std::vector<std::pair<Key, int64_t>> e;  // (key, row); the last row of a key wins
  e.reserve(M);
  for (int64_t i = 0; i < M; ++i) {
    int w;
    const Key q = key_of(masks + i * maxw, maxw, &w);
    if (w > 0) e.emplace_back(q, i);
  }
  std::sort(e.begin(), e.end());
  std::vector<Key> nk;
  std::vector<uint64_t> nv;
  for (size_t i = 0; i < e.size(); ++i) {
    if (i + 1 < e.size() && e[i + 1].first == e[i].first) continue;
    nk.push_back(e[i].first);
    nv.push_back(vals[e[i].second]);
  }
  K->merge(nk, nv);
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Projected (conditional) execution. For a request y of weight >= 2, pick a detector d of y (the rarest whose rest
// t = y \ d is available) and count over the shots where d fires only:
//   parity (op 0):  c_y = c_t + c_d - 2 a_y,   a_y = #{s : x_d[s] = 1 and z_t[s] = 1}
//   AND    (op 1):  m_y = a_y,                 a_y = #{s : x_d[s] = 1 and AND_t[s] = 1}
// (z_y = z_t XOR x_d, so #(z_y) = (c_t - a) + (c_d - a).) Requests sharing d form a group. Per shot block, a projected
// group packs, for every detector its t-sequences need, the bits at the shots where d fires (BMI2 pext; length
// ~ p_d x block), and walks the group's t-sequences as a prefix trie on these short columns (node = parent OP column).
// A direct group walks the same trie on the raw columns and masks the final node with x_d. t is taken from this call,
// from the caller's store of parity counts, or added as an auxiliary request (a chain, not a 2^w closure).
namespace {

struct ProjPlan {
  int64_t R = 0, M0 = 0, N = 0;
  int32_t op = 0;
  std::vector<int32_t> w, dets;  // per request: weight, sorted detectors (kMaxW each)
  std::vector<int64_t> alias;    // duplicate caller rows -> first id (else -1)
  std::vector<int32_t> cd;       // conditioning detector (w >= 2) / the detector (w == 1)
  std::vector<int64_t> tsrc;     // op 0, w >= 2: id of t in this plan, or -1 (value in tval)
  std::vector<uint64_t> tval;
  std::vector<int64_t> byw;      // ids in nondecreasing weight
  std::vector<int32_t> gd;       // per group: detector, projected flag, needed detectors [gslot0, gslot0 + gnslot)
  std::vector<uint8_t> gproj;
  std::vector<int64_t> gbeg;     // entries of group g: [gbeg[g], gbeg[g + 1])
  std::vector<int32_t> gslot0, gnslot, gdet;
  std::vector<int64_t> er;       // per walk entry: request id, t length, lcp, store flag, t-sequence
  std::vector<int32_t> ew, elcp, eseq;
  std::vector<uint8_t> estore;
  std::vector<int32_t> needpop;  // detectors whose full-column count is needed
  int64_t proj_groups = 0, direct_groups = 0, aux = 0, walk_nodes = 0, need_slots = 0;
  double proj_words_est = 0, direct_words_est = 0;
};

template <class F>
inline uint64_t pop_vecs(F&& f, int64_t nv) {
  if (g_hs) return hs_pop(f, nv);
  __m256i acc = _mm256_setzero_si256();
  for (int64_t i = 0; i < nv; ++i) acc = _mm256_add_epi64(acc, popcnt256(f(i)));
  return hsum(acc);
}

// popcount over n words of x = (b ? a OP b : a), stored to dst if non-null, then AND m if non-null. The null checks
// are template parameters so the vector loop is branch-free.
template <int OP, bool HB, bool HD, bool HM>
inline uint64_t node_pop_t(const uint64_t* a, const uint64_t* b, const uint64_t* m, uint64_t* dst, int64_t n) {
  const int64_t nv = n / 4;
  auto ld = [](const uint64_t* p, int64_t v) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4 * v)); };
  uint64_t s = pop_vecs([&](int64_t v) {
    __m256i x = ld(a, v);
    if constexpr (HB) x = OP == 0 ? _mm256_xor_si256(x, ld(b, v)) : _mm256_and_si256(x, ld(b, v));
    if constexpr (HD) _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 4 * v), x);
    if constexpr (HM) x = _mm256_and_si256(x, ld(m, v));
    return x;
  }, nv);
  for (int64_t i = nv * 4; i < n; ++i) {
    uint64_t x = a[i];
    if constexpr (HB) x = OP == 0 ? (x ^ b[i]) : (x & b[i]);
    if constexpr (HD) dst[i] = x;
    if constexpr (HM) x &= m[i];
    s += (uint64_t)__builtin_popcountll(x);
  }
  return s;
}

template <int OP>
inline uint64_t node_pop(const uint64_t* a, const uint64_t* b, const uint64_t* m, uint64_t* dst, int64_t n) {
  if (b) {
    if (dst) return m ? node_pop_t<OP, true, true, true>(a, b, m, dst, n) : node_pop_t<OP, true, true, false>(a, b, m, dst, n);
    return m ? node_pop_t<OP, true, false, true>(a, b, m, dst, n) : node_pop_t<OP, true, false, false>(a, b, m, dst, n);
  }
  return m ? node_pop_t<OP, false, false, true>(a, b, m, dst, n) : node_pop_t<OP, false, false, false>(a, b, m, dst, n);
}

inline void node_build(int op, const uint64_t* a, const uint64_t* b, uint64_t* dst, int64_t n) {
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), op == 0 ? _mm256_xor_si256(x, y) : _mm256_and_si256(x, y));
  }
  for (; i < n; ++i) dst[i] = op == 0 ? (a[i] ^ b[i]) : (a[i] & b[i]);
}

// Walk entries [e0, e1) of a group: col(i) -> pointer to the column of sequence element i (n words); m: final mask.
template <int OP, class C>
inline void walk_entries(const ProjPlan& P, int64_t e0, int64_t e1, C&& col, int64_t n, const uint64_t* m,
                         uint64_t* buf, int64_t stride, uint64_t* cnt) {
  const uint64_t* ptr[kMaxW];
  for (int64_t e = e0; e < e1; ++e) {
    const int w = P.ew[e];
    const int32_t* q = &P.eseq[e * kMaxW];
    for (int t = P.elcp[e]; t < w - 1; ++t) {
      if (t == 0) {
        ptr[0] = col(q[0]);
      } else {
        uint64_t* dst = buf + (size_t)t * stride;
        node_build(OP, ptr[t - 1], col(q[t]), dst, n);
        ptr[t] = dst;
      }
    }
    const int t = w - 1;
    const uint64_t* c = col(q[t]);
    if (t == 0) {
      ptr[0] = c;
      cnt[P.er[e]] += node_pop<OP>(c, nullptr, m, nullptr, n);
    } else if (P.estore[e]) {
      uint64_t* dst = buf + (size_t)t * stride;
      cnt[P.er[e]] += node_pop<OP>(ptr[t - 1], c, m, dst, n);
      ptr[t] = dst;
    } else {
      cnt[P.er[e]] += node_pop<OP>(ptr[t - 1], c, m, nullptr, n);
    }
  }
}

}  // namespace

extern "C" {

// Planning. masks: M x maxw (-1 padded). rate: firing rate per detector (N). pstore: Known* of parity counts (op 0;
// nullable). proj_cost: cost of projecting one column word relative to one walk word (decision per group).
// st[0] planning secs; st[2..] counters (groups projected / direct, auxiliaries, walk nodes, needed slots,
// estimated projected / direct words per shot word).
void* pqlproj_plan(const int32_t* masks, int64_t M, int32_t maxw, int64_t N, const double* rate, void* pstore,
                   int32_t op, double proj_cost, int32_t threads, double* st, int32_t* err) {
  *err = 0;
  if (maxw > kMaxW || N >= (int64_t)kNone || (op != 0 && op != 1)) { *err = -1; return nullptr; }
  const int nt = threads > 0 ? threads : 1;
  auto t0 = std::chrono::steady_clock::now();
  auto* P = new ProjPlan;
  P->M0 = M;
  P->N = N;
  P->op = op;
  const Known* K = static_cast<const Known*>(pstore);
  P->w.resize(M);
  P->dets.assign((size_t)M * kMaxW, -1);
  int bad = 0;
#pragma omp parallel for num_threads(nt) schedule(static) reduction(| : bad)
  for (int64_t m = 0; m < M; ++m) {
    int32_t d[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw; ++j)
      if (masks[m * maxw + j] >= 0) d[w++] = masks[m * maxw + j];
    std::sort(d, d + w);
    for (int j = 0; j < w; ++j) {
      if (d[j] >= N || (j > 0 && d[j] == d[j - 1])) bad = 1;
      P->dets[m * kMaxW + j] = d[j];
    }
    P->w[m] = w;
  }
  if (bad) { delete P; *err = -2; return nullptr; }
  // sorted index of all requests (caller rows first; auxiliaries appended round by round)
  std::vector<std::pair<Key, int64_t>> idx(M);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t m = 0; m < M; ++m) idx[m] = {tkey(&P->dets[m * kMaxW], P->w[m]), m};
  __gnu_parallel::sort(idx.begin(), idx.end());
  P->alias.assign(M, -1);
  for (size_t i = 1; i < idx.size(); ++i)
    if (idx[i].first == idx[i - 1].first) P->alias[idx[i].second] = P->alias[idx[i - 1].second] >= 0
                                                                        ? P->alias[idx[i - 1].second] : idx[i - 1].second;
  auto find_id = [&](const Key& q) -> int64_t {
    auto it = std::lower_bound(idx.begin(), idx.end(), std::make_pair(q, (int64_t)-1));
    return (it != idx.end() && it->first == q) ? it->second : -1;
  };
  P->cd.assign(M, -1);
  P->tsrc.assign(M, -1);
  P->tval.assign(M, 0);
  int64_t lo = 0, hi = M;  // requests to resolve in this round
  while (lo < hi) {
    std::vector<Key> need(hi - lo);       // per request: key of a missing t (or none)
    std::vector<uint8_t> miss(hi - lo, 0);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
    for (int64_t r = lo; r < hi; ++r) {
      const int w = P->w[r];
      if (w == 0 || (r < M && P->alias[r] >= 0)) continue;
      const int32_t* y = &P->dets[r * kMaxW];
      int ord[kMaxW];
      for (int j = 0; j < w; ++j) ord[j] = j;
      std::sort(ord, ord + w, [&](int a, int b) { return rate[y[a]] < rate[y[b]] || (rate[y[a]] == rate[y[b]] && y[a] < y[b]); });
      if (w == 1 || op == 1) { P->cd[r] = y[ord[0]]; continue; }
      int32_t t[kMaxW];
      bool done = false;
      for (int c = 0; c < w && !done; ++c) {
        int k = 0;
        for (int j = 0; j < w; ++j)
          if (j != ord[c]) t[k++] = y[j];
        const Key q = tkey(t, w - 1);
        const int64_t id = find_id(q);
        if (id >= 0) { P->cd[r] = y[ord[c]]; P->tsrc[r] = id; done = true; break; }
        if (K) {
          const int64_t j = K->find(q);
          if (j >= 0) { P->cd[r] = y[ord[c]]; P->tsrc[r] = -1; P->tval[r] = K->v[j]; done = true; break; }
        }
      }
      if (!done) {  // condition on the rarest detector; its rest becomes an auxiliary request
        int k = 0;
        for (int j = 0; j < w; ++j)
          if (j != ord[0]) t[k++] = y[j];
        P->cd[r] = y[ord[0]];
        need[r - lo] = tkey(t, w - 1);
        miss[r - lo] = 1;
      }
    }
    // new auxiliaries (deduplicated), appended; their ids patched into tsrc
    std::vector<std::pair<Key, int64_t>> nw;
    for (int64_t r = lo; r < hi; ++r)
      if (miss[r - lo]) nw.emplace_back(need[r - lo], r);
    std::sort(nw.begin(), nw.end());
    const int64_t base = P->R = (int64_t)P->w.size();
    std::vector<std::pair<Key, int64_t>> added;
    for (size_t i = 0; i < nw.size(); ++i) {
      if (i == 0 || !(nw[i].first == nw[i - 1].first)) {
        const int64_t id = (int64_t)P->w.size();
        int32_t d[kMaxW];
        const int ww = tdecode(nw[i].first, d);
        P->w.push_back(ww);
        for (int j = 0; j < kMaxW; ++j) P->dets.push_back(j < ww ? d[j] : -1);
        P->alias.push_back(-1);
        P->cd.push_back(-1);
        P->tsrc.push_back(-1);
        P->tval.push_back(0);
        added.emplace_back(nw[i].first, id);
      }
      P->tsrc[nw[i].second] = (int64_t)P->w.size() - 1;
    }
    P->aux += (int64_t)added.size();
    if (!added.empty()) {
      std::vector<std::pair<Key, int64_t>> mg(idx.size() + added.size());
      std::merge(idx.begin(), idx.end(), added.begin(), added.end(), mg.begin());
      idx.swap(mg);
    }
    lo = base;
    hi = (int64_t)P->w.size();
  }
  const int64_t R = P->R = (int64_t)P->w.size();
  // combine order
  P->byw.resize(R);
  for (int64_t r = 0; r < R; ++r) P->byw[r] = r;
  std::stable_sort(P->byw.begin(), P->byw.end(), [&](int64_t a, int64_t b) { return P->w[a] < P->w[b]; });
  // walk entries: requests of weight >= 2 (not aliases), sorted by (cd, reversed t-sequence)
  std::vector<std::pair<std::pair<int32_t, Key>, int64_t>> ek;
  ek.reserve(R);
  for (int64_t r = 0; r < R; ++r) {
    if (P->w[r] < 2 || (r < M && P->alias[r] >= 0)) continue;
    int32_t rv[kMaxW];
    int k = 0;
    for (int j = P->w[r] - 1; j >= 0; --j)
      if (P->dets[r * kMaxW + j] != P->cd[r]) rv[k++] = P->dets[r * kMaxW + j];
    ek.push_back({{P->cd[r], seq_key(rv, k)}, r});
  }
  __gnu_parallel::sort(ek.begin(), ek.end());
  const int64_t E = (int64_t)ek.size();
  P->er.resize(E);
  P->ew.resize(E);
  P->elcp.resize(E);
  P->estore.resize(E);
  P->eseq.assign((size_t)E * kMaxW, -1);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t e = 0; e < E; ++e) {
    const int64_t r = ek[e].second;
    P->er[e] = r;
    int k = 0;
    for (int j = P->w[r] - 1; j >= 0; --j)
      if (P->dets[r * kMaxW + j] != P->cd[r]) P->eseq[e * kMaxW + k++] = P->dets[r * kMaxW + j];
    P->ew[e] = k;
  }
  // groups, lcp, store flags, needed detectors, projection decision
  int64_t g0 = 0;
  std::vector<uint8_t> isneed(N, 0);
  for (int64_t r = 0; r < R; ++r)
    if (P->w[r] >= 1 && !(r < M && P->alias[r] >= 0)) isneed[P->cd[r]] = 1;
  while (g0 < E) {
    int64_t g1 = g0;
    const int32_t d = ek[g0].first.first;
    while (g1 < E && ek[g1].first.first == d) ++g1;
    double walk = 0;
    std::vector<int32_t> nd;
    for (int64_t e = g0; e < g1; ++e) {
      int l = 0;
      if (e > g0) {
        const int lim = std::min(P->ew[e], P->ew[e - 1]);
        while (l < lim && P->eseq[e * kMaxW + l] == P->eseq[(e - 1) * kMaxW + l]) ++l;
      }
      P->elcp[e] = l;
      walk += P->ew[e] - l + (l == 1 ? 1 : 0) + 1;  // raw loads of the walk + the final mask / store
      for (int j = 0; j < P->ew[e]; ++j) nd.push_back(P->eseq[e * kMaxW + j]);
    }
    for (int64_t e = g0; e < g1; ++e) P->estore[e] = (e + 1 < g1 && P->elcp[e + 1] >= P->ew[e]) ? 1 : 0;
    std::sort(nd.begin(), nd.end());
    nd.erase(std::unique(nd.begin(), nd.end()), nd.end());
    const double p = rate[d];
    const double proj = proj_cost * (double)nd.size() + 1.0 + p * walk;  // per shot word of the block
    const bool pj = proj < walk;
    P->gd.push_back(d);
    P->gproj.push_back(pj ? 1 : 0);
    P->gbeg.push_back(g0);
    P->gslot0.push_back((int32_t)P->gdet.size());
    P->gnslot.push_back(pj ? (int32_t)nd.size() : 0);
    if (pj) {
      for (int32_t x : nd) P->gdet.push_back(x);
      for (int64_t e = g0; e < g1; ++e)  // global ids -> local slots
        for (int j = 0; j < P->ew[e]; ++j)
          P->eseq[e * kMaxW + j] = (int32_t)(std::lower_bound(nd.begin(), nd.end(), P->eseq[e * kMaxW + j]) - nd.begin());
      ++P->proj_groups;
      P->need_slots += (int64_t)nd.size();
      P->proj_words_est += proj;
    } else {
      ++P->direct_groups;
      P->direct_words_est += walk;
    }
    for (int64_t e = g0; e < g1; ++e) P->walk_nodes += P->ew[e] - P->elcp[e];
    g0 = g1;
  }
  P->gbeg.push_back(E);
  for (int64_t d = 0; d < N; ++d)
    if (isneed[d]) P->needpop.push_back((int32_t)d);
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st[2] = (double)P->proj_groups;
  st[3] = (double)P->direct_groups;
  st[4] = (double)P->aux;
  st[5] = (double)P->walk_nodes;
  st[6] = (double)P->need_slots;
  st[7] = P->proj_words_est;
  st[8] = P->direct_words_est;
  return P;
}

void pqlproj_free(void* p) { delete static_cast<ProjPlan*>(p); }

// Execution. out: counts of the caller's M rows. store (nullable): Known* that receives the counts of every request of
// the plan (caller rows and auxiliaries). st[1] execution secs.
int pqlproj_exec(void* p, const uint64_t* cols, int64_t W, int64_t K, int64_t block_words, int32_t threads,
                 int64_t* out, void* store, double* st) {
  auto* P = static_cast<ProjPlan*>(p);
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  const int nt = threads > 0 ? threads : 1;
  const int64_t R = P->R, E = (int64_t)P->er.size(), G = (int64_t)P->gd.size();
  auto t1 = std::chrono::steady_clock::now();
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  // full-column counts
  std::vector<uint64_t> pop(P->N, 0);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
  for (size_t i = 0; i < P->needpop.size(); ++i) {
    const uint64_t* c = cols + (int64_t)P->needpop[i] * W;
    pop[P->needpop[i]] = pop_tail(c, W, true, tail);
  }
  int maxslot = 0;
  for (int64_t g = 0; g < G; ++g) maxslot = std::max(maxslot, P->gnslot[g]);
  const int64_t nblocks = (W + block_words - 1) / block_words;
  std::vector<std::vector<uint64_t>> part(nt);
#pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    part[tid].assign(R, 0);
    uint64_t* cnt = part[tid].data();
    const int64_t stride = block_words + 4;
    std::vector<uint64_t> buf((size_t)kMaxW * stride);
    std::vector<uint64_t> proj((size_t)std::max(1, maxslot) * stride);
    std::vector<uint64_t> xm(stride);
    std::vector<int32_t> offw(block_words + 1);
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      for (int64_t g = 0; g < G; ++g) {
        const int32_t d = P->gd[g];
        const uint64_t* xd = cols + (int64_t)d * W + w0;
        for (int64_t i = 0; i < nw; ++i) xm[i] = xd[i];
        if (last) xm[nw - 1] &= tail;
        const int64_t e0 = P->gbeg[g], e1 = P->gbeg[g + 1];
        if (!P->gproj[g]) {
          auto col = [&](int32_t x) { return cols + (int64_t)x * W + w0; };
          if (P->op == 0) walk_entries<0>(*P, e0, e1, col, nw, xm.data(), buf.data(), stride, cnt);
          else walk_entries<1>(*P, e0, e1, col, nw, xm.data(), buf.data(), stride, cnt);
          continue;
        }
        // nonzero words of x_d with their bit offsets in the projected column (branch-free inner loops below)
        int64_t L = 0;
        for (int64_t i = 0; i < nw; ++i) {
          offw[i] = (int32_t)L;
          L += __builtin_popcountll(xm[i]);
        }
        if (L == 0) continue;
        const int64_t Lw = (L + 63) / 64;
        const int ns = P->gnslot[g];
        const int32_t* gdet = &P->gdet[P->gslot0[g]];
        const int64_t ps = Lw + 1;  // compact projected stride (one spare word for the spill)
        std::memset(proj.data(), 0, sizeof(uint64_t) * (size_t)ns * ps);
        for (int s = 0; s < ns; ++s) {
          const uint64_t* xj = cols + (int64_t)gdet[s] * W + w0;
          uint64_t* dst = proj.data() + (size_t)s * ps;
          // register accumulator (no read-modify-write chain through memory): offsets increase by <= 64 per word
          u128 acc = 0;
          int32_t curq = 0;
          for (int64_t z = 0; z < nw; ++z) {  // every word (a zero mask word adds nothing): sequential loads only
            const uint64_t v = _pext_u64(xj[z], xm[z]);
            const int32_t pos = offw[z];
            if ((pos >> 6) != curq) {
              dst[curq] = (uint64_t)acc;
              acc >>= 64;
              ++curq;
            }
            acc |= (u128)v << (pos & 63);
          }
          dst[curq] = (uint64_t)acc;
          dst[curq + 1] = (uint64_t)(acc >> 64);
        }
        auto col = [&](int32_t s) { return (const uint64_t*)(proj.data() + (size_t)s * ps); };
        if (P->op == 0) walk_entries<0>(*P, e0, e1, col, Lw, nullptr, buf.data(), stride, cnt);
        else walk_entries<1>(*P, e0, e1, col, Lw, nullptr, buf.data(), stride, cnt);
      }
    }
  }
  std::vector<uint64_t> a(R, 0);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t r = 0; r < R; ++r) {
    uint64_t s = 0;
    for (int i = 0; i < nt; ++i) s += part[i][r];
    a[r] = s;
  }
  // combine in nondecreasing weight
  std::vector<uint64_t> c(R, 0);
  for (int64_t k = 0; k < R; ++k) {
    const int64_t r = P->byw[k];
    const int w = P->w[r];
    if (w == 0) { c[r] = 0; continue; }
    if (r < P->M0 && P->alias[r] >= 0) continue;  // filled below
    if (w == 1) { c[r] = pop[P->cd[r]]; continue; }
    if (P->op == 1) { c[r] = a[r]; continue; }
    const uint64_t ct = P->tsrc[r] >= 0 ? c[P->tsrc[r]] : P->tval[r];
    c[r] = ct + pop[P->cd[r]] - 2 * a[r];
  }
  for (int64_t m = 0; m < P->M0; ++m) {
    const uint64_t v = P->alias[m] >= 0 ? c[P->alias[m]] : c[m];
    out[m] = (int64_t)v;
  }
  if (store) {
    std::vector<std::pair<Key, uint64_t>> kv;
    kv.reserve(R);
    for (int64_t r = 0; r < R; ++r)
      if (P->w[r] > 0 && !(r < P->M0 && P->alias[r] >= 0)) kv.emplace_back(tkey(&P->dets[r * kMaxW], P->w[r]), c[r]);
    __gnu_parallel::sort(kv.begin(), kv.end(), [](const std::pair<Key, uint64_t>& x, const std::pair<Key, uint64_t>& y) {
      return x.first < y.first;
    });
    std::vector<Key> nk;
    std::vector<uint64_t> nv;
    nk.reserve(kv.size());
    nv.reserve(kv.size());
    for (auto& x : kv) { nk.push_back(x.first); nv.push_back(x.second); }
    static_cast<Known*>(store)->merge(nk, nv);
  }
  st[1] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  (void)E;
  return 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------------------------
// Horizontal (shot-major) pair counting: AND counts m_ab = #{s : x_a[s] = x_b[s] = 1} of many detector pairs at
// once. Per cache line of 8 words (512 shots) every involved detector's bits are scanned into per-shot lists of fired
// detectors (local ids, ascending); each shot then increments a per-thread nd x nd counter for every pair of its fired
// detectors. Work ~ K * d^2 / 2 increments (d = involved detectors firing per shot) instead of P * K / 64 word ops.
// Parity counts follow from c_ab = c_a + c_b - 2 m_ab. Exact (integer counts; padding bits of the last word masked).
extern "C" {

// pairs: P x 2 int32 detector ids. out: P AND counts. st[0] secs. Returns -1 on bad input, -3 if nd > max_nd.
int pqlpair_and(const uint64_t* cols, int64_t N, int64_t W, int64_t K, const int32_t* pairs, int64_t P,
                int32_t threads, int32_t max_nd, uint64_t* out, double* st) {
  if (K <= 0 || W != (K + 63) / 64) return -1;
  auto t0 = std::chrono::steady_clock::now();
  const int nt = threads > 0 ? threads : 1;
  std::vector<int32_t> loc(N, -1), det;
  for (int64_t p = 0; p < 2 * P; ++p) {
    const int32_t d = pairs[p];
    if (d < 0 || d >= N) return -1;
    if (loc[d] < 0) { loc[d] = 0; }
  }
  for (int64_t d = 0; d < N; ++d)
    if (loc[d] >= 0) { loc[d] = (int32_t)det.size(); det.push_back((int32_t)d); }
  const int64_t nd = (int64_t)det.size();
  if (nd > max_nd) return -3;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int64_t nlines = (W + 7) / 8;
  std::vector<std::vector<uint32_t>> cnt(nt);
#pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    cnt[tid].assign((size_t)nd * nd, 0);
    uint32_t* C = cnt[tid].data();
    std::vector<int32_t> lst((size_t)512 * nd);  // per shot of the line: fired local ids (ascending)
    std::vector<int32_t> len(512);
#pragma omp for schedule(dynamic, 16)
    for (int64_t ln = 0; ln < nlines; ++ln) {
      const int64_t w0 = ln * 8, nw = std::min<int64_t>(8, W - w0);
      std::fill(len.begin(), len.end(), 0);
      for (int64_t j = 0; j < nd; ++j) {
        const uint64_t* c = cols + (int64_t)det[j] * W + w0;
        for (int64_t i = 0; i < nw; ++i) {
          uint64_t x = c[i];
          if (w0 + i == W - 1) x &= tail;
          while (x) {
            const int b = (int)(i * 64 + __builtin_ctzll(x));
            lst[(size_t)b * nd + len[b]++] = (int32_t)j;
            x &= x - 1;
          }
        }
      }
      for (int b = 0; b < 512; ++b) {
        const int L = len[b];
        const int32_t* f = &lst[(size_t)b * nd];
        for (int u = 0; u < L; ++u) {
          uint32_t* row = C + (size_t)f[u] * nd;
          for (int v = u + 1; v < L; ++v) ++row[f[v]];
        }
      }
    }
  }
  for (int64_t p = 0; p < P; ++p) {
    int32_t a = loc[pairs[2 * p]], b = loc[pairs[2 * p + 1]];
    if (a > b) std::swap(a, b);
    uint64_t s = 0;
    if (a == b) {  // degenerate pair (a, a): AND = the column count (not used by the generators)
      const uint64_t* c = cols + (int64_t)det[a] * W;
      s = pop_tail(c, W, true, tail);
    } else {
      for (int i = 0; i < nt; ++i) s += cnt[i][(size_t)a * nd + b];
    }
    out[p] = s;
  }
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return 0;
}

}  // extern "C"

// Tiled horizontal pair counting (same result as pqlpair_and): one pass builds the shot-major lists of fired
// involved detectors (CSR, int16 local ids, ascending); then each tile pair (I <= J) of the local id range, of width
// T, counts the co-firing pairs of every shot into a T x T counter that stays in L2, and answers the requested pairs
// of that tile. Tile pairs run in parallel; no per-thread full matrices, no reduction.
extern "C" {

int pqlpair_and_tiled(const uint64_t* cols, int64_t N, int64_t W, int64_t K, const int32_t* pairs, int64_t P,
                      int32_t threads, int32_t max_nd, int32_t T, uint64_t* out, double* st, uint64_t* detpop) {
  if (K <= 0 || W != (K + 63) / 64 || T <= 0) return -1;
  auto t0 = std::chrono::steady_clock::now();
  const int nt = threads > 0 ? threads : 1;
  std::vector<int32_t> loc(N, -1), det;
  for (int64_t p = 0; p < 2 * P; ++p) {
    const int32_t d = pairs[p];
    if (d < 0 || d >= N) return -1;
    loc[d] = 0;
  }
  for (int64_t d = 0; d < N; ++d)
    if (loc[d] >= 0) { loc[d] = (int32_t)det.size(); det.push_back((int32_t)d); }
  const int64_t nd = (int64_t)det.size();
  if (nd > max_nd || nd > 32767) return -3;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  // CSR: per shot the fired local ids, ascending. Pass 1 counts, pass 2 fills (both per 8-word line, in parallel).
  const int64_t nlines = (W + 7) / 8;
  std::vector<int64_t> off(K + 1, 0);
  std::vector<std::vector<uint64_t>> dpc(nt, std::vector<uint64_t>(nd, 0));
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
  for (int64_t ln = 0; ln < nlines; ++ln) {
    const int64_t w0 = ln * 8, nw = std::min<int64_t>(8, W - w0);
    int32_t c[512];
    std::fill(c, c + 512, 0);
    uint64_t* mypc = dpc[omp_get_thread_num()].data();
    for (int64_t j = 0; j < nd; ++j) {
      const uint64_t* col = cols + (int64_t)det[j] * W + w0;
      for (int64_t i = 0; i < nw; ++i) {
        uint64_t x = col[i];
        if (w0 + i == W - 1) x &= tail;
        mypc[j] += (uint64_t)__builtin_popcountll(x);
        while (x) { ++c[i * 64 + __builtin_ctzll(x)]; x &= x - 1; }
      }
    }
    for (int b = 0; b < 512; ++b) {
      const int64_t s = w0 * 64 + b;
      if (s < K) off[s + 1] = c[b];
    }
  }
  for (int64_t s = 0; s < K; ++s) off[s + 1] += off[s];
  if (detpop)
    for (int64_t j = 0; j < nd; ++j) {
      uint64_t t = 0;
      for (int i = 0; i < nt; ++i) t += dpc[i][j];
      detpop[det[j]] = t;
    }
  std::vector<int16_t> ids(off[K] + 1);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
  for (int64_t ln = 0; ln < nlines; ++ln) {
    const int64_t w0 = ln * 8, nw = std::min<int64_t>(8, W - w0);
    int32_t c[512];
    std::fill(c, c + 512, 0);
    for (int64_t j = 0; j < nd; ++j) {
      const uint64_t* col = cols + (int64_t)det[j] * W + w0;
      for (int64_t i = 0; i < nw; ++i) {
        uint64_t x = col[i];
        if (w0 + i == W - 1) x &= tail;
        while (x) {
          const int b = (int)(i * 64 + __builtin_ctzll(x));
          ids[off[w0 * 64 + b] + c[b]++] = (int16_t)j;
          x &= x - 1;
        }
      }
    }
  }
  // per shot, the first list position of each tile (ntile + 1 boundaries)
  const int ntile = (int)((nd + T - 1) / T);
  std::vector<int32_t> tb((size_t)K * (ntile + 1));
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t s = 0; s < K; ++s) {
    const int64_t a = off[s], e = off[s + 1];
    int64_t q = a;
    for (int t = 0; t <= ntile; ++t) {
      const int32_t lim = t * T;
      while (q < e && ids[q] < lim) ++q;
      tb[(size_t)s * (ntile + 1) + t] = (int32_t)(q - a);
    }
  }
  // requested pairs grouped by tile pair
  std::vector<std::pair<int64_t, int64_t>> rq(P);  // (tile-pair id, p)
  auto tpid = [&](int I, int J) { return (int64_t)I * ntile + J; };
  for (int64_t p = 0; p < P; ++p) {
    int32_t a = loc[pairs[2 * p]], b = loc[pairs[2 * p + 1]];
    if (a > b) std::swap(a, b);
    rq[p] = {tpid(a / T, b / T), p};
  }
  std::sort(rq.begin(), rq.end());
  std::vector<std::pair<int, int>> tps;
  for (int I = 0; I < ntile; ++I)
    for (int J = I; J < ntile; ++J) tps.emplace_back(I, J);
#pragma omp parallel num_threads(nt)
  {
    std::vector<uint32_t> Cm((size_t)T * T);
#pragma omp for schedule(dynamic, 1)
    for (size_t g = 0; g < tps.size(); ++g) {
      const int I = tps[g].first, J = tps[g].second;
      const int64_t id = tpid(I, J);
      auto lo = std::lower_bound(rq.begin(), rq.end(), std::make_pair(id, (int64_t)-1));
      if (lo == rq.end() || lo->first != id) continue;  // nothing requested in this tile pair
      std::fill(Cm.begin(), Cm.end(), 0);
      const int32_t bI = I * T, bJ = J * T;
      for (int64_t s = 0; s < K; ++s) {
        const int32_t* bnd = &tb[(size_t)s * (ntile + 1)];
        const int16_t* L = &ids[off[s]];
        const int32_t i0 = bnd[I], i1 = bnd[I + 1], j0 = bnd[J], j1 = bnd[J + 1];
        if (I == J) {
          for (int32_t u = i0; u < i1; ++u) {
            uint32_t* row = &Cm[(size_t)(L[u] - bI) * T];
            for (int32_t v = u + 1; v < i1; ++v) ++row[L[v] - bJ];
          }
        } else {
          for (int32_t u = i0; u < i1; ++u) {
            uint32_t* row = &Cm[(size_t)(L[u] - bI) * T];
            for (int32_t v = j0; v < j1; ++v) ++row[L[v] - bJ];
          }
        }
      }
      for (auto it = lo; it != rq.end() && it->first == id; ++it) {
        const int64_t p = it->second;
        int32_t a = loc[pairs[2 * p]], b = loc[pairs[2 * p + 1]];
        if (a > b) std::swap(a, b);
        out[p] = a == b ? 0 : Cm[(size_t)(a - bI) * T + (b - bJ)];
      }
    }
  }
  for (int64_t p = 0; p < P; ++p)  // degenerate (a, a): the column count
    if (pairs[2 * p] == pairs[2 * p + 1]) out[p] = pop_tail(cols + (int64_t)pairs[2 * p] * W, W, true, tail);
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return 0;
}

}  // extern "C"


// First-detector-major request order ("loc": first detector, then weight, then the remaining detectors), computed
// natively for PQL's no-sharing fallback (route v4). Rows: M x maxw, -1 padded, ascending detectors. Weight <= 8 keys
// (15-bit fields) fit in 128 bits; rows of weight > 8 keep their relative order after all others (never in v4 gated
// calls of the registered cells).
extern "C" int pqlorder_loc(const int32_t* masks, int64_t M, int32_t maxw, int32_t threads, int32_t* order) {
  const int nt = threads > 0 ? threads : 1;
  std::vector<std::pair<u128, int32_t>> e(M);
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t m = 0; m < M; ++m) {
    int32_t d[16];
    int w = 0;
    for (int j = 0; j < maxw && w < 16; ++j)
      if (masks[m * maxw + j] >= 0) d[w++] = masks[m * maxw + j];
    u128 k;
    if (w == 0) {
      k = 0;
    } else if (w <= 8) {
      k = (u128)(uint64_t)d[0] << 113 | (u128)(uint64_t)w << 109;
      for (int j = 1; j < w; ++j) k |= (u128)(uint64_t)(d[j] + 1) << (15 * (7 - j));
    } else {
      k = ~(u128)0;
    }
    e[m] = {k, (int32_t)m};
  }
  if (nt > 1)
    __gnu_parallel::stable_sort(e.begin(), e.end(), [](const std::pair<u128, int32_t>& a, const std::pair<u128, int32_t>& b) {
      return a.first < b.first;
    });
  else
    std::stable_sort(e.begin(), e.end(), [](const std::pair<u128, int32_t>& a, const std::pair<u128, int32_t>& b) {
      return a.first < b.first;
    });
  for (int64_t m = 0; m < M; ++m) order[m] = e[m].second;
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// No-sharing pass in one native call (repair attempt 5, design review: a true early bypass). Rows are taken straight from
// the caller's mask array (no plan object), ordered first-detector-major (or as given), and counted with the
// register-fused XOR / AND kernel either block-parallel (threads take shot blocks, per-thread partial counts) or
// mask-parallel (threads take disjoint request ranges over all words: no partial arrays, no reduction; for small K).
// Also exposed to B2 as a kernel variant (pqlb2_fused_mp) so that this engineering improvement is not PQL's alone.
namespace {

template <int OP>
inline void count_mask_parallel(const uint64_t* cols, int64_t W, const int32_t* rows, int32_t maxw, const int32_t* ord,
                                int64_t M, int nt, uint64_t tail, int64_t* out) {
#pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
  for (int64_t q = 0; q < M; ++q) {
    const int64_t r = ord ? ord[q] : q;
    const uint64_t* c[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw && w < kMaxW; ++j)
      if (rows[r * maxw + j] >= 0) c[w++] = cols + (int64_t)rows[r * maxw + j] * W;
    out[r] = w == 0 ? 0 : (int64_t)fused_w<OP>(c, w, W, true, tail);
  }
}

template <int OP>
inline void count_block_parallel(const uint64_t* cols, int64_t W, const int32_t* rows, int32_t maxw, const int32_t* ord,
                                 int64_t M, int nt, int64_t block_words, uint64_t tail, int64_t* out) {
  const int64_t nblocks = (W + block_words - 1) / block_words;
  std::vector<std::vector<uint64_t>> part(nt);
#pragma omp parallel num_threads(nt)
  {
    part[omp_get_thread_num()].assign(M, 0);
    uint64_t* cnt = part[omp_get_thread_num()].data();
#pragma omp for schedule(dynamic, 1)
    for (int64_t b = 0; b < nblocks; ++b) {
      const int64_t w0 = b * block_words;
      const int64_t nw = std::min(block_words, W - w0);
      const bool last = (w0 + nw == W);
      for (int64_t q = 0; q < M; ++q) {
        const int64_t r = ord ? ord[q] : q;
        const uint64_t* c[kMaxW];
        int w = 0;
        for (int j = 0; j < maxw && w < kMaxW; ++j)
          if (rows[r * maxw + j] >= 0) c[w++] = cols + (int64_t)rows[r * maxw + j] * W + w0;
        if (w) cnt[r] += fused_w<OP>(c, w, nw, last, tail);
      }
    }
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t r = 0; r < M; ++r) {
    uint64_t s = 0;
    for (int i = 0; i < nt; ++i) s += part[i][r];
    out[r] = (int64_t)s;
  }
}

// Repair attempt 13: column reuse of a call, rho = (sum of request weights) / (distinct detectors). Block-parallel
// pays (each column block stays in cache while many requests read it) only where rho is large; at low rho the
// mask-parallel pass (no per-thread partial arrays, no reduction, no per-block request loop) is faster.
double g_mp_rho = 16.0;

inline double call_rho(const int32_t* rows, int64_t M, int32_t maxw) {
  const int64_t E = M * maxw;
  int32_t mx = -1;
  int64_t s = 0;
  for (int64_t i = 0; i < E; ++i)
    if (rows[i] >= 0) { ++s; if (rows[i] > mx) mx = rows[i]; }
  if (mx < 0) return 0.0;
  std::vector<uint8_t> seen((size_t)mx + 1, 0);
  int64_t nu = 0;
  for (int64_t i = 0; i < E; ++i)
    if (rows[i] >= 0 && !seen[rows[i]]) { seen[rows[i]] = 1; ++nu; }
  return (double)s / (double)nu;
}

}  // namespace

extern "C" {

void pql_set_mp_rho(double r) { g_mp_rho = r; }

// rows: M x maxw int32, -1 padded, each row's detectors distinct (any order). order_mode 0 = as given, 1 = loc
// (first-detector-major, computed here). par_mode 0 = block-parallel, 1 = mask-parallel, 2 = by column reuse
// (mask-parallel iff rho <= g_mp_rho; repair attempt 13). op 0 = parity, 1 = AND.
// st[0] = wall secs of the whole call (parse, order, count).
int pql_direct(const int32_t* rows, int64_t M, int32_t maxw, const uint64_t* cols, int64_t W, int64_t K,
               int64_t block_words, int32_t threads, int32_t op, int32_t order_mode, int32_t par_mode, int64_t* out,
               double* st) {
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0 || maxw > kMaxW) return -1;
  auto t0 = std::chrono::steady_clock::now();
  const int nt = threads > 0 ? threads : 1;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  std::vector<int32_t> ord;
  double order_secs = 0.0;
  if (order_mode == 1) {
    auto to = std::chrono::steady_clock::now();
    ord.resize(M);
    pqlorder_loc(rows, M, maxw, nt, ord.data());
    order_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - to).count();
  }
  const int32_t* o = order_mode == 1 ? ord.data() : nullptr;
  if (par_mode == 2) par_mode = call_rho(rows, M, maxw) <= g_mp_rho ? 1 : 0;  // repair attempt 13: by column reuse
  if (par_mode == 1) {
    if (op == 0) count_mask_parallel<0>(cols, W, rows, maxw, o, M, nt, tail, out);
    else count_mask_parallel<1>(cols, W, rows, maxw, o, M, nt, tail, out);
  } else {
    if (op == 0) count_block_parallel<0>(cols, W, rows, maxw, o, M, nt, block_words, tail, out);
    else count_block_parallel<1>(cols, W, rows, maxw, o, M, nt, block_words, tail, out);
  }
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st[2] = order_secs;  // callers pass st with >= 4 entries (pql_small: st[1] = reads)
  st[3] = (double)par_mode;  // repair 20 (F7 physical-path rule): the layout actually used (1 mask-, 0 block-parallel)
  return 0;
}

// B2 kernel variant: mask-parallel register-fused pass over a plan's requests (timer over the counting only, like
// pqlb2_fused's).
int pqlb2_fused_mp(void* p, const uint64_t* cols, int64_t W, int64_t K, int32_t threads, const int32_t* order,
                   int32_t op, int64_t* out, double* secs) {
  auto* P = static_cast<Plan*>(p);
  if (K <= 0 || W != (K + 63) / 64) return -1;
  const int64_t M = P->M;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  const int nt = threads > 0 ? threads : 1;
  auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
  for (int64_t q = 0; q < M; ++q) {
    const int64_t r = order ? order[q] : q;
    const int w = P->rwt[r];
    if (w == 0) { out[r] = 0; continue; }
    const uint64_t* c[kMaxW];
    for (int j = 0; j < w; ++j) c[j] = cols + (int64_t)P->rd[r * kMaxW + j] * W;
    out[r] = (int64_t)(op == 0 ? fused_w<0>(c, w, W, true, tail) : fused_w<1>(c, w, W, true, tail));
  }
  secs[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return 0;
}

}  // extern "C"

// Repair attempt 23 (prereg/M2.md F11 a, method v20): mp_words < 0 asks for the block-parallel layout at the session block
// (the caller's matched-layout rule); otherwise mask-parallel iff W <= mp_words, else by column reuse (repair 13).
static inline int32_t small_par_mode(int64_t W, int64_t mp_words) { return mp_words < 0 ? 0 : (W <= mp_words ? 1 : 2); }

// Small-call fast path (repair attempt 7): the M1-A5 gate evaluated natively and, if the call is small, the native
// no-sharing pass — one ctypes call per small call (Python's per-call work was ~60 us at 8 threads, against B2 passes
// of ~0.16 ms per call on R1-d7Z-r13). gate_ns: max(gate_ns, plan_ratio x plan_ns_per_mask x M / threads) computed by
// the caller from M (cheap); reads and the B2 prediction cr x reads x W / threads are computed here.
// Returns 0 if handled (out filled, st[0] = native secs), 1 if not small (nothing done; st[1] = reads), < 0 on error.
extern "C" int pql_small(const int32_t* rows, int64_t M, int32_t maxw, const uint64_t* cols, int64_t W, int64_t K,
                         int64_t block_words, int32_t threads, int32_t op, double cr, double gate_ns,
                         int64_t order_words, int64_t mp_words, int64_t* out, double* st) {
  const int nt = threads > 0 ? threads : 1;
  int64_t reads = 0;
  const int64_t E = M * maxw;
  // repair attempt 13: E bounds the reads from above, so a call whose bound is under the gate is small without a scan
  if (cr * (double)E * (double)W / nt < gate_ns) {
    st[1] = -1.0;  // reads not counted (the call is small by the bound)
    return pql_direct(rows, M, maxw, cols, W, K, block_words, threads, op, W >= order_words ? 1 : 0,
                      small_par_mode(W, mp_words), out, st);
  }
  if (nt > 1 && E >= 16384) {  // repair attempt 12: the gate's read count in parallel on larger calls
#pragma omp parallel for num_threads(nt) schedule(static) reduction(+ : reads)
    for (int64_t i = 0; i < E; ++i) reads += rows[i] >= 0;
  } else {
    for (int64_t i = 0; i < E; ++i) reads += rows[i] >= 0;
  }
  st[1] = (double)reads;
  if (cr * (double)reads * (double)W / nt >= gate_ns) return 1;
  return pql_direct(rows, M, maxw, cols, W, K, block_words, threads, op, W >= order_words ? 1 : 0,
                    small_par_mode(W, mp_words), out, st);
}

// Repair attempt 22 (prereg/M2.md F10, method v19): the dispatch screens' call statistics in one native pass, the
// same numbers the Python screens computed with numpy reductions and np.unique: st[0] = reads (entries >= 0),
// st[1] = rows of weight exactly 2, st[2] = distinct detectors (ids in [0, n)). rows: M x maxw, -1 padded.
extern "C" int pql_call_stats(const int32_t* rows, int64_t M, int32_t maxw, int64_t n, int32_t threads, double* st) {
  const int nt = (threads > 0 && M * maxw >= 16384) ? threads : 1;
  int64_t reads = 0, w2 = 0;
  std::vector<uint8_t> seen((size_t)nt * (size_t)(n > 0 ? n : 1), 0);
  int bad = 0;
#pragma omp parallel num_threads(nt) reduction(+ : reads, w2) reduction(| : bad)
  {
    const int t = nt > 1 ? omp_get_thread_num() : 0;
    uint8_t* sn = seen.data() + (size_t)t * (size_t)n;
#pragma omp for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
      const int32_t* r = rows + i * maxw;
      int w = 0;
      for (int j = 0; j < maxw; ++j) {
        const int32_t d = r[j];
        if (d < 0) continue;
        ++w;
        if (d >= n) { bad = 1; continue; }
        sn[d] = 1;
      }
      reads += w;
      w2 += w == 2;
    }
  }
  if (bad) return -1;
  int64_t distinct = 0;
  for (int64_t d = 0; d < n; ++d) {
    uint8_t s = 0;
    for (int t = 0; t < nt; ++t) s |= seen[(size_t)t * (size_t)n + (size_t)d];
    distinct += s;
  }
  st[0] = (double)reads;
  st[1] = (double)w2;
  st[2] = (double)distinct;
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Compiled shared post-processing for H-d (identical code for every arm): Arms Alg. 3 as gen.alg3_post orders it —
// supports by decreasing cardinality (the caller passes them in that order), for each support s:
// acc = sum over subsets b of s (itertools.combinations order: by size, then lexicographic) of (-1)^|b| omega(b),
// omega(b) = -ln(1 - 2 (1 + c_b) / (K + 2)) (omega(empty) uses c = 0); val = -2 acc / 2^|s|; then val -= psi[a] for
// every earlier support a that contains s as a proper subset, in the order they were registered. One replicate per
// column of the count matrix (bootstrap resamples / jackknife replicates), replicates in parallel.
// Also the W5 jackknife count adjustment: replicate r omits shot idx[r]; its counts are the full counts minus the
// omitted shot's parity bit for every mask (the per-mask step every arm gets).
namespace {
inline Key sub_key(const int32_t* d, int w) { return tkey(d, w); }
}  // namespace

extern "C" {

// sup: S x maxw (-1 padded, ascending detectors), in the processing order. masks: M x maxw rows with counts cnt
// (M x R, row-major) for every nonempty subset of every support. kv: R values of K. psi: S x R output.
int pql_alg3_post(const int32_t* sup, int64_t S, const int32_t* masks, int64_t M, int32_t maxw, const int64_t* cnt,
                  int32_t R, const double* kv, int32_t threads, double* psi) {
  if (maxw > kMaxW) return -1;
  // count index: sorted (key, row)
  std::vector<std::pair<Key, int64_t>> idx(M);
  for (int64_t m = 0; m < M; ++m) {
    int w;
    idx[m] = {key_of(masks + m * maxw, maxw, &w), m};
  }
  std::sort(idx.begin(), idx.end(), [](const std::pair<Key, int64_t>& a, const std::pair<Key, int64_t>& b) {
    return a.first < b.first;
  });
  auto row_of = [&](const Key& q) -> int64_t {
    auto it = std::lower_bound(idx.begin(), idx.end(), std::make_pair(q, (int64_t)-1),
                               [](const std::pair<Key, int64_t>& a, const std::pair<Key, int64_t>& b) { return a.first < b.first; });
    return (it != idx.end() && it->first == q) ? it->second : -1;
  };
  // per support: its subsets' rows in combinations order (size, then lexicographic), the sign, and the list of
  // earlier supports containing it (sup_of), built in the Python order
  std::vector<int> sw(S);
  std::vector<std::vector<int64_t>> subrow(S);  // -1 = the empty subset
  std::vector<std::vector<int8_t>> subsign(S);
  std::vector<std::pair<Key, int64_t>> supkey(S);
  for (int64_t s = 0; s < S; ++s) {
    int32_t d[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw; ++j)
      if (sup[s * maxw + j] >= 0) d[w++] = sup[s * maxw + j];
    std::sort(d, d + w);
    sw[s] = w;
    supkey[s] = {sub_key(d, w), s};
    for (int r = 0; r <= w; ++r) {  // combinations of size r in lexicographic order
      std::vector<int> c(r);
      for (int i = 0; i < r; ++i) c[i] = i;
      while (true) {
        int32_t b[kMaxW];
        for (int i = 0; i < r; ++i) b[i] = d[c[i]];
        int64_t row = -1;
        if (r > 0) {
          row = row_of(sub_key(b, r));
          if (row < 0) return -2;  // a subset count is missing
        }
        subrow[s].push_back(row);
        subsign[s].push_back((r % 2) ? -1 : 1);
        int i = r - 1;
        while (i >= 0 && c[i] == w - r + i) --i;
        if (i < 0) break;
        ++c[i];
        for (int j = i + 1; j < r; ++j) c[j] = c[j - 1] + 1;
      }
    }
  }
  // sup_of: for support s (in order), every proper subset b of s that is itself a support processed later gets s
  // appended (Python: sup_of[b].append(s) for b != s, consumed when b is processed)
  std::vector<std::pair<Key, int64_t>> sk(supkey);
  std::sort(sk.begin(), sk.end(), [](const std::pair<Key, int64_t>& a, const std::pair<Key, int64_t>& b) { return a.first < b.first; });
  std::vector<std::vector<int64_t>> supof(S);
  for (int64_t s = 0; s < S; ++s) {
    int32_t d[kMaxW];
    for (int j = 0; j < sw[s]; ++j) d[j] = 0;
    int w = 0;
    for (int j = 0; j < maxw; ++j)
      if (sup[s * maxw + j] >= 0) d[w++] = sup[s * maxw + j];
    std::sort(d, d + w);
    const int full = (1 << w) - 1;
    // enumerate proper nonempty subsets in combinations order (any order works for membership; append order must be
    // the support order s, which this outer loop guarantees)
    for (int mask = 1; mask < full; ++mask) {
      int32_t b[kMaxW];
      int r = 0;
      for (int j = 0; j < w; ++j)
        if (mask >> j & 1) b[r++] = d[j];
      const Key q = sub_key(b, r);
      auto it = std::lower_bound(sk.begin(), sk.end(), std::make_pair(q, (int64_t)-1),
                                 [](const std::pair<Key, int64_t>& a, const std::pair<Key, int64_t>& c2) { return a.first < c2.first; });
      if (it != sk.end() && it->first == q && it->second > s) supof[it->second].push_back(s);
    }
  }
  const int nt = threads > 0 ? threads : 1;
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int32_t r = 0; r < R; ++r) {
    const double K = kv[r];
    for (int64_t s = 0; s < S; ++s) {
      double acc = 0.0;
      for (size_t i = 0; i < subrow[s].size(); ++i) {
        const int64_t row = subrow[s][i];
        const double c = row < 0 ? 0.0 : (double)cnt[row * R + r];
        const double om = -std::log(1.0 - 2.0 * (1.0 + c) / (K + 2.0));
        acc += subsign[s][i] * om;
      }
      double val = -2.0 * acc / (double)(1LL << sw[s]);
      for (int64_t a : supof[s]) val -= psi[a * R + r];
      psi[s * R + r] = val;
    }
  }
  return 0;
}

// W5 jackknife adjustment: out[m * R + r] = cnt[m] - parity of mask m at shot idx[r].
int pql_jackknife_counts(const int32_t* masks, int64_t M, int32_t maxw, const uint64_t* cols, int64_t W,
                         const int64_t* cnt, const int64_t* idx, int32_t R, int32_t threads, int64_t* out) {
  const int nt = threads > 0 ? threads : 1;
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t m = 0; m < M; ++m) {
    for (int32_t r = 0; r < R; ++r) {
      const int64_t sh = idx[r], wd = sh >> 6, bt = sh & 63;
      uint64_t p = 0;
      for (int j = 0; j < maxw; ++j) {
        const int32_t d = masks[m * maxw + j];
        if (d >= 0) p ^= (cols[(int64_t)d * W + wd] >> bt) & 1ULL;
      }
      out[m * R + r] = cnt[m] - (int64_t)p;
    }
  }
  return 0;
}

}  // extern "C"

// Repair attempt 8 (c): moments of pairs from the preceding parity call (route v4), native and parallel.
// pql_mfp_check: returns 1 iff rows == last (M x maxw, both) and every row has weight <= 2; then (repair attempt 12)
// pop[d] = c[i] for every single-detector row i = (d) with pop[d] < 0 (the parity count of a singleton is its column
// count), and need[d] = 1 for every detector d of a pair row with pop[d] still < 0. Returns 0 otherwise (nothing
// marked). Row 0 is checked serially first, so a call that differs exits without a parallel region.
extern "C" int pql_mfp_check(const int32_t* rows, const int32_t* last, int64_t M, int32_t maxw, int64_t* pop,
                             uint8_t* need, const int64_t* c, int32_t threads) {
  const int nt = threads > 0 ? threads : 1;
  if (M <= 0) return 0;
  for (int j = 0; j < maxw; ++j)
    if (rows[j] != last[j]) return 0;
  if (maxw > 2 && rows[2] >= 0) return 0;
  int ok = 1;
#pragma omp parallel for num_threads(nt) schedule(static) reduction(& : ok)
  for (int64_t i = 0; i < M; ++i) {
    const int32_t* a = rows + i * maxw;
    const int32_t* b = last + i * maxw;
    int good = 1;
    for (int j = 0; j < maxw; ++j) good &= (a[j] == b[j]);
    if (maxw > 2) good &= (a[2] < 0);
    ok &= good;
  }
  if (!ok) return 0;
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t i = 0; i < M; ++i) {
    const int32_t d = rows[i * maxw];
    if (d >= 0 && (maxw < 2 || rows[i * maxw + 1] < 0) && pop[d] < 0) pop[d] = c[i];  // benign: equal values
  }
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t i = 0; i < M; ++i) {
    if (maxw < 2 || rows[i * maxw + 1] < 0) continue;
    for (int j = 0; j < 2; ++j) {
      const int32_t d = rows[i * maxw + j];
      if (pop[d] < 0) need[d] = 1;  // benign race: every writer stores 1
    }
  }
  return 1;
}

// pql_mfp_apply: out[i] = pop[a] for a single, (pop[a] + pop[b] - c[i]) / 2 for a pair (all pops known).
extern "C" void pql_mfp_apply(const int32_t* rows, int64_t M, int32_t maxw, const int64_t* c, const int64_t* pop,
                              int64_t* out, int32_t threads) {
  const int nt = threads > 0 ? threads : 1;
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t i = 0; i < M; ++i) {
    const int32_t a = rows[i * maxw], b = maxw > 1 ? rows[i * maxw + 1] : -1;
    out[i] = a < 0 ? 0 : (b < 0 ? pop[a] : (pop[a] + pop[b] - c[i]) / 2);
  }
}

// Repair attempt 9: AND moments from the parity store (Walsh-Hadamard identity), native and parallel.
// For each row y (weight w <= max_w): if the parity count of every nonempty subset of y is in the store P,
// out[i] = 2^-w * sum_{S subset y} (-1)^|S| (K - 2 c_S) (c_empty = 0) and found[i] = 1; else found[i] = 0.
extern "C" int64_t pql_mom_from_pstore(void* pk, const int32_t* rows, int64_t M, int32_t maxw, int64_t K,
                                       int32_t max_w, int64_t* out, uint8_t* found, int32_t threads) {
  auto* P = static_cast<Known*>(pk);
  const int nt = threads > 0 ? threads : 1;
  int64_t n = 0;
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256) reduction(+ : n)
  for (int64_t i = 0; i < M; ++i) {
    int32_t d[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw; ++j)
      if (rows[i * maxw + j] >= 0 && w < kMaxW) d[w++] = rows[i * maxw + j];
    found[i] = 0;
    out[i] = 0;
    if (w == 0 || w > max_w) continue;
    std::sort(d, d + w);
    int64_t acc = K;  // S = empty: (+1)(K - 0)
    bool ok = true;
    int32_t sub[kMaxW];
    for (uint32_t s = 1; s < (1u << w) && ok; ++s) {
      int k = 0;
      for (int j = 0; j < w; ++j)
        if (s >> j & 1u) sub[k++] = d[j];
      const int64_t f = P->find(tkey(sub, k));
      if (f < 0) { ok = false; break; }
      const int64_t term = K - 2 * (int64_t)P->v[f];
      acc += (k & 1) ? -term : term;
    }
    if (!ok) continue;
    out[i] = acc >> w;  // exact: acc is a multiple of 2^w
    found[i] = 1;
    ++n;
  }
  return n;
}

// ---------------------------------------------------------------------------------------------------------------
// Repair attempt 14 (design review): exact result retention for route v4 — moment reuse, moments reconstructed from
// retained parity answers, and (switchable) history-triggered XOR + AND co-counting.
// A store (MomStore) holds packets that REFERENCE a call's mask rows (M x maxw, left-packed, the caller keeps them
// alive and unmodified) and its exact counts (-1 = no value). Rows are expected in the client's (weight,
// lexicographic) order: each weight's rows are found as a segment by binary search on the row weight, and a request is
// found by galloping from a per-thread hint with plain row comparisons. Nothing is validated when a packet is added:
// a packet whose rows are not in that order can only cause misses (equality of rows is exact, so a hit is always the
// right count), and every miss is counted by the usual route.
namespace {

struct MomPack {
  const int32_t* rows = nullptr;
  int32_t maxw = 0;
  int64_t M = 0;
  const int64_t* v = nullptr;
  int64_t seg[kMaxW + 2];  // rows of weight w: [seg[w], seg[w + 1]) (weights assumed nondecreasing)
};
struct MomStore {
  std::vector<MomPack> p;
};

int g_co_two = 1;  // 1: co-count by two back-to-back passes per row (L1-hot); 0: one pass, two accumulators
int g_co_hs = -1;  // popcount of the one-pass co-counting kernel: -1 = as g_hs, 0 = nibble lookup, 1 = Harley-Seal

inline int cmp_row(const int32_t* a, const int32_t* b, int w) {
  for (int j = 0; j < w; ++j)
    if (a[j] != b[j]) return a[j] < b[j] ? -1 : 1;
  return 0;
}

inline int lp_weight(const int32_t* row, int32_t maxw) {  // weight of a left-packed row
  int w = 0;
  while (w < maxw && row[w] >= 0) ++w;
  return w;
}

// Weight of a left-packed row and whether it is canonical (detectors strictly ascending, nothing after the padding).
inline int row_info(const int32_t* row, int32_t maxw, bool* canon) {
  int w = 0;
  bool a = true;
  while (w < maxw && row[w] >= 0) {
    if (w > 0 && row[w] <= row[w - 1]) a = false;
    ++w;
  }
  for (int j = w; j < maxw; ++j)
    if (row[j] >= 0) a = false;
  *canon = a;
  return w;
}

MomPack make_pack(const int32_t* rows, int64_t M, int32_t maxw, const int64_t* v) {
  MomPack P;
  P.rows = rows;
  P.maxw = maxw;
  P.M = M;
  P.v = v;
  for (int w = 0; w <= kMaxW + 1; ++w) {  // first row of weight >= w (binary search; weights assumed nondecreasing)
    int64_t lo = 0, hi = M;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (lp_weight(rows + mid * maxw, maxw) < w) lo = mid + 1;
      else hi = mid;
    }
    P.seg[w] = lo;
  }
  return P;
}

// Galloping search for row q (weight w) in P's weight-w segment from a hint; returns its row index or -1.
inline int64_t gallop_find(const MomPack& P, int w, int64_t& hint, const int32_t* q) {
  const int64_t b = P.seg[w], e = P.seg[w + 1];
  if (b >= e) return -1;
  const int32_t mw = P.maxw;
  auto R = [&](int64_t i) { return P.rows + i * mw; };
  const int64_t h = hint < b ? b : (hint < e ? hint : e - 1);
  // a row equals q only if it also has weight exactly w (a heavier row with q as its prefix compares equal on w entries;
  // it can sit in a "weight-w segment" only if the packet's rows are not in weight order)
  auto eqw = [&](int64_t i) { return w >= mw || R(i)[w] < 0; };
  const int c0 = cmp_row(R(h), q, w);
  if (c0 == 0 && eqw(h)) { hint = h + 1; return h; }
  int64_t lo, hi;  // the first row >= q lies in [lo, hi)
  if (c0 < 0) {
    int64_t step = 1;
    lo = h + 1;
    hi = h + 1;
    while (hi < e && cmp_row(R(hi), q, w) < 0) { lo = hi + 1; step <<= 1; hi = h + step; }
    hi = std::min(e, hi + 1);
  } else {
    int64_t step = 1;
    hi = h;
    lo = h - 1;
    while (lo > b && cmp_row(R(lo), q, w) > 0) { hi = lo; step <<= 1; lo = h - step; }
    if (lo < b) lo = b;
    hi = hi + 1;
  }
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (cmp_row(R(mid), q, w) < 0) lo = mid + 1;
    else hi = mid;
  }
  hint = lo;
  for (int64_t i = lo; i < e && cmp_row(R(i), q, w) == 0; ++i)  // equal prefixes: the exact-weight row, if any
    if (eqw(i)) { hint = i + 1; return i; }
  return -1;
}

// Value of row q (weight w >= 2, canonical) in store S, or -1. hint: one per packet (np <= 64 tracked).
inline int64_t ms_find(const MomStore& S, int w, const int32_t* q, int64_t* hint) {
  const int np = (int)S.p.size();
  for (int p = np - 1; p >= 0; --p) {  // newest first
    const auto& P = S.p[p];
    int64_t tmp = 0;
    int64_t& h = p < 64 ? hint[p] : tmp;
    const int64_t f = gallop_find(P, w, h, q);
    if (f >= 0 && P.v[f] >= 0) return P.v[f];
  }
  return -1;
}

// XOR and AND popcounts of the same WT columns over n words (last word masked with tail), from one set of loads.
template <int WT>
inline void fused2(const uint64_t* const* c, int64_t n, uint64_t tail, uint64_t* sx, uint64_t* sa) {
  const int64_t m = n - 1;
  int64_t i = 0;
  uint64_t x_s = 0, a_s = 0;
  const bool hs = g_co_hs < 0 ? (g_hs != 0) : (g_co_hs != 0);
  if (hs) {
    constexpr int64_t CH = 256;
    alignas(32) __m256i bx[CH], ba[CH];
    const int64_t nv = m / 4;
    for (int64_t v0 = 0; v0 < nv; v0 += CH) {
      const int64_t cnt = std::min<int64_t>(CH, nv - v0);
      for (int64_t v = 0; v < cnt; ++v) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[0] + 4 * (v0 + v)));
        __m256i a = x;
        for (int j = 1; j < WT; ++j) {
          const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[j] + 4 * (v0 + v)));
          x = _mm256_xor_si256(x, y);
          a = _mm256_and_si256(a, y);
        }
        bx[v] = x;
        ba[v] = a;
      }
      x_s += hs_pop([&](int64_t v) { return bx[v]; }, cnt);
      a_s += hs_pop([&](int64_t v) { return ba[v]; }, cnt);
    }
    i = nv * 4;
  } else {
    __m256i ax = _mm256_setzero_si256(), aa = _mm256_setzero_si256();
    for (; i + 4 <= m; i += 4) {
      __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[0] + i));
      __m256i a = x;
      for (int j = 1; j < WT; ++j) {
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[j] + i));
        x = _mm256_xor_si256(x, y);
        a = _mm256_and_si256(a, y);
      }
      ax = _mm256_add_epi64(ax, popcnt256(x));
      aa = _mm256_add_epi64(aa, popcnt256(a));
    }
    x_s = hsum(ax);
    a_s = hsum(aa);
  }
  for (; i < n; ++i) {
    uint64_t x = c[0][i], a = c[0][i];
    for (int j = 1; j < WT; ++j) { x ^= c[j][i]; a &= c[j][i]; }
    if (i == n - 1) { x &= tail; a &= tail; }
    x_s += (uint64_t)__builtin_popcountll(x);
    a_s += (uint64_t)__builtin_popcountll(a);
  }
  *sx = x_s;
  *sa = a_s;
}

inline void fused2_w(const uint64_t* const* c, int w, int64_t n, uint64_t tail, uint64_t* sx, uint64_t* sa) {
  switch (w) {
    case 2: fused2<2>(c, n, tail, sx, sa); return;
    case 3: fused2<3>(c, n, tail, sx, sa); return;
    case 4: fused2<4>(c, n, tail, sx, sa); return;
    case 5: fused2<5>(c, n, tail, sx, sa); return;
    case 6: fused2<6>(c, n, tail, sx, sa); return;
    case 7: fused2<7>(c, n, tail, sx, sa); return;
    case 8: fused2<8>(c, n, tail, sx, sa); return;
    default:
      *sx = fused_w<0>(c, w, n, true, tail);
      *sa = fused_w<1>(c, w, n, true, tail);
      return;
  }
}

// Mask-parallel parity pass that also produces the AND count of every row of weight topw (>= 2) into co (else -1).
inline void count_mask_parallel_co(const uint64_t* cols, int64_t W, const int32_t* rows, int32_t maxw,
                                   const int32_t* ord, int64_t M, int nt, uint64_t tail, int topw, int64_t* out,
                                   int64_t* co) {
#pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
  for (int64_t q = 0; q < M; ++q) {
    const int64_t r = ord ? ord[q] : q;
    const uint64_t* c[kMaxW];
    int w = 0;
    for (int j = 0; j < maxw && w < kMaxW; ++j)
      if (rows[r * maxw + j] >= 0) c[w++] = cols + (int64_t)rows[r * maxw + j] * W;
    co[r] = -1;
    if (w == 0) { out[r] = 0; continue; }
    if (w == topw && g_co_two) {
      out[r] = (int64_t)fused_w<0>(c, w, W, true, tail);
      co[r] = (int64_t)fused_w<1>(c, w, W, true, tail);
    } else if (w == topw) {
      uint64_t sx, sa;
      fused2_w(c, w, W, tail, &sx, &sa);
      out[r] = (int64_t)sx;
      co[r] = (int64_t)sa;
    } else {
      out[r] = (int64_t)fused_w<0>(c, w, W, true, tail);
    }
  }
}

}  // namespace

extern "C" {

void* pql_ms_new() { return new MomStore(); }
void pql_ms_free(void* s) { delete static_cast<MomStore*>(s); }
int64_t pql_ms_size(void* s) { return (int64_t)static_cast<MomStore*>(s)->p.size(); }
void pql_set_co_hs(int32_t v) { g_co_hs = v; }
void pql_set_co_two(int32_t v) { g_co_two = v; }

// Registers a packet referencing rows (M x maxw) and counts v (-1 = none); the caller keeps both alive and unchanged.
// Weight-1 rows (the leading segment) set pop[d] = v[i] where pop[d] < 0 and v[i] >= 0 (a singleton's parity count
// is its AND count). O(log M) plus the singleton segment.
void pql_ms_add(void* s, const int32_t* rows, int64_t M, int32_t maxw, const int64_t* v, int64_t* pop) {
  auto* S = static_cast<MomStore*>(s);
  MomPack P = make_pack(rows, M, maxw, v);
  if (pop)  // the segment is inferred assuming nondecreasing weights; write true singletons only
    for (int64_t i = P.seg[1]; i < P.seg[2]; ++i) {
      const int32_t* r = rows + i * maxw;
      if (r[0] >= 0 && (maxw < 2 || r[1] < 0) && v[i] >= 0 && pop[r[0]] < 0) pop[r[0]] = v[i];
    }
  S->p.push_back(P);
}

// Looks up every row: weight 0 -> 0; weight 1 -> pop[d] (if >= 0); weight >= 2 (canonical) -> the packets. found[i]
// = 1 if answered. Returns the number found.
int64_t pql_ms_get(void* s, const int32_t* rows, int64_t M, int32_t maxw, const int64_t* pop, int64_t* out,
                   uint8_t* found, int32_t threads) {
  auto* S = static_cast<MomStore*>(s);
  const int nt = threads > 0 ? threads : 1;
  int64_t nf = 0;
#pragma omp parallel num_threads(M >= 4096 ? nt : 1) reduction(+ : nf)
  {
    int64_t hint[64] = {0};
#pragma omp for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
      const int32_t* row = rows + i * maxw;
      found[i] = 0;
      out[i] = 0;
      bool canon;
      const int w = row_info(row, maxw, &canon);
      if (w == 0) { found[i] = 1; ++nf; continue; }
      if (!canon) continue;
      int64_t val = -1;
      if (w == 1) val = pop ? pop[row[0]] : -1;
      else val = ms_find(*S, w, row, hint);
      if (val >= 0) { out[i] = val; found[i] = 1; ++nf; }
    }
  }
  return nf;
}

// AND moments from retained parity answers (store ps; singletons from pop): for each row of weight 2..max_w whose
// every nonempty subset has a known parity count c_B, out[i] = 2^-w * sum_{B subset A} (-1)^|B| (K - 2 c_B) (c_empty =
// 0) and found[i] = 1. Rows of other weights, non-canonical rows and rows with an unknown subset get found[i] = 0.
int64_t pql_mom_from_par(void* ps, const int32_t* rows, int64_t M, int32_t maxw, int64_t K, const int64_t* pop,
                         int32_t max_w, int64_t* out, uint8_t* found, int32_t threads) {
  auto* S = static_cast<MomStore*>(ps);
  const int nt = threads > 0 ? threads : 1;
  int64_t nf = 0;
#pragma omp parallel num_threads(M >= 2048 ? nt : 1) reduction(+ : nf)
  {
    int64_t hint[kMaxW + 1][64];
    for (int w = 0; w <= kMaxW; ++w)
      for (int p = 0; p < 64; ++p) hint[w][p] = 0;
#pragma omp for schedule(static)
    for (int64_t i = 0; i < M; ++i) {
      const int32_t* row = rows + i * maxw;
      found[i] = 0;
      out[i] = 0;
      bool canon;
      const int w = row_info(row, maxw, &canon);
      if (!canon || w < 2 || w > max_w) continue;
      int64_t acc = K;  // B = empty
      bool ok = true;
      int32_t sub[kMaxW];
      for (uint32_t m = 1; m < (1u << w) && ok; ++m) {
        int k = 0;
        for (int j = 0; j < w; ++j)
          if (m >> j & 1u) sub[k++] = row[j];
        const int64_t c = k == 1 ? pop[sub[0]] : ms_find(*S, k, sub, hint[k]);
        if (c < 0) { ok = false; break; }
        const int64_t term = K - 2 * c;
        acc += (k & 1) ? -term : term;
      }
      if (!ok) continue;
      out[i] = acc >> w;  // exact: acc is a multiple of 2^w
      found[i] = 1;
      ++nf;
    }
  }
  return nf;
}

// History trigger: returns 1 iff every row of q (a moment call) equals, in order, a row of last (the preceding parity
// call): the parity -> moment correspondence of a level. Independently of the result, sets pop[d] from last's
// singleton rows (their parity counts lastc) where pop[d] < 0. Serial.
int pql_ms_match(const int32_t* q, int64_t Mq, const int32_t* last, int64_t Ml, int32_t maxw, const int64_t* lastc,
                 int64_t* pop) {
  for (int64_t r = 0; r < Ml; ++r) {
    const int32_t* row = last + r * maxw;
    if (row[0] >= 0 && (maxw < 2 || row[1] < 0) && pop[row[0]] < 0) pop[row[0]] = lastc[r];
  }
  int64_t j = 0;
  for (int64_t i = 0; i < Mq; ++i) {
    const int32_t* a = q + i * maxw;
    while (j < Ml && std::memcmp(a, last + j * maxw, sizeof(int32_t) * maxw) != 0) ++j;
    if (j == Ml) return 0;
    ++j;
  }
  return 1;
}

// pql_small for a parity call with co-counting. Gate as pql_small (returns 1 if not small, st[1] = reads or -1 if
// small by the bound). If small and run mask-parallel, co[r] = the AND count of every row of the top weight (the
// weight of the last row, >= 2), else -1. Otherwise (block-parallel, or top weight < 2) it counts as pql_small and co
// stays -1. st[0] = native secs of the whole call, st[2] = order secs. The caller registers (rows, co) as a packet.
int pql_small_co(const int32_t* rows, int64_t M, int32_t maxw, const uint64_t* cols, int64_t W, int64_t K,
                 int64_t block_words, int32_t threads, double cr, double gate_ns, int64_t order_words,
                 int64_t mp_words, int64_t* co, int64_t* out, double* st) {
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0 || maxw > kMaxW) return -1;
  auto t0 = std::chrono::steady_clock::now();
  const int nt = threads > 0 ? threads : 1;
  const int64_t E = M * maxw;
  if (cr * (double)E * (double)W / nt < gate_ns) {
    st[1] = -1.0;
  } else {
    int64_t reads = 0;
    if (nt > 1 && E >= 16384) {
#pragma omp parallel for num_threads(nt) schedule(static) reduction(+ : reads)
      for (int64_t i = 0; i < E; ++i) reads += rows[i] >= 0;
    } else {
      for (int64_t i = 0; i < E; ++i) reads += rows[i] >= 0;
    }
    st[1] = (double)reads;
    if (cr * (double)reads * (double)W / nt >= gate_ns) return 1;
  }
  const bool mp = mp_words >= 0 && (W <= mp_words || call_rho(rows, M, maxw) <= g_mp_rho);  // F11 a: < 0 = block-parallel
  const int topw = M > 0 ? lp_weight(rows + (M - 1) * maxw, maxw) : 0;
  if (!mp || topw < 2) {
    const double r1 = st[1];
    for (int64_t i = 0; i < M; ++i) co[i] = -1;
    const int rc = pql_direct(rows, M, maxw, cols, W, K, block_words, threads, 0, W >= order_words ? 1 : 0,
                              mp ? 1 : 0, out, st);
    st[1] = r1;
    st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rc;
  }
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  std::vector<int32_t> ord;
  double order_secs = 0.0;
  if (W >= order_words) {
    auto to = std::chrono::steady_clock::now();
    ord.resize(M);
    pqlorder_loc(rows, M, maxw, nt, ord.data());
    order_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - to).count();
  }
  count_mask_parallel_co(cols, W, rows, maxw, ord.empty() ? nullptr : ord.data(), M, nt, tail, topw, out, co);
  st[0] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st[2] = order_secs;
  st[3] = 1.0;  // mask-parallel
  return 0;
}

}  // extern "C"

// Repair attempt 15: singleton parity counts of a parity call (its leading weight-1 segment, found by binary search on
// the row weight; rows in the client's weight order) into pop[d] where pop[d] < 0. A singleton's parity count is its
// AND count. Out-of-order rows only leave pop entries unset (they are then counted when needed).
extern "C" void pql_pop_singles(const int32_t* rows, int64_t M, int32_t maxw, const int64_t* c, int64_t* pop) {
  int64_t lo = 0, hi = M;  // first row of weight >= 2
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (lp_weight(rows + mid * maxw, maxw) < 2) lo = mid + 1;
    else hi = mid;
  }
  for (int64_t i = 0; i < lo; ++i) {
    const int32_t* row = rows + i * maxw;
    if (row[0] >= 0 && (maxw < 2 || row[1] < 0) && pop[row[0]] < 0) pop[row[0]] = c[i];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Repair attempt 18 (design review, modified G2): new-level moments of triples and quadruples from exact scalar summaries.
//   triple:    q_ab = 4 m_ab - c_a - c_b;      m_abc  = (2 c_abc + q_ab + q_ac + q_bc) / 8
//   quadruple: g_abc = c_abc + 4 m_abc;        m_abcd = (g_abc + g_abd + g_acd + g_bcd - c_a - c_b - c_c - c_d
//                                                         - 2 c_abcd) / 16
// c = parity counts (singletons: pop; the request's own parity: positional, from the preceding parity call over the
// same rows), m = AND counts. The lower-order summaries come from a retained packet (rows of one weight, ascending
// detectors, lexicographic order) through a first-detector directory (offsets per detector, O(rows) to build) and a
// binary search inside that detector's segment. A request whose dependencies are missing, whose row is not canonical
// or whose division is not exact gets found = 0 (counted by the usual route). Returns the number found, or -1 if the
// packet is not in order (nothing derived).
namespace {

struct Dir {  // rows (n x w, stride mw) sorted lexicographically; off[d] .. off[d + 1] = rows with first detector d
  const int32_t* rows;
  int32_t mw, w;
  int64_t n;
  std::vector<int64_t> off;
};

bool dir_build(Dir& D, const int32_t* rows, int64_t n, int32_t mw, int w, int64_t N) {
  D.rows = rows; D.mw = mw; D.w = w; D.n = n;
  D.off.assign(N + 2, 0);
  for (int64_t i = 0; i < n; ++i) {
    const int32_t* r = rows + i * mw;
    bool canon;
    if (row_info(r, mw, &canon) != w || !canon) return false;
    if (r[0] >= N) return false;
    if (i > 0 && cmp_row(rows + (i - 1) * mw, r, w) >= 0) return false;
    ++D.off[r[0] + 1];
  }
  for (int64_t d = 0; d <= N; ++d) D.off[d + 1] += D.off[d];
  return true;
}

inline int64_t dir_find(const Dir& D, const int32_t* q) {  // q: w ascending detectors
  int64_t lo = D.off[q[0]], hi = D.off[q[0] + 1];
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    const int c = cmp_row(D.rows + mid * D.mw, q, D.w);
    if (c == 0) return mid;
    if (c < 0) lo = mid + 1;
    else hi = mid;
  }
  return -1;
}

}  // namespace

extern "C" {

// Triples. prs: retained pair packet (rows Mp x mw, AND counts pm). tri: the call's rows (Mt x mw) with their parity
// counts tc (positional). out_m: AND counts, out_g: g summaries (both -1 where not found). pop: singleton counts.
int64_t pql_qg_triples(const int32_t* prs, int64_t Mp, int32_t mw, const int64_t* pm, const int64_t* pop, int64_t N,
                       const int32_t* tri, int64_t Mt, const int64_t* tc, int64_t* out_m, int64_t* out_g,
                       uint8_t* found, int32_t threads) {
  Dir D;
  if (!dir_build(D, prs, Mp, mw, 2, N)) return -1;
  const int nt = threads > 0 ? threads : 1;
  int64_t nf = 0;
#pragma omp parallel for num_threads(Mt >= 2048 ? nt : 1) schedule(static) reduction(+ : nf)
  for (int64_t i = 0; i < Mt; ++i) {
    const int32_t* r = tri + i * mw;
    found[i] = 0;
    out_m[i] = -1;
    out_g[i] = -1;
    bool canon;
    if (row_info(r, mw, &canon) != 3 || !canon) continue;
    const int32_t a = r[0], b = r[1], c = r[2];
    if (c >= N || pop[a] < 0 || pop[b] < 0 || pop[c] < 0) continue;
    const int32_t p1[2] = {a, b}, p2[2] = {a, c}, p3[2] = {b, c};
    const int64_t i1 = dir_find(D, p1), i2 = dir_find(D, p2), i3 = dir_find(D, p3);
    if (i1 < 0 || i2 < 0 || i3 < 0 || pm[i1] < 0 || pm[i2] < 0 || pm[i3] < 0) continue;
    const int64_t q = (4 * pm[i1] - pop[a] - pop[b]) + (4 * pm[i2] - pop[a] - pop[c]) + (4 * pm[i3] - pop[b] - pop[c]);
    const int64_t num = 2 * tc[i] + q;
    if (num < 0 || (num & 7)) continue;  // never for consistent counts
    out_m[i] = num >> 3;
    out_g[i] = tc[i] + 4 * out_m[i];
    found[i] = 1;
    ++nf;
  }
  return nf;
}

// Quadruples. trs: retained triple packet (rows Mt x mw, g summaries tg). quad: the call's rows (Mq x mw) with their
// parity counts qc (positional). out_m: AND counts (-1 where not found).
int64_t pql_qg_quads(const int32_t* trs, int64_t Mt, int32_t mw, const int64_t* tg, const int64_t* pop, int64_t N,
                     const int32_t* quad, int64_t Mq, const int64_t* qc, int64_t* out_m, uint8_t* found,
                     int32_t threads) {
  Dir D;
  if (!dir_build(D, trs, Mt, mw, 3, N)) return -1;
  const int nt = threads > 0 ? threads : 1;
  int64_t nf = 0;
#pragma omp parallel for num_threads(Mq >= 2048 ? nt : 1) schedule(static) reduction(+ : nf)
  for (int64_t i = 0; i < Mq; ++i) {
    const int32_t* r = quad + i * mw;
    found[i] = 0;
    out_m[i] = -1;
    bool canon;
    if (row_info(r, mw, &canon) != 4 || !canon) continue;
    const int32_t a = r[0], b = r[1], c = r[2], d = r[3];
    if (d >= N || pop[a] < 0 || pop[b] < 0 || pop[c] < 0 || pop[d] < 0) continue;
    const int32_t t1[3] = {a, b, c}, t2[3] = {a, b, d}, t3[3] = {a, c, d}, t4[3] = {b, c, d};
    const int64_t j1 = dir_find(D, t1), j2 = dir_find(D, t2), j3 = dir_find(D, t3), j4 = dir_find(D, t4);
    if (j1 < 0 || j2 < 0 || j3 < 0 || j4 < 0 || tg[j1] < 0 || tg[j2] < 0 || tg[j3] < 0 || tg[j4] < 0) continue;
    const int64_t num = tg[j1] + tg[j2] + tg[j3] + tg[j4] - pop[a] - pop[b] - pop[c] - pop[d] - 2 * qc[i];
    if (num < 0 || (num & 15)) continue;
    out_m[i] = num >> 4;
    found[i] = 1;
    ++nf;
  }
  return nf;
}

}  // extern "C"
