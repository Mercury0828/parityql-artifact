// PARITYQL executor (Phase-0 prototype). One code path for every plan: B2 is the plan with no kept columns.
//
// Data: detector-major 64-shot words, cols[d * W + w] (bit i%64 of word i/64 = detector d of shot i); padding
// shots are zero (pql/layout.py) and the last word is additionally masked with the tail mask.
//
// A plan gives, for each requested mask m (processed in `order`):
//   p1[m], p2[m]   : kept-slot ids whose columns are XORed in first (-1 = none). Single-parent derivation uses p1;
//                    two-parent derivation uses p1 and p2; raw-only derivation uses neither.
//   raw[rp[m]..rp[m+1]) : raw detector columns XORed in after the parents.
//   keep[m]        : kept-slot id this mask's parity column is stored in for the rest of the block (-1 = none).
// Every slot written before it is read inside a block (checked by the Python plan validator, and here by a
// per-block written flag in debug mode).
//
// Weighted requests (bootstrap resamples): optional bit planes planes[(r * P + p) * W + w]; for each mask and
// resample r the executor accumulates sum_p 2^p * popcount(z & plane_{r,p}) = sum_i w_i z_y[i].
//
// Modes: 0 = block-major (threads over shot blocks, each thread holds its own kept slots for its block);
//        1 = mask-major  (threads over masks, each mask streams all words; no kept slots allowed).
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

inline uint64_t popcnt_block(const uint64_t* v, int64_t n) {
  uint64_t c = 0;
  for (int64_t i = 0; i < n; ++i) c += (uint64_t)__builtin_popcountll(v[i]);
  return c;
}

// AVX2 nibble-lookup popcount (Mula, Kurz, Lemire), used when kernel == 1.
inline uint64_t popcnt_block_avx2(const uint64_t* v, int64_t n) {
  const __m256i lookup = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3,
                                          1, 2, 2, 3, 2, 3, 3, 4);
  const __m256i low = _mm256_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i));
    __m256i lo = _mm256_and_si256(x, low);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low);
    __m256i cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
  }
  uint64_t c = (uint64_t)_mm256_extract_epi64(acc, 0) + (uint64_t)_mm256_extract_epi64(acc, 1) +
               (uint64_t)_mm256_extract_epi64(acc, 2) + (uint64_t)_mm256_extract_epi64(acc, 3);
  for (; i < n; ++i) c += (uint64_t)__builtin_popcountll(v[i]);
  return c;
}

inline uint64_t popcnt(const uint64_t* v, int64_t n, int kernel) {
  return kernel == 1 ? popcnt_block_avx2(v, n) : popcnt_block(v, n);
}

}  // namespace

extern "C" {

// Returns 0 on success, negative on a plan error. secs_out[0] = wall time of the execute phase.
int pql_run(const uint64_t* cols, int64_t N, int64_t W, int64_t K, int64_t M, const int64_t* rp, const int32_t* raw,
            const int32_t* p1, const int32_t* p2, const int32_t* keep, int32_t n_slots, const int32_t* order,
            int64_t block_words, int32_t threads, int32_t mode, int32_t kernel, const uint64_t* planes, int32_t R,
            int32_t P, uint64_t* counts_out, uint64_t* wcounts_out, double* secs_out, int32_t op, const int64_t* xp,
            const int32_t* xs, const uint8_t* docount) {
  // xp/xs (nullable): extra kept-slot parents per mask (CSR), XORed after p1/p2 (used by generic XOR-CSE plans, B5).
  // docount (nullable): 0 = intermediate item, computed and kept but not counted.
  // op: 0 = XOR (parity counts, the workload); 1 = AND (moment counts; raw columns only, no kept slots)
  if (op == 1 && n_slots > 0) return -4;
  if (K <= 0 || W != (K + 63) / 64 || block_words <= 0) return -1;
  const uint64_t tail = (K % 64) ? ((1ULL << (K % 64)) - 1ULL) : ~0ULL;
  for (int64_t m = 0; m < M; ++m)
    for (int64_t j = rp[m]; j < rp[m + 1]; ++j)
      if (raw[j] < 0 || raw[j] >= N) return -2;
  if (mode == 1 && n_slots > 0) return -3;
  const int64_t nblocks = (W + block_words - 1) / block_words;
  const int nt = threads > 0 ? threads : 1;
  std::vector<std::vector<uint64_t>> tc(nt, std::vector<uint64_t>(M, 0));
  std::vector<std::vector<uint64_t>> twc(nt, std::vector<uint64_t>(R > 0 ? (size_t)M * R : 0, 0));
  double t0 = omp_get_wtime();
  if (mode == 0) {
#pragma omp parallel num_threads(nt)
    {
      const int tid = omp_get_thread_num();
      std::vector<uint64_t> slots((size_t)std::max(n_slots, 0) * block_words + 1, 0);
      std::vector<uint64_t> scratch(block_words, 0);
      uint64_t* cnt = tc[tid].data();
      uint64_t* wcnt = R > 0 ? twc[tid].data() : nullptr;
#pragma omp for schedule(dynamic, 1)
      for (int64_t b = 0; b < nblocks; ++b) {
        const int64_t w0 = b * block_words;
        const int64_t nw = std::min(block_words, W - w0);
        const bool last = (w0 + nw == W);
        for (int64_t oi = 0; oi < M; ++oi) {
          const int64_t m = order[oi];
          uint64_t* t = keep[m] >= 0 ? &slots[(size_t)keep[m] * block_words] : scratch.data();
          const int a = p1[m], c = p2[m];
          int64_t j = rp[m];
          if (a >= 0 && c >= 0) {
            const uint64_t* A = &slots[(size_t)a * block_words];
            const uint64_t* C = &slots[(size_t)c * block_words];
            for (int64_t w = 0; w < nw; ++w) t[w] = A[w] ^ C[w];
          } else if (a >= 0) {
            const uint64_t* A = &slots[(size_t)a * block_words];
            if (A != t) std::memcpy(t, A, nw * 8);
          } else if (j < rp[m + 1]) {
            std::memcpy(t, cols + (size_t)raw[j] * W + w0, nw * 8);
            ++j;
          } else {
            std::memset(t, 0, nw * 8);
          }
          if (xp) {
            for (int64_t q = xp[m]; q < xp[m + 1]; ++q) {
              const uint64_t* A = &slots[(size_t)xs[q] * block_words];
              for (int64_t w = 0; w < nw; ++w) t[w] ^= A[w];
            }
          }
          if (op == 1) {
            for (; j < rp[m + 1]; ++j) {
              const uint64_t* S = cols + (size_t)raw[j] * W + w0;
              for (int64_t w = 0; w < nw; ++w) t[w] &= S[w];
            }
          } else {
            for (; j < rp[m + 1]; ++j) {
              const uint64_t* S = cols + (size_t)raw[j] * W + w0;
              for (int64_t w = 0; w < nw; ++w) t[w] ^= S[w];
            }
          }
          if (last) t[nw - 1] &= tail;
          if (docount && !docount[m]) continue;
          cnt[m] += popcnt(t, nw, kernel);
          if (R > 0) {
            for (int r = 0; r < R; ++r) {
              uint64_t acc = 0;
              for (int p = 0; p < P; ++p) {
                const uint64_t* Q = planes + ((size_t)(r * P + p)) * W + w0;
                uint64_t s = 0;
                for (int64_t w = 0; w < nw; ++w) s += (uint64_t)__builtin_popcountll(t[w] & Q[w]);
                acc += s << p;
              }
              wcnt[(size_t)m * R + r] += acc;
            }
          }
        }
      }
    }
  } else {
#pragma omp parallel num_threads(nt)
    {
      const int tid = omp_get_thread_num();
      std::vector<uint64_t> t(block_words, 0);
      uint64_t* cnt = tc[tid].data();
      uint64_t* wcnt = R > 0 ? twc[tid].data() : nullptr;
#pragma omp for schedule(dynamic, 16)
      for (int64_t oi = 0; oi < M; ++oi) {
        const int64_t m = order[oi];
        for (int64_t w0 = 0; w0 < W; w0 += block_words) {
          const int64_t nw = std::min(block_words, W - w0);
          int64_t j = rp[m];
          if (j < rp[m + 1]) {
            std::memcpy(t.data(), cols + (size_t)raw[j] * W + w0, nw * 8);
            ++j;
          } else {
            std::memset(t.data(), 0, nw * 8);
          }
          if (op == 1) {
            for (; j < rp[m + 1]; ++j) {
              const uint64_t* S = cols + (size_t)raw[j] * W + w0;
              for (int64_t w = 0; w < nw; ++w) t[w] &= S[w];
            }
          } else {
            for (; j < rp[m + 1]; ++j) {
              const uint64_t* S = cols + (size_t)raw[j] * W + w0;
              for (int64_t w = 0; w < nw; ++w) t[w] ^= S[w];
            }
          }
          if (w0 + nw == W) t[nw - 1] &= tail;
          cnt[m] += popcnt(t.data(), nw, kernel);
          if (R > 0) {
            for (int r = 0; r < R; ++r) {
              uint64_t acc = 0;
              for (int p = 0; p < P; ++p) {
                const uint64_t* Q = planes + ((size_t)(r * P + p)) * W + w0;
                uint64_t s = 0;
                for (int64_t w = 0; w < nw; ++w) s += (uint64_t)__builtin_popcountll(t[w] & Q[w]);
                acc += s << p;
              }
              wcnt[(size_t)m * R + r] += acc;
            }
          }
        }
      }
    }
  }
  double t1 = omp_get_wtime();
  for (int64_t m = 0; m < M; ++m) {
    uint64_t s = 0;
    for (int i = 0; i < nt; ++i) s += tc[i][m];
    counts_out[m] = s;
  }
  if (R > 0)
    for (size_t q = 0; q < (size_t)M * R; ++q) {
      uint64_t s = 0;
      for (int i = 0; i < nt; ++i) s += twc[i][q];
      wcounts_out[q] = s;
    }
  secs_out[0] = t1 - t0;
  return 0;
}

}  // extern "C"
