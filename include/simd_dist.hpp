#pragma once
#include <cstddef>
#include <immintrin.h>

inline float l2_sq_avx2(const float* __restrict a, const float* __restrict b, std::size_t d) {
    __m256 sum = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 7 < d; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 diff = _mm256_sub_ps(va, vb);
        sum = _mm256_fmadd_ps(diff, diff, sum);
    }
    alignas(32) float buf[8];
    _mm256_store_ps(buf, sum);
    float res = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        res += diff * diff;
    }
    return res;
}
