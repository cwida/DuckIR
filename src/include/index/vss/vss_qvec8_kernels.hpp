#pragma once

#include "duckdb/common/helper.hpp"
#include "duckdb/common/typedefs.hpp"

#include <cstdint>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace duckdb {

// Distance kernels on QVEC8 codes, without a dequantized copy of the row. A row x has x_i = base + step * c_i, so its
// base and step are scalars that factor out of the sums: the kernels only sum over the codes, and the caller combines
// the sums with base and step once per row.

// Σ a_i·b_i, Σ b_i and Σ b_i², exact
struct QVec8CodeSums {
	uint64_t dot = 0;
	uint64_t sum = 0;
	uint64_t sum_of_squares = 0;
};

// Σ q_i·c_i (float), with Σ c_i and Σ c_i² (exact)
struct QVec8FloatSums {
	float dot = 0;
	uint64_t sum = 0;
	uint64_t sum_of_squares = 0;
};

// The SIMD loops sum into 32-bit lanes; blocks of this many dimensions cannot overflow them (each lane sums at most
// QVEC8_KERNEL_BLOCK / 4 products of at most 255²)
static constexpr idx_t QVEC8_KERNEL_BLOCK = 32768;

inline QVec8CodeSums QVec8DotCodes(const uint8_t *a, const uint8_t *b, const idx_t count) {
	QVec8CodeSums sums;
	idx_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
	const uint8x16_t ones = vdupq_n_u8(1);
	while (i + 16 <= count) {
		const idx_t block_end = i + MinValue<idx_t>(QVEC8_KERNEL_BLOCK, (count - i) / 16 * 16);
		uint32x4_t dot = vdupq_n_u32(0), sum = vdupq_n_u32(0), sum_of_squares = vdupq_n_u32(0);
		for (; i < block_end; i += 16) {
			const uint8x16_t va = vld1q_u8(a + i);
			const uint8x16_t vb = vld1q_u8(b + i);
			dot = vdotq_u32(dot, va, vb);
			sum = vdotq_u32(sum, vb, ones);
			sum_of_squares = vdotq_u32(sum_of_squares, vb, vb);
		}
		sums.dot += vaddvq_u32(dot);
		sums.sum += vaddvq_u32(sum);
		sums.sum_of_squares += vaddvq_u32(sum_of_squares);
	}
#elif defined(__AVX2__)
	// Widened to 16 bits: _mm256_madd_epi16 multiplies and adds pairs into 32-bit lanes
	const __m256i ones = _mm256_set1_epi16(1);
	const auto horizontal_sum = [](__m256i v) {
		const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
		const __m128i s2 = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
		return static_cast<uint32_t>(
		    _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)))));
	};
	while (i + 16 <= count) {
		const idx_t block_end = i + MinValue<idx_t>(QVEC8_KERNEL_BLOCK, (count - i) / 16 * 16);
		__m256i dot = _mm256_setzero_si256(), sum = dot, sum_of_squares = dot;
		for (; i < block_end; i += 16) {
			const __m256i va = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
			const __m256i vb = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
			dot = _mm256_add_epi32(dot, _mm256_madd_epi16(va, vb));
			sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vb, ones));
			sum_of_squares = _mm256_add_epi32(sum_of_squares, _mm256_madd_epi16(vb, vb));
		}
		sums.dot += horizontal_sum(dot);
		sums.sum += horizontal_sum(sum);
		sums.sum_of_squares += horizontal_sum(sum_of_squares);
	}
#endif
	for (; i < count; i++) {
		const uint32_t va = a[i];
		const uint32_t vb = b[i];
		sums.dot += va * vb;
		sums.sum += vb;
		sums.sum_of_squares += vb * vb;
	}
	return sums;
}

// Σ (q_i - (base + step·c_i))², computed per dimension, so without the cancellation of an expanded form
inline float QVec8SquaredDistance(const float *query, const float base, const float step, const uint8_t *codes,
                                  const idx_t count) {
	float distance = 0;
	idx_t i = 0;
#if defined(__ARM_NEON)
	const float32x4_t vbase = vdupq_n_f32(base);
	const float32x4_t vstep = vdupq_n_f32(step);
	float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0, acc2 = acc0, acc3 = acc0;
	const auto accumulate = [&](float32x4_t &acc, const float *q, uint16x4_t c) {
		const float32x4_t diff = vfmsq_f32(vsubq_f32(vld1q_f32(q), vbase), vstep, vcvtq_f32_u32(vmovl_u16(c)));
		acc = vfmaq_f32(acc, diff, diff);
	};
	for (; i + 16 <= count; i += 16) {
		const uint8x16_t c = vld1q_u8(codes + i);
		const uint16x8_t low = vmovl_u8(vget_low_u8(c));
		const uint16x8_t high = vmovl_u8(vget_high_u8(c));
		accumulate(acc0, query + i, vget_low_u16(low));
		accumulate(acc1, query + i + 4, vget_high_u16(low));
		accumulate(acc2, query + i + 8, vget_low_u16(high));
		accumulate(acc3, query + i + 12, vget_high_u16(high));
	}
	distance = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
#elif defined(__AVX2__) && defined(__FMA__)
	const __m256 vbase = _mm256_set1_ps(base);
	const __m256 vstep = _mm256_set1_ps(step);
	__m256 acc0 = _mm256_setzero_ps(), acc1 = acc0;
	for (; i + 16 <= count; i += 16) {
		const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(codes + i));
		const __m256 c0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c));
		const __m256 c1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(c, 8)));
		const __m256 d0 = _mm256_fnmadd_ps(vstep, c0, _mm256_sub_ps(_mm256_loadu_ps(query + i), vbase));
		const __m256 d1 = _mm256_fnmadd_ps(vstep, c1, _mm256_sub_ps(_mm256_loadu_ps(query + i + 8), vbase));
		acc0 = _mm256_fmadd_ps(d0, d0, acc0);
		acc1 = _mm256_fmadd_ps(d1, d1, acc1);
	}
	const __m256 acc = _mm256_add_ps(acc0, acc1);
	__m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
	s = _mm_add_ps(s, _mm_movehl_ps(s, s));
	s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
	distance = _mm_cvtss_f32(s);
#endif
	for (; i < count; i++) {
		const float diff = query[i] - (base + step * static_cast<float>(codes[i]));
		distance += diff * diff;
	}
	return distance;
}

// Σ q_i·c_i with Σ c_i and Σ c_i²
inline QVec8FloatSums QVec8DotFloat(const float *query, const uint8_t *codes, const idx_t count) {
	QVec8FloatSums sums;
	idx_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
	const uint8x16_t ones = vdupq_n_u8(1);
	float32x4_t dot0 = vdupq_n_f32(0), dot1 = dot0, dot2 = dot0, dot3 = dot0;
	while (i + 16 <= count) {
		const idx_t block_end = i + MinValue<idx_t>(QVEC8_KERNEL_BLOCK, (count - i) / 16 * 16);
		uint32x4_t sum = vdupq_n_u32(0), sum_of_squares = vdupq_n_u32(0);
		for (; i < block_end; i += 16) {
			const uint8x16_t c = vld1q_u8(codes + i);
			sum = vdotq_u32(sum, c, ones);
			sum_of_squares = vdotq_u32(sum_of_squares, c, c);
			const uint16x8_t low = vmovl_u8(vget_low_u8(c));
			const uint16x8_t high = vmovl_u8(vget_high_u8(c));
			dot0 = vfmaq_f32(dot0, vld1q_f32(query + i), vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))));
			dot1 = vfmaq_f32(dot1, vld1q_f32(query + i + 4), vcvtq_f32_u32(vmovl_u16(vget_high_u16(low))));
			dot2 = vfmaq_f32(dot2, vld1q_f32(query + i + 8), vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))));
			dot3 = vfmaq_f32(dot3, vld1q_f32(query + i + 12), vcvtq_f32_u32(vmovl_u16(vget_high_u16(high))));
		}
		sums.sum += vaddvq_u32(sum);
		sums.sum_of_squares += vaddvq_u32(sum_of_squares);
	}
	sums.dot = vaddvq_f32(vaddq_f32(vaddq_f32(dot0, dot1), vaddq_f32(dot2, dot3)));
#endif
	for (; i < count; i++) {
		const uint32_t c = codes[i];
		sums.dot += query[i] * static_cast<float>(c);
		sums.sum += c;
		sums.sum_of_squares += c * c;
	}
	return sums;
}

} // namespace duckdb
