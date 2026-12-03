#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <random>

#include "duckdb/storage/storage_info.hpp"

namespace duckdb {

// Generate a rotation matrix suitable for PDXearch's ADSampling pruning algorithm.
//
// Based on https://github.com/cwida/PDX/blob/main/python/pdxearch/preprocessors.py#L39
//
// TODO: Only worth it above 4096 dimensions: a blocked Householder QR on skmeans::Sgemm (LAPACK's sgeqrf + sorgqr)
// builds the same matrix 4-8x faster than Eigen.
[[nodiscard]] inline unique_ptr<float[]> GenerateRandomRotationMatrix(const size_t num_dimensions, const int32_t seed) {
	auto rotation_matrix = make_uniq_array<float>(num_dimensions * num_dimensions);

	std::mt19937 gen(seed);
	std::normal_distribution<float> normal_dist;

	Eigen::MatrixXf random_matrix {
	    Eigen::MatrixXf::Zero(static_cast<Eigen::Index>(num_dimensions), static_cast<Eigen::Index>(num_dimensions))};
	for (idx_t i = 0; i < num_dimensions; ++i) {
		for (idx_t j = 0; j < num_dimensions; ++j) {
			random_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = normal_dist(gen);
		}
	}

	const Eigen::HouseholderQR<Eigen::MatrixXf> qr {random_matrix};
	const Eigen::MatrixXf transformation_matrix {qr.householderQ()};

	for (idx_t i = 0; i < num_dimensions; ++i) {
		for (idx_t j = 0; j < num_dimensions; ++j) {
			rotation_matrix[i * num_dimensions + j] =
			    transformation_matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
		}
	}

	return rotation_matrix;
}

// The rotation of a u4 index before its SAQ fit: its rows stay as they are until the fit's rotation replaces it.
[[nodiscard]] inline unique_ptr<float[]> GenerateIdentityRotationMatrix(const size_t num_dimensions) {
	auto rotation_matrix = make_uniq_array<float>(num_dimensions * num_dimensions);
	Eigen::Map<Eigen::MatrixXf>(rotation_matrix.get(), static_cast<Eigen::Index>(num_dimensions),
	                            static_cast<Eigen::Index>(num_dimensions))
	    .setIdentity();
	return rotation_matrix;
}

// False when the embedding has a NaN or infinite value, or values whose squares overflow.
[[nodiscard]] inline bool IsFiniteEmbedding(const float *const embedding, const size_t num_dimensions) {
	return std::isfinite(
	    Eigen::Map<const Eigen::VectorXf>(embedding, static_cast<Eigen::Index>(num_dimensions)).squaredNorm());
}

static constexpr idx_t MAX_SELECTIVITY_N_PROBE_SCALE = 4;

// n_probe scaled by the inverse selectivity (capped): filtered searches examine as many rows as unfiltered ones.
[[nodiscard]] inline idx_t ScaleNProbeBySelectivity(const idx_t n_probe, const idx_t num_rows,
                                                    const idx_t num_passing_rows) {
	const idx_t scale = num_passing_rows == 0 ? 1 : num_rows / num_passing_rows;
	return n_probe * MinValue<idx_t>(MAX_SELECTIVITY_N_PROBE_SCALE, MaxValue<idx_t>(1, scale));
}

} // namespace duckdb
