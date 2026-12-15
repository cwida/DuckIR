#pragma once

#include <Eigen/Dense>
#include <cmath>

#include "duckdb/storage/storage_info.hpp"

namespace duckdb {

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

// Above this fraction of passing rows, a row group's filter is read from its row map as clusters are probed
// (PDX's BeginIterativeSearchWithRowMap) instead of being prepared for every cluster up front.
static constexpr double LAZY_FILTER_MIN_SELECTIVITY = 0.5;

// n_probe scaled by the inverse selectivity (capped): filtered searches examine as many rows as unfiltered ones.
[[nodiscard]] inline idx_t ScaleNProbeBySelectivity(const idx_t n_probe, const idx_t num_rows,
                                                    const idx_t num_passing_rows) {
	const idx_t scale = num_passing_rows == 0 ? 1 : num_rows / num_passing_rows;
	return n_probe * MinValue<idx_t>(MAX_SELECTIVITY_N_PROBE_SCALE, MaxValue<idx_t>(1, scale));
}

} // namespace duckdb
