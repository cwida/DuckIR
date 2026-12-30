#pragma once

#include <Eigen/Dense>
#include <cmath>

#include "duckdb/storage/storage_info.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"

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

// n_probe scaled by the inverse selectivity (capped): filtered searches examine as many rows as unfiltered ones.
[[nodiscard]] inline idx_t ScaleNProbeBySelectivity(const idx_t n_probe, const idx_t num_rows,
                                                    const idx_t num_passing_rows) {
	const idx_t scale = num_passing_rows == 0 ? 1 : num_rows / num_passing_rows;
	return n_probe * MinValue<idx_t>(MAX_SELECTIVITY_N_PROBE_SCALE, MaxValue<idx_t>(1, scale));
}

static constexpr double MAX_SCANNED_SLOTS_GROWTH = 2.0;

// Clusters coded around their leaf centroids never merge: after deletes, more of them hold the same number of live
// rows. Tombstones are scanned until a compaction, so the slots scanned grow at most MAX_SCANNED_SLOTS_GROWTH times.
[[nodiscard]] inline idx_t ScaleNProbeByLiveRows(const idx_t n_probe, const PDX::IPDXIndex &index) {
	const auto num_live_rows = static_cast<double>(index.GetNumEmbeddings());
	if (!index.HasCodesAroundLeafCentroids() || num_live_rows == 0) {
		return n_probe;
	}
	const auto num_rows_at_calibration = static_cast<double>(index.GetNumEmbeddingsAtCalibration());
	double scale = num_rows_at_calibration / num_live_rows;
	if (scale > MAX_SCANNED_SLOTS_GROWTH) {
		const auto num_used_slots = static_cast<double>(index.GetNumUsedSlots());
		scale = MinValue(scale, MAX_SCANNED_SLOTS_GROWTH * num_rows_at_calibration / num_used_slots);
		scale = MinValue(scale, static_cast<double>(MAX_SELECTIVITY_N_PROBE_SCALE));
	}
	return static_cast<idx_t>(std::round(static_cast<double>(n_probe) * MaxValue(1.0, scale)));
}

} // namespace duckdb
