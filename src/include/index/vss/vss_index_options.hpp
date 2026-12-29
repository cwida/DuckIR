#pragma once

#include "duckdb/common/case_insensitive_map.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/storage/index_storage_info.hpp"

#include "pdx/common.hpp"

namespace duckdb {

// Options configured via `CREATE INDEX ... USING DUCKIR_VSS (...) WITH (...)` and persisted in IndexStorageInfo.
struct VSSIndexOptions {
	static constexpr const char *METRIC = "metric";
	static constexpr const char *QUANTIZATION = "quantization";
	static constexpr const char *N_PROBE = "n_probe";
	static constexpr const char *SEED = "seed";
	static constexpr const char *ENABLE_CLUSTER_SKETCHES = "enable_cluster_sketches";
	static constexpr const char *SORT_ROWS = "sort_rows";

	static constexpr PDX::DistanceMetric DEFAULT_DISTANCE_METRIC = PDX::DistanceMetric::L2SQ;
	static constexpr PDX::Quantization DEFAULT_QUANTIZATION = PDX::Quantization::U8;
	static constexpr int32_t DEFAULT_N_PROBE = 24; // 5% of the data in a full search
	static constexpr int32_t MIN_N_PROBE = 0;      // 0 means all clusters will be probed.
	static constexpr int32_t MAX_N_PROBE = NumericLimits<int32_t>::Maximum();
	static constexpr bool DEFAULT_ENABLE_CLUSTER_SKETCHES = true;
	static constexpr bool DEFAULT_SORT_ROWS = false;
	// Symmetric, so every valid seed literal is an INTEGER: DuckDB types -2147483648 as a BIGINT.
	static constexpr int32_t MIN_SEED = -NumericLimits<int32_t>::Maximum();
	static constexpr int32_t MAX_SEED = NumericLimits<int32_t>::Maximum();

	static const case_insensitive_map_t<PDX::DistanceMetric> DISTANCE_METRIC_MAP;
	static const case_insensitive_map_t<PDX::Quantization> QUANTIZATION_MAP;

	const PDX::DistanceMetric metric;
	const PDX::Quantization quantization;
	// Between 16 and 128 is common. Setting this to 0 will probe all clusters.
	// Can be set at index build time using the 'n_probe' index option, else
	// uses `DEFAULT_N_PROBE`. At query time the 'duckir_vss_n_probe'
	// runtime setting will take precedence over the n_probe saved here.
	const int32_t n_probe;
	// Seed of a new index's rotation, its k-means and its u4 fit.
	const int32_t seed;
	// Whether the index's IVF row groups get cluster sketches.
	const bool enable_cluster_sketches;
	// Quantization 'u2': an SAQ index on a QVEC8 column that codes a prefix of the dimensions, and ranks what survives
	// it on the table's values (VSSLeanSource)
	const bool lean;
	// Cluster incoming rows for disk locality.
	const bool sort_rows;

	static string DistanceMetricToString(PDX::DistanceMetric metric);
	static string QuantizationToString(PDX::Quantization quantization);
	string DistanceMetricToString() const;
	string QuantizationToString() const;

	// Validates user-supplied WITH (...) options when creating the index for the first time (VSSIndex::CreatePlan).
	static void Validate(const case_insensitive_map_t<Value> &options, idx_t num_dimensions);
	// Parses options when constructing a VSSIndex: used on CREATE INDEX and when loading a persisted index.
	static VSSIndexOptions Parse(const case_insensitive_map_t<Value> &options);
	// Writes the options into IndexStorageInfo for WAL and checkpoint persistence (VSSIndex::MakeStorageInfo).
	void AddIndexOptionsToStorageInfo(IndexStorageInfo &info) const;

private:
	VSSIndexOptions(PDX::DistanceMetric metric, PDX::Quantization quantization, int32_t n_probe, int32_t seed,
	                bool enable_cluster_sketches, bool lean, bool sort_rows)
	    : metric(metric), quantization(quantization), n_probe(n_probe), seed(seed),
	      enable_cluster_sketches(enable_cluster_sketches), lean(lean), sort_rows(sort_rows) {
	}
};

} // namespace duckdb
