#include "index/vss/vss_index_options.hpp"
#include "index/vss/vss_qvec8.hpp"

#include "duckdb/common/exception/binder_exception.hpp"
#include "duckdb/common/string_util.hpp"

#include <algorithm>
#include <random>

namespace duckdb {

const case_insensitive_map_t<PDX::DistanceMetric> VSSIndexOptions::DISTANCE_METRIC_MAP = {
    {"l2sq", PDX::DistanceMetric::L2SQ}, {"cosine", PDX::DistanceMetric::COSINE},
    // {"ip", PDX::DistanceMetric::IP},
};

const case_insensitive_map_t<PDX::Quantization> VSSIndexOptions::QUANTIZATION_MAP = {
    {"f32", PDX::Quantization::F32},
    {"u8", PDX::Quantization::U8},
    {"u4", PDX::Quantization::SAQ},
    {"u2", PDX::Quantization::SAQ},
};

string VSSIndexOptions::DistanceMetricToString(const PDX::DistanceMetric metric) {
	switch (metric) {
	case PDX::DistanceMetric::L2SQ:
		return "l2sq";
	case PDX::DistanceMetric::COSINE:
		return "cosine";
	// case PDX::DistanceMetric::IP:
	// 	return "ip";
	default:
		throw InternalException("Unknown distance metric");
	}
}

string VSSIndexOptions::DistanceMetricToString() const {
	return DistanceMetricToString(metric);
}

string VSSIndexOptions::QuantizationToString(const PDX::Quantization quantization) {
	switch (quantization) {
	case PDX::Quantization::F32:
		return "f32";
	case PDX::Quantization::U8:
		return "u8";
	case PDX::Quantization::SAQ:
		return "u4";
	default:
		throw InternalException("Unknown quantization");
	}
}

string VSSIndexOptions::QuantizationToString() const {
	return lean ? "u2" : QuantizationToString(quantization);
}

void VSSIndexOptions::Validate(const case_insensitive_map_t<Value> &options, const LogicalType &arr_type) {
	// Example: `CREATE INDEX idx ON t USING DUCKIR_VSS (vec) WITH (n_probe = 10, seed = 42)`.
	for (const auto &option : options) {
		const auto &k = option.first;
		const auto &v = option.second;
		if (StringUtil::CIEquals(k, METRIC)) {
			const auto is_valid_metric = !v.IsNull() && v.type() == LogicalType::VARCHAR &&
			                             DISTANCE_METRIC_MAP.find(v.GetValue<string>()) != DISTANCE_METRIC_MAP.end();
			if (!is_valid_metric) {
				vector<string> allowed_metrics;
				for (const auto &entry : DISTANCE_METRIC_MAP) {
					allowed_metrics.push_back(StringUtil::Format("'%s'", entry.first));
				}
				std::sort(allowed_metrics.begin(), allowed_metrics.end());
				throw BinderException("DuckIR VSS index 'metric' must be one of: %s (default: '%s'), not %s",
				                      StringUtil::Join(allowed_metrics, ", "),
				                      DistanceMetricToString(DEFAULT_DISTANCE_METRIC), v.ToSQLString());
			}
		} else if (StringUtil::CIEquals(k, QUANTIZATION)) {
			auto quantization_entry = QUANTIZATION_MAP.end();
			if (!v.IsNull() && v.type() == LogicalType::VARCHAR) {
				quantization_entry = QUANTIZATION_MAP.find(v.GetValue<string>());
			}
			if (quantization_entry == QUANTIZATION_MAP.end()) {
				vector<string> allowed_quantizations;
				for (const auto &entry : QUANTIZATION_MAP) {
					allowed_quantizations.push_back(StringUtil::Format("'%s'", entry.first));
				}
				std::sort(allowed_quantizations.begin(), allowed_quantizations.end());
				throw BinderException("DuckIR VSS index 'quantization' must be one of: %s (default: '%s'), not %s",
				                      StringUtil::Join(allowed_quantizations, ", "),
				                      QuantizationToString(DEFAULT_QUANTIZATION), v.ToSQLString());
			}
			if (quantization_entry->first == "u2" && !QVec8Type::Is(arr_type)) {
				throw BinderException("DuckIR VSS index quantization 'u2' needs a QVEC8(N) column");
			}
			const auto num_dimensions = GetEmbeddingDimensions(arr_type);
			if (quantization_entry->second == PDX::SAQ && num_dimensions < PDX::SAQ_MIN_DIMENSIONS) {
				throw BinderException("DuckIR VSS index quantization '%s' needs at least %d dimensions, got %d",
				                      quantization_entry->first, PDX::SAQ_MIN_DIMENSIONS, num_dimensions);
			}
		} else if (StringUtil::CIEquals(k, N_PROBE)) {
			optional<Value> n_probe_val;
			if (!v.IsNull() && (v.type().IsIntegral() || v.type().id() == LogicalTypeId::BIGNUM)) {
				n_probe_val = v.DefaultTryCastAs(LogicalType::INTEGER);
			}
			if (!n_probe_val || n_probe_val->GetValue<int32_t>() < MIN_N_PROBE ||
			    n_probe_val->GetValue<int32_t>() > MAX_N_PROBE) {
				throw BinderException(
				    "DuckIR VSS index 'n_probe' must be an integer between %d and %d (inclusive; default: %d), not %s",
				    MIN_N_PROBE, MAX_N_PROBE, DEFAULT_N_PROBE, v.ToSQLString());
			}
		} else if (StringUtil::CIEquals(k, SEED)) {
			optional<Value> seed_val;
			if (!v.IsNull() && (v.type().IsIntegral() || v.type().id() == LogicalTypeId::BIGNUM)) {
				seed_val = v.DefaultTryCastAs(LogicalType::INTEGER);
			}
			if (!seed_val || seed_val->GetValue<int32_t>() < MIN_SEED || seed_val->GetValue<int32_t>() > MAX_SEED) {
				throw BinderException(
				    "DuckIR VSS index 'seed' must be an integer between %d and %d (inclusive; default: random), not %s",
				    MIN_SEED, MAX_SEED, v.ToSQLString());
			}
		} else if (StringUtil::CIEquals(k, ENABLE_CLUSTER_SKETCHES) || StringUtil::CIEquals(k, SORT_ROWS)) {
			if (v.IsNull() || v.type() != LogicalType::BOOLEAN) {
				const bool default_value =
				    StringUtil::CIEquals(k, SORT_ROWS) ? DEFAULT_SORT_ROWS : DEFAULT_ENABLE_CLUSTER_SKETCHES;
				throw BinderException("DuckIR VSS index '%s' must be a boolean (default: %s), not %s",
				                      StringUtil::Lower(k), default_value ? "true" : "false", v.ToSQLString());
			}
		} else {
			const vector<string> valid_options = {METRIC,   QUANTIZATION, N_PROBE, SEED, ENABLE_CLUSTER_SKETCHES,
			                                      SORT_ROWS};
			throw BinderException("Unknown option for DuckIR VSS index: '%s'%s", k,
			                      StringUtil::CandidatesErrorMessage(valid_options, k, "Did you mean"));
		}
	}
}

VSSIndexOptions VSSIndexOptions::Parse(const case_insensitive_map_t<Value> &options) {
	auto metric = DEFAULT_DISTANCE_METRIC;
	const auto dist_metric_opt = options.find(METRIC);
	if (dist_metric_opt != options.end()) {
		const auto dist_metric_val = DISTANCE_METRIC_MAP.find(dist_metric_opt->second.GetValue<string>());
		if (dist_metric_val != DISTANCE_METRIC_MAP.end()) {
			metric = dist_metric_val->second;
		}
	}

	auto quantization = DEFAULT_QUANTIZATION;
	bool lean = false;
	const auto quantization_opt = options.find(QUANTIZATION);
	if (quantization_opt != options.end()) {
		const auto quantization_val = QUANTIZATION_MAP.find(quantization_opt->second.GetValue<string>());
		if (quantization_val != QUANTIZATION_MAP.end()) {
			quantization = quantization_val->second;
			lean = quantization_val->first == "u2";
		}
	}

	auto n_probe = DEFAULT_N_PROBE;
	const auto n_probe_opt = options.find(N_PROBE);
	if (n_probe_opt != options.end()) {
		n_probe = n_probe_opt->second.GetValue<int32_t>();
	}

	// A persisted index always has its seed: only a new one draws (std::random_device may throw).
	int32_t seed;
	const auto seed_opt = options.find(SEED);
	if (seed_opt != options.end()) {
		seed = seed_opt->second.GetValue<int32_t>();
	} else {
		std::random_device random_device;
		seed = std::uniform_int_distribution<int32_t>(MIN_SEED, MAX_SEED)(random_device);
	}

	// The coded prefix of a lean (u2) index replaces the cluster sketches
	auto enable_cluster_sketches = DEFAULT_ENABLE_CLUSTER_SKETCHES && !lean;
	const auto enable_cluster_sketches_opt = options.find(ENABLE_CLUSTER_SKETCHES);
	if (enable_cluster_sketches_opt != options.end()) {
		enable_cluster_sketches = enable_cluster_sketches_opt->second.GetValue<bool>();
	}

	const auto sort_rows_opt = options.find(SORT_ROWS);
	const bool sort_rows = sort_rows_opt != options.end() ? sort_rows_opt->second.GetValue<bool>() : DEFAULT_SORT_ROWS;

	return VSSIndexOptions(metric, quantization, n_probe, seed, enable_cluster_sketches, lean, sort_rows);
}

void VSSIndexOptions::AddIndexOptionsToStorageInfo(IndexStorageInfo &info) const {
	info.options.emplace(METRIC, Value(DistanceMetricToString()));
	info.options.emplace(QUANTIZATION, Value(QuantizationToString()));
	info.options.emplace(N_PROBE, Value::INTEGER(n_probe));
	info.options.emplace(SEED, Value::INTEGER(seed));
	info.options.emplace(ENABLE_CLUSTER_SKETCHES, Value::BOOLEAN(enable_cluster_sketches));
	info.options.emplace(SORT_ROWS, Value::BOOLEAN(sort_rows));
}

} // namespace duckdb
