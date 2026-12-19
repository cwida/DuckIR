#include "index/vss/vss_settings.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"

#include "index/vss/vss_index_options.hpp"
#include "index/vss/vss_module.hpp"

namespace duckdb {

//===--------------------------------------------------------------------===//
// Out-of-core / storage and maintenance settings (database-global)
//===--------------------------------------------------------------------===//

static constexpr const char *CLUSTER_PAGING = "duckir_vss_cluster_paging";
static constexpr bool DEFAULT_CLUSTER_PAGING = true;

static void RegisterClusterPaging(DatabaseInstance &db) {
	db.config.AddExtensionOption(CLUSTER_PAGING,
	                             "indexes loaded from a database file read their clusters from it as searches need "
	                             "them, so they can be larger than memory_limit; false loads them fully when they "
	                             "load (default: true)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(DEFAULT_CLUSTER_PAGING), nullptr,
	                             SetScope::GLOBAL);
}

bool VSSSettings::GetClusterPaging(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(CLUSTER_PAGING, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_CLUSTER_PAGING;
}

// -------------------------------------------------------------------- //

static constexpr const char *PAGING_COUNTERS = "duckir_vss_paging_counters";
static constexpr bool DEFAULT_PAGING_COUNTERS = false;

static void RegisterPagingCounters(DatabaseInstance &db) {
	db.config.AddExtensionOption(PAGING_COUNTERS,
	                             "indexes loaded with it on count their cluster cache's acquires, misses and bytes "
	                             "read, of the clusters and of their sketches, and the blocks read, in "
	                             "duckir_vss_index_info (default: false)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(DEFAULT_PAGING_COUNTERS), nullptr,
	                             SetScope::GLOBAL);
}

bool VSSSettings::GetPagingCounters(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(PAGING_COUNTERS, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_PAGING_COUNTERS;
}

// -------------------------------------------------------------------- //

static constexpr const char *CACHE_TIERS = "duckir_vss_cache_tiers";
static constexpr bool DEFAULT_CACHE_TIERS = true;

static void RegisterCacheTiers(DatabaseInstance &db) {
	db.config.AddExtensionOption(CACHE_TIERS,
	                             "in indexes loaded with it on, the clusters searches read most often are the last "
	                             "DuckDB evicts from memory (default: true)",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(DEFAULT_CACHE_TIERS), nullptr, SetScope::GLOBAL);
}

bool VSSSettings::GetCacheTiers(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(CACHE_TIERS, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_CACHE_TIERS;
}

// -------------------------------------------------------------------- //

static constexpr const char *CLUSTER_SKETCH_CHECK = "duckir_vss_cluster_sketch_check";
static constexpr const char *DEFAULT_CLUSTER_SKETCH_CHECK_STR = "when_cluster_not_cached";
static constexpr PDX::ClusterSketchCheck DEFAULT_CLUSTER_SKETCH_CHECK =
    PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED;

static PDX::ClusterSketchCheck ParseClusterSketchCheck(const Value &value, string *normalized = nullptr) {
	const auto policy = StringUtil::Lower(value.ToString());
	if (normalized) {
		*normalized = policy;
	}
	if (policy == "never") {
		return PDX::ClusterSketchCheck::NEVER;
	}
	if (policy == "when_cluster_not_cached") {
		return PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED;
	}
	throw InvalidInputException("duckir_vss_cluster_sketch_check must be 'never' or "
	                            "'when_cluster_not_cached', not '%s'",
	                            value.ToString());
}

static void RegisterClusterSketchCheck(DatabaseInstance &db) {
	db.config.AddExtensionOption(
	    CLUSTER_SKETCH_CHECK,
	    "when searches of indexes loaded with it check a cluster's sketch before probing it: 'never' or "
	    "'when_cluster_not_cached', when the cluster must be read from disk (default: when_cluster_not_cached)",
	    LogicalType::VARCHAR, Value(DEFAULT_CLUSTER_SKETCH_CHECK_STR),
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseClusterSketchCheck(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    SetScope::GLOBAL);
}

PDX::ClusterSketchCheck VSSSettings::GetClusterSketchCheck(const DatabaseInstance &db) {
	Value value;
	if (!db.TryGetCurrentSetting(CLUSTER_SKETCH_CHECK, value) || value.IsNull()) {
		return DEFAULT_CLUSTER_SKETCH_CHECK;
	}
	return ParseClusterSketchCheck(value);
}

// -------------------------------------------------------------------- //

static constexpr const char *EXPERIMENTAL_MAX_CLUSTER_SIZE = "duckir_vss_experimental_max_cluster_size";
// Clusters average about 256 rows, one u8 block
static constexpr uint32_t DEFAULT_MAX_CLUSTER_SIZE = 384;
static constexpr uint32_t MAX_CLUSTER_SIZE_UPPER_BOUND = 2048;

static void RegisterMaxClusterSize(DatabaseInstance &db) {
	db.config.AddExtensionOption(
	    EXPERIMENTAL_MAX_CLUSTER_SIZE,
	    "incremental maintenance splits clusters when they reach this size, between 32 and 2048 (default: 384)",
	    LogicalType::UBIGINT, Value::UBIGINT(DEFAULT_MAX_CLUSTER_SIZE),
	    [](ClientContext &, SetScope, Value &parameter) {
		    const auto max_cluster_size = parameter.GetValue<uint64_t>();
		    if (max_cluster_size < PDX::MAX_CLUSTER_SIZE_LOWER_BOUND ||
		        max_cluster_size > MAX_CLUSTER_SIZE_UPPER_BOUND) {
			    throw InvalidInputException(
			        "duckir_vss_experimental_max_cluster_size must be between %d and %d, not %d",
			        PDX::MAX_CLUSTER_SIZE_LOWER_BOUND, MAX_CLUSTER_SIZE_UPPER_BOUND, max_cluster_size);
		    }
	    },
	    SetScope::GLOBAL);
}

uint32_t VSSSettings::GetMaxClusterSize(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(EXPERIMENTAL_MAX_CLUSTER_SIZE, value) && !value.IsNull()) {
		return value.GetValue<uint32_t>();
	}
	return DEFAULT_MAX_CLUSTER_SIZE;
}

//===--------------------------------------------------------------------===//
// Search settings
//===--------------------------------------------------------------------===//

static constexpr const char *N_PROBE = "duckir_vss_n_probe";

static void RegisterNProbe(DatabaseInstance &db) {
	db.config.AddExtensionOption(N_PROBE,
	                             "override the n_probe parameter when scanning DuckIR VSS indexes (default: " +
	                                 to_string(VSSIndexOptions::DEFAULT_N_PROBE) + ", must be >= 0)",
	                             LogicalType::INTEGER, Value());
}

optional_idx VSSSettings::TryGetNProbe(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(N_PROBE, value) && !value.IsNull() && value.type() == LogicalType::INTEGER) {
		const auto n_probe = value.GetValue<int32_t>();
		if (n_probe >= 0) {
			return optional_idx(static_cast<idx_t>(n_probe));
		}
	}
	return optional_idx();
}

//===--------------------------------------------------------------------===//
// LATERAL join settings
//===--------------------------------------------------------------------===//

static constexpr const char *RANK_CLUSTERS_ACROSS_ROW_GROUPS = "duckir_vss_rank_clusters_across_row_groups";
static constexpr bool DEFAULT_RANK_CLUSTERS_ACROSS_ROW_GROUPS = true;

static void RegisterRankClustersAcrossRowGroups(DatabaseInstance &db) {
	db.config.AddExtensionOption(RANK_CLUSTERS_ACROSS_ROW_GROUPS,
	                             "LATERAL index joins probe clusters nearest to the "
	                             "query across all row groups (default: true); false probes the n_probe nearest of "
	                             "each row group",
	                             LogicalType::BOOLEAN, Value::BOOLEAN(DEFAULT_RANK_CLUSTERS_ACROSS_ROW_GROUPS));
}

bool VSSSettings::GetRankClustersAcrossRowGroups(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(RANK_CLUSTERS_ACROSS_ROW_GROUPS, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_RANK_CLUSTERS_ACROSS_ROW_GROUPS;
}

// -------------------------------------------------------------------- //

static constexpr const char *BRUTEFORCE_ROWS_PER_CLUSTER = "duckir_vss_bruteforce_rows_per_cluster";
static constexpr double DEFAULT_BRUTEFORCE_ROWS_PER_CLUSTER = 2.0;

static void RegisterBruteforceRowsPerCluster(DatabaseInstance &db) {
	db.config.AddExtensionOption(
	    BRUTEFORCE_ROWS_PER_CLUSTER,
	    "filtered LATERAL index joins search the passing rows by brute force, without the index, when they number "
	    "at most this many per cluster of the row groups they are in, and at most duckir_vss_bruteforce_max_rows "
	    "(default: 2, 0 disables it)",
	    LogicalType::DOUBLE, Value::DOUBLE(DEFAULT_BRUTEFORCE_ROWS_PER_CLUSTER));
}

double VSSSettings::GetBruteforceRowsPerCluster(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(BRUTEFORCE_ROWS_PER_CLUSTER, value) && !value.IsNull()) {
		return value.GetValue<double>();
	}
	return DEFAULT_BRUTEFORCE_ROWS_PER_CLUSTER;
}

// -------------------------------------------------------------------- //

static constexpr const char *BRUTEFORCE_MAX_ROWS = "duckir_vss_bruteforce_max_rows";
static constexpr uint64_t DEFAULT_BRUTEFORCE_MAX_ROWS = 100000;

static void RegisterBruteforceMaxRows(DatabaseInstance &db) {
	db.config.AddExtensionOption(BRUTEFORCE_MAX_ROWS,
	                             "the most passing rows a filtered LATERAL index join searches by brute force "
	                             "(default: 100000, 0 disables it)",
	                             LogicalType::UBIGINT, Value::UBIGINT(DEFAULT_BRUTEFORCE_MAX_ROWS));
}

idx_t VSSSettings::GetBruteforceMaxRows(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(BRUTEFORCE_MAX_ROWS, value) && !value.IsNull()) {
		return value.GetValue<uint64_t>();
	}
	return DEFAULT_BRUTEFORCE_MAX_ROWS;
}

// -------------------------------------------------------------------- //

static constexpr const char *EXPERIMENTAL_ON_THE_FLY_INDEXING = "duckir_vss_experimental_on_the_fly_indexing";
static constexpr const char *DEFAULT_ON_THE_FLY_INDEXING_STR = "never";
static constexpr OnTheFlyIndexingMode DEFAULT_ON_THE_FLY_INDEXING = OnTheFlyIndexingMode::NEVER;

static OnTheFlyIndexingMode ParseOnTheFlyIndexingMode(const Value &value, string *normalized = nullptr) {
	const auto mode = StringUtil::Lower(value.ToString());
	if (normalized) {
		*normalized = mode;
	}
	if (mode == "always") {
		return OnTheFlyIndexingMode::ALWAYS;
	}
	if (mode == "never") {
		return OnTheFlyIndexingMode::NEVER;
	}
	if (mode == "auto") {
		return OnTheFlyIndexingMode::AUTO;
	}
	throw InvalidInputException("duckir_vss_experimental_on_the_fly_indexing must be 'always', 'never' or 'auto', not "
	                            "'%s'",
	                            value.ToString());
}

static void RegisterOnTheFlyIndexingMode(DatabaseInstance &db) {
	db.config.AddExtensionOption(
	    EXPERIMENTAL_ON_THE_FLY_INDEXING,
	    "filtered LATERAL index joins whose passing rows are too many for a brute-force search build indexes over only "
	    "the passing rows and search them instead of the row groups: 'always', 'never' or 'auto' (when there are at "
	    "most duckir_vss_on_the_fly_indexing_threshold passing rows per query, queries as estimated; default: never)",
	    LogicalType::VARCHAR, Value(DEFAULT_ON_THE_FLY_INDEXING_STR), [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseOnTheFlyIndexingMode(parameter, &normalized);
		    parameter = Value(normalized);
	    });
}

OnTheFlyIndexingMode VSSSettings::GetOnTheFlyIndexingMode(const ClientContext &context) {
	Value value;
	if (!context.TryGetCurrentSetting(EXPERIMENTAL_ON_THE_FLY_INDEXING, value) || value.IsNull()) {
		return DEFAULT_ON_THE_FLY_INDEXING;
	}
	return ParseOnTheFlyIndexingMode(value);
}

// -------------------------------------------------------------------- //

static constexpr const char *ON_THE_FLY_INDEXING_THRESHOLD = "duckir_vss_on_the_fly_indexing_threshold";
static constexpr uint64_t DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD = 20;

static void RegisterOnTheFlyIndexingThreshold(DatabaseInstance &db) {
	db.config.AddExtensionOption(
	    ON_THE_FLY_INDEXING_THRESHOLD,
	    "with duckir_vss_experimental_on_the_fly_indexing = 'auto', the indexes over the passing rows are built when "
	    "there are at most this many passing rows per query, queries as estimated (default: 20)",
	    LogicalType::UBIGINT, Value::UBIGINT(DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD));
}

idx_t VSSSettings::GetOnTheFlyIndexingThreshold(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(ON_THE_FLY_INDEXING_THRESHOLD, value) && !value.IsNull()) {
		return value.GetValue<uint64_t>();
	}
	return DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD;
}

// -------------------------------------------------------------------- //

static constexpr const char *ON_THE_FLY_INDEXING_MAX_ROW_GROUPS = "duckir_vss_on_the_fly_indexing_max_row_groups";
static constexpr uint64_t DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS = 0;

static void RegisterOnTheFlyIndexingMaxRowGroups(DatabaseInstance &db) {
	db.config.AddExtensionOption(ON_THE_FLY_INDEXING_MAX_ROW_GROUPS,
	                             "the most consecutive row groups whose passing rows go into one index built on the "
	                             "fly (default: 0, no limit: the memory left decides)",
	                             LogicalType::UBIGINT, Value::UBIGINT(DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS));
}

idx_t VSSSettings::GetOnTheFlyIndexingMaxRowGroups(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(ON_THE_FLY_INDEXING_MAX_ROW_GROUPS, value) && !value.IsNull()) {
		return value.GetValue<uint64_t>();
	}
	return DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS;
}

//===--------------------------------------------------------------------===//
// Module registration
//===--------------------------------------------------------------------===//

void VSSModule::RegisterSettings(DatabaseInstance &db) {
	// Out-of-core / storage and maintenance settings (database-global)
	RegisterClusterPaging(db);
	RegisterPagingCounters(db);
	RegisterCacheTiers(db);
	RegisterClusterSketchCheck(db);
	RegisterMaxClusterSize(db);

	// Search settings
	RegisterNProbe(db);

	// LATERAL join settings
	RegisterRankClustersAcrossRowGroups(db);
	RegisterBruteforceRowsPerCluster(db);
	RegisterBruteforceMaxRows(db);
	RegisterOnTheFlyIndexingMode(db);
	RegisterOnTheFlyIndexingThreshold(db);
	RegisterOnTheFlyIndexingMaxRowGroups(db);
}

} // namespace duckdb
