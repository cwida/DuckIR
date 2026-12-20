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
	ExtensionOption option(
	    "indexes loaded from a database file read their clusters from it as searches need "
	    "them, so they can be larger than memory_limit; false loads them fully when they "
	    "load (default: true)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", CLUSTER_PAGING);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_CLUSTER_PAGING), SetScope::GLOBAL, false, false);
	option.supports_session = false;
	db.config.AddExtensionOption(CLUSTER_PAGING, std::move(option));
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
	ExtensionOption option(
	    "indexes loaded with it on count their cluster cache's acquires, misses and bytes "
	    "read, of the clusters and of their sketches, and the blocks read, in "
	    "duckir_vss_index_info (default: false)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", PAGING_COUNTERS);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_PAGING_COUNTERS), SetScope::GLOBAL, false, false);
	option.supports_session = false;
	db.config.AddExtensionOption(PAGING_COUNTERS, std::move(option));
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
	ExtensionOption option(
	    "in indexes loaded with it on, the clusters searches read most often are the last "
	    "DuckDB evicts from memory (default: true)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", CACHE_TIERS);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_CACHE_TIERS), SetScope::GLOBAL, false, false);
	option.supports_session = false;
	db.config.AddExtensionOption(CACHE_TIERS, std::move(option));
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
	if (!value.IsNull()) {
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
	}
	throw InvalidInputException("duckir_vss_cluster_sketch_check must be 'never' or "
	                            "'when_cluster_not_cached', not %s",
	                            value.IsNull() ? "NULL" : value.ToSQLString());
}

static void RegisterClusterSketchCheck(DatabaseInstance &db) {
	ExtensionOption option(
	    "when searches of indexes loaded with it check a cluster's sketch before probing it: 'never' or "
	    "'when_cluster_not_cached', when the cluster must be read from disk (default: when_cluster_not_cached)",
	    LogicalType::VARCHAR,
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseClusterSketchCheck(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    Value(DEFAULT_CLUSTER_SKETCH_CHECK_STR), SetScope::GLOBAL, false, false);
	option.supports_session = false;
	db.config.AddExtensionOption(CLUSTER_SKETCH_CHECK, std::move(option));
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
	ExtensionOption option(
	    "incremental maintenance splits clusters when they reach this size, between 32 and 2048 (default: 384)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < PDX::MAX_CLUSTER_SIZE_LOWER_BOUND ||
		        parameter.GetValue<int64_t>() > MAX_CLUSTER_SIZE_UPPER_BOUND) {
			    throw InvalidInputException("%s must be an integer between %d and %d (inclusive), not %s",
			                                EXPERIMENTAL_MAX_CLUSTER_SIZE, PDX::MAX_CLUSTER_SIZE_LOWER_BOUND,
			                                MAX_CLUSTER_SIZE_UPPER_BOUND, parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_MAX_CLUSTER_SIZE), SetScope::GLOBAL, false, false);
	option.supports_session = false;
	db.config.AddExtensionOption(EXPERIMENTAL_MAX_CLUSTER_SIZE, std::move(option));
}

uint32_t VSSSettings::GetMaxClusterSize(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(EXPERIMENTAL_MAX_CLUSTER_SIZE, value) && !value.IsNull()) {
		const auto max_cluster_size = value.GetValue<int64_t>();
		if (max_cluster_size >= PDX::MAX_CLUSTER_SIZE_LOWER_BOUND && max_cluster_size <= MAX_CLUSTER_SIZE_UPPER_BOUND) {
			return static_cast<uint32_t>(max_cluster_size);
		}
	}
	return DEFAULT_MAX_CLUSTER_SIZE;
}

//===--------------------------------------------------------------------===//
// Search settings
//===--------------------------------------------------------------------===//

static constexpr const char *N_PROBE = "duckir_vss_n_probe";

static void RegisterNProbe(DatabaseInstance &db) {
	ExtensionOption option(
	    "override the n_probe parameter when scanning DuckIR VSS indexes (default: " +
	        to_string(VSSIndexOptions::DEFAULT_N_PROBE) + ", must be >= 0)",
	    LogicalType::INTEGER,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (!parameter.IsNull() && parameter.GetValue<int32_t>() < VSSIndexOptions::MIN_N_PROBE) {
			    throw InvalidInputException("%s must be between %d and %d (inclusive) or NULL, not %d", N_PROBE,
			                                VSSIndexOptions::MIN_N_PROBE, VSSIndexOptions::MAX_N_PROBE,
			                                parameter.GetValue<int32_t>());
		    }
	    },
	    Value(LogicalType::INTEGER), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(N_PROBE, std::move(option));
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
	ExtensionOption option(
	    "LATERAL index joins probe clusters nearest to the "
	    "query across all row groups (default: true); false probes the n_probe nearest of "
	    "each row group",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", RANK_CLUSTERS_ACROSS_ROW_GROUPS);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_RANK_CLUSTERS_ACROSS_ROW_GROUPS), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(RANK_CLUSTERS_ACROSS_ROW_GROUPS, std::move(option));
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
	ExtensionOption option(
	    "filtered LATERAL index joins search the passing rows by brute force, without the index, when they number "
	    "at most this many per cluster of the row groups they are in, and at most duckir_vss_bruteforce_max_rows "
	    "(default: 2, 0 disables it)",
	    LogicalType::DOUBLE,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || !Value::DoubleIsFinite(parameter.GetValue<double>()) ||
		        parameter.GetValue<double>() < 0.0) {
			    throw InvalidInputException("%s must be a finite number >= 0, not %s", BRUTEFORCE_ROWS_PER_CLUSTER,
			                                parameter.ToString());
		    }
	    },
	    Value::DOUBLE(DEFAULT_BRUTEFORCE_ROWS_PER_CLUSTER), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(BRUTEFORCE_ROWS_PER_CLUSTER, std::move(option));
}

double VSSSettings::GetBruteforceRowsPerCluster(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(BRUTEFORCE_ROWS_PER_CLUSTER, value) && !value.IsNull()) {
		const auto rows_per_cluster = value.GetValue<double>();
		if (Value::DoubleIsFinite(rows_per_cluster) && rows_per_cluster >= 0.0) {
			return rows_per_cluster;
		}
	}
	return DEFAULT_BRUTEFORCE_ROWS_PER_CLUSTER;
}

// -------------------------------------------------------------------- //

static constexpr const char *BRUTEFORCE_MAX_ROWS = "duckir_vss_bruteforce_max_rows";
static constexpr int64_t DEFAULT_BRUTEFORCE_MAX_ROWS = 100000;

static void RegisterBruteforceMaxRows(DatabaseInstance &db) {
	ExtensionOption option(
	    "the most passing rows a filtered LATERAL index join searches by brute force "
	    "(default: 100000, 0 disables it)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s", BRUTEFORCE_MAX_ROWS,
			                                parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_BRUTEFORCE_MAX_ROWS), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(BRUTEFORCE_MAX_ROWS, std::move(option));
}

idx_t VSSSettings::GetBruteforceMaxRows(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(BRUTEFORCE_MAX_ROWS, value) && !value.IsNull()) {
		const auto max_rows = value.GetValue<int64_t>();
		if (max_rows >= 0) {
			return static_cast<idx_t>(max_rows);
		}
	}
	return static_cast<idx_t>(DEFAULT_BRUTEFORCE_MAX_ROWS);
}

// -------------------------------------------------------------------- //

static constexpr const char *EXPERIMENTAL_ON_THE_FLY_INDEXING = "duckir_vss_experimental_on_the_fly_indexing";
static constexpr const char *DEFAULT_ON_THE_FLY_INDEXING_STR = "never";
static constexpr OnTheFlyIndexingMode DEFAULT_ON_THE_FLY_INDEXING = OnTheFlyIndexingMode::NEVER;

static OnTheFlyIndexingMode ParseOnTheFlyIndexingMode(const Value &value, string *normalized = nullptr) {
	if (!value.IsNull()) {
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
	}
	throw InvalidInputException("duckir_vss_experimental_on_the_fly_indexing must be 'always', 'never' or 'auto', "
	                            "not %s",
	                            value.IsNull() ? "NULL" : value.ToSQLString());
}

static void RegisterOnTheFlyIndexingMode(DatabaseInstance &db) {
	ExtensionOption option(
	    "filtered LATERAL index joins whose passing rows are too many for a brute-force search build indexes over only "
	    "the passing rows and search them instead of the row groups: 'always', 'never' or 'auto' (when there are at "
	    "most duckir_vss_on_the_fly_indexing_threshold passing rows per query, queries as estimated; default: never)",
	    LogicalType::VARCHAR,
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseOnTheFlyIndexingMode(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    Value(DEFAULT_ON_THE_FLY_INDEXING_STR), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(EXPERIMENTAL_ON_THE_FLY_INDEXING, std::move(option));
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
static constexpr int64_t DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD = 20;

static void RegisterOnTheFlyIndexingThreshold(DatabaseInstance &db) {
	ExtensionOption option(
	    "with duckir_vss_experimental_on_the_fly_indexing = 'auto', the indexes over the passing rows are built when "
	    "there are at most this many passing rows per query, queries as estimated (default: 20)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s", ON_THE_FLY_INDEXING_THRESHOLD,
			                                parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(ON_THE_FLY_INDEXING_THRESHOLD, std::move(option));
}

idx_t VSSSettings::GetOnTheFlyIndexingThreshold(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(ON_THE_FLY_INDEXING_THRESHOLD, value) && !value.IsNull()) {
		const auto threshold = value.GetValue<int64_t>();
		if (threshold >= 0) {
			return static_cast<idx_t>(threshold);
		}
	}
	return static_cast<idx_t>(DEFAULT_ON_THE_FLY_INDEXING_THRESHOLD);
}

// -------------------------------------------------------------------- //

static constexpr const char *ON_THE_FLY_INDEXING_MAX_ROW_GROUPS = "duckir_vss_on_the_fly_indexing_max_row_groups";
static constexpr int64_t DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS = 0;

static void RegisterOnTheFlyIndexingMaxRowGroups(DatabaseInstance &db) {
	ExtensionOption option(
	    "the most consecutive row groups whose passing rows go into one index built on the "
	    "fly (default: 0, no limit: the memory left decides)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s", ON_THE_FLY_INDEXING_MAX_ROW_GROUPS,
			                                parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS), SetScope::SESSION, false, false);
	db.config.AddExtensionOption(ON_THE_FLY_INDEXING_MAX_ROW_GROUPS, std::move(option));
}

idx_t VSSSettings::GetOnTheFlyIndexingMaxRowGroups(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(ON_THE_FLY_INDEXING_MAX_ROW_GROUPS, value) && !value.IsNull()) {
		const auto max_row_groups = value.GetValue<int64_t>();
		if (max_row_groups >= 0) {
			return static_cast<idx_t>(max_row_groups);
		}
	}
	return static_cast<idx_t>(DEFAULT_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS);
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
