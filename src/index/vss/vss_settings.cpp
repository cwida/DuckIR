#include "index/vss/vss_settings.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"

#include "index/vss/vss_index_options.hpp"
#include "index/vss/vss_module.hpp"

namespace duckdb {

// Hidden settings set `ExtensionOption::is_debug = true`, which hides them from default `duckdb_settings()` output
// (unless `include_all := true` or `debug := true` is passed) and auto-generated user docs
// (https://duckdb.org/community_extensions/extensions/duckir). We often hide settings that are only used for
// experimentation, benchmarking, and debugging. For convenience we use a setting instead of a compile-time constant
// and we recognize the reduced compile-time optimization opportunities.
static constexpr bool IS_HIDDEN = true;

// Registers a database-global setting: supports `SET` / `SET GLOBAL` and `RESET` / `RESET GLOBAL`, and rejects
// `SET SESSION` and `RESET SESSION`.
static void AddGlobalOnlySetting(DatabaseInstance &db, const char *name, string description, LogicalType type,
                                 set_option_callback_t set_function, Value default_value,
                                 const bool is_hidden = false) {
	ExtensionOption option(std::move(description), std::move(type), set_function, std::move(default_value),
	                       /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/is_hidden,
	                       /*is_deprecated_p=*/false);
	option.supports_session = false;
	db.config.AddExtensionOption(name, std::move(option));
}

// Registers a query-time setting: supports both session (`SET` / `SET SESSION` / `RESET` / `RESET SESSION`) and
// global (`SET GLOBAL` / `RESET GLOBAL`) scopes, defaulting to session scope.
static void AddSetting(DatabaseInstance &db, const char *name, string description, LogicalType type,
                       set_option_callback_t set_function, Value default_value, const bool is_hidden = false) {
	ExtensionOption option(std::move(description), std::move(type), set_function, std::move(default_value),
	                       /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/is_hidden,
	                       /*is_deprecated_p=*/false);
	db.config.AddExtensionOption(name, std::move(option));
}

//===--------------------------------------------------------------------===//
// Out-of-core / storage and maintenance settings (database-global)
//===--------------------------------------------------------------------===//

static constexpr const char *ENABLE_CLUSTER_PAGING = "duckir_vss_enable_cluster_paging";
static constexpr bool DEFAULT_ENABLE_CLUSTER_PAGING = true;

static void RegisterEnableClusterPaging(DatabaseInstance &db) {
	AddGlobalOnlySetting(
	    db, ENABLE_CLUSTER_PAGING,
	    "indexes loaded from a database file read their clusters from it as searches need "
	    "them, so they can be larger than memory_limit; false loads them fully when they "
	    "load (default: true)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_PAGING);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_PAGING));
}

bool VSSSettings::IsClusterPagingEnabled(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(ENABLE_CLUSTER_PAGING, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_ENABLE_CLUSTER_PAGING;
}

// -------------------------------------------------------------------- //

static constexpr const char *ENABLE_CLUSTER_PAGING_COUNTERS = "duckir_vss_enable_cluster_paging_counters";
static constexpr bool DEFAULT_ENABLE_CLUSTER_PAGING_COUNTERS = false;

static void RegisterEnableClusterPagingCounters(DatabaseInstance &db) {
	AddGlobalOnlySetting(
	    db, ENABLE_CLUSTER_PAGING_COUNTERS,
	    "indexes loaded with it on count their cluster cache's acquires, misses and bytes "
	    "read, of the clusters and of their sketches, and the blocks read, in "
	    "duckir_vss_index_info (default: false)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_PAGING_COUNTERS);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_PAGING_COUNTERS));
}

bool VSSSettings::AreClusterPagingCountersEnabled(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(ENABLE_CLUSTER_PAGING_COUNTERS, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_ENABLE_CLUSTER_PAGING_COUNTERS;
}

// -------------------------------------------------------------------- //

static constexpr const char *ENABLE_CLUSTER_CACHE_TIERS = "duckir_vss_enable_cluster_cache_tiers";
static constexpr bool DEFAULT_ENABLE_CLUSTER_CACHE_TIERS = true;

static void RegisterEnableClusterCacheTiers(DatabaseInstance &db) {
	AddGlobalOnlySetting(
	    db, ENABLE_CLUSTER_CACHE_TIERS,
	    "in indexes loaded with it on, the clusters searches read most often are the last "
	    "DuckDB evicts from memory (default: true)",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_CACHE_TIERS);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_CACHE_TIERS));
}

bool VSSSettings::AreClusterCacheTiersEnabled(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(ENABLE_CLUSTER_CACHE_TIERS, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_ENABLE_CLUSTER_CACHE_TIERS;
}

// -------------------------------------------------------------------- //

static constexpr const char *CLUSTER_SKETCH_CHECK_MODE = "duckir_vss_cluster_sketch_check_mode";
static constexpr const char *DEFAULT_CLUSTER_SKETCH_CHECK_MODE_STR = "when_cluster_not_cached";
static constexpr PDX::ClusterSketchCheck DEFAULT_CLUSTER_SKETCH_CHECK_MODE =
    PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED;

static PDX::ClusterSketchCheck ParseClusterSketchCheckMode(const Value &value, string *normalized = nullptr) {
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
	throw InvalidInputException("%s must be 'never' or 'when_cluster_not_cached', not %s", CLUSTER_SKETCH_CHECK_MODE,
	                            value.IsNull() ? "NULL" : value.ToSQLString());
}

static void RegisterClusterSketchCheckMode(DatabaseInstance &db) {
	AddGlobalOnlySetting(
	    db, CLUSTER_SKETCH_CHECK_MODE,
	    "when searches of indexes loaded with it check a cluster's sketch before probing it: 'never' or "
	    "'when_cluster_not_cached', when the cluster must be read from disk (default: when_cluster_not_cached)",
	    LogicalType::VARCHAR,
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseClusterSketchCheckMode(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    Value(DEFAULT_CLUSTER_SKETCH_CHECK_MODE_STR));
}

PDX::ClusterSketchCheck VSSSettings::GetClusterSketchCheckMode(const DatabaseInstance &db) {
	Value value;
	if (!db.TryGetCurrentSetting(CLUSTER_SKETCH_CHECK_MODE, value) || value.IsNull()) {
		return DEFAULT_CLUSTER_SKETCH_CHECK_MODE;
	}
	return ParseClusterSketchCheckMode(value);
}

// -------------------------------------------------------------------- //

static constexpr const char *MAX_CLUSTER_SIZE = "duckir_vss_max_cluster_size";
// Clusters average about 256 rows, one u8 block
static constexpr uint32_t DEFAULT_MAX_CLUSTER_SIZE = 384;
static constexpr uint32_t MAX_CLUSTER_SIZE_UPPER_BOUND = 2048;

static void RegisterMaxClusterSize(DatabaseInstance &db) {
	AddGlobalOnlySetting(
	    db, MAX_CLUSTER_SIZE,
	    "incremental maintenance splits clusters when they reach this size, between 32 and 2048 (default: 384)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < PDX::MAX_CLUSTER_SIZE_LOWER_BOUND ||
		        parameter.GetValue<int64_t>() > MAX_CLUSTER_SIZE_UPPER_BOUND) {
			    throw InvalidInputException("%s must be an integer between %d and %d (inclusive), not %s",
			                                MAX_CLUSTER_SIZE, PDX::MAX_CLUSTER_SIZE_LOWER_BOUND,
			                                MAX_CLUSTER_SIZE_UPPER_BOUND, parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_MAX_CLUSTER_SIZE), IS_HIDDEN);
}

uint32_t VSSSettings::GetMaxClusterSize(const DatabaseInstance &db) {
	Value value;
	if (db.TryGetCurrentSetting(MAX_CLUSTER_SIZE, value) && !value.IsNull()) {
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

static constexpr const char *N_PROBE_OVERRIDE = "duckir_vss_n_probe_override";

static void RegisterNProbeOverride(DatabaseInstance &db) {
	AddSetting(
	    db, N_PROBE_OVERRIDE,
	    "override the n_probe parameter when scanning DuckIR VSS indexes (default: " +
	        to_string(VSSIndexOptions::DEFAULT_N_PROBE) + ", must be >= 0)",
	    LogicalType::INTEGER,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (!parameter.IsNull() && parameter.GetValue<int32_t>() < VSSIndexOptions::MIN_N_PROBE) {
			    throw InvalidInputException("%s must be between %d and %d (inclusive) or NULL, not %d",
			                                N_PROBE_OVERRIDE, VSSIndexOptions::MIN_N_PROBE,
			                                VSSIndexOptions::MAX_N_PROBE, parameter.GetValue<int32_t>());
		    }
	    },
	    Value(LogicalType::INTEGER));
}

optional_idx VSSSettings::TryGetNProbeOverride(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(N_PROBE_OVERRIDE, value) && !value.IsNull() &&
	    value.type() == LogicalType::INTEGER) {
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

static constexpr const char *JOIN_ENABLE_GLOBAL_CLUSTER_RANKING = "duckir_vss_join_enable_global_cluster_ranking";
static constexpr bool DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING = true;

static void RegisterJoinEnableGlobalClusterRanking(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_ENABLE_GLOBAL_CLUSTER_RANKING,
	    "LATERAL index joins probe clusters nearest to the "
	    "query across all row groups (default: true); false probes the n_probe nearest of "
	    "each row group",
	    LogicalType::BOOLEAN,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", JOIN_ENABLE_GLOBAL_CLUSTER_RANKING);
		    }
	    },
	    Value::BOOLEAN(DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING));
}

bool VSSSettings::IsJoinGlobalClusterRankingEnabled(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_ENABLE_GLOBAL_CLUSTER_RANKING, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING;
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER =
    "duckir_vss_join_flat_search_max_passing_rows_per_cluster";
static constexpr double DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER = 2.0;

static void RegisterJoinFlatSearchMaxPassingRowsPerCluster(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER,
	    "filtered LATERAL index joins search the passing rows with a flat search, without the index, when they number "
	    "at most this many per cluster of the row groups they are in, and at most "
	    "duckir_vss_join_flat_search_max_passing_rows (default: 2, 0 disables it)",
	    LogicalType::DOUBLE,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || !Value::DoubleIsFinite(parameter.GetValue<double>()) ||
		        parameter.GetValue<double>() < 0.0) {
			    throw InvalidInputException("%s must be a finite number >= 0, not %s",
			                                JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER, parameter.ToString());
		    }
	    },
	    Value::DOUBLE(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER), IS_HIDDEN);
}

double VSSSettings::GetJoinFlatSearchMaxPassingRowsPerCluster(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER, value) && !value.IsNull()) {
		const auto rows_per_cluster = value.GetValue<double>();
		if (Value::DoubleIsFinite(rows_per_cluster) && rows_per_cluster >= 0.0) {
			return rows_per_cluster;
		}
	}
	return DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER;
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_FLAT_SEARCH_MAX_PASSING_ROWS = "duckir_vss_join_flat_search_max_passing_rows";
static constexpr int64_t DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS = 100000;

static void RegisterJoinFlatSearchMaxPassingRows(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_FLAT_SEARCH_MAX_PASSING_ROWS,
	    "the most passing rows a filtered LATERAL index join searches with a flat search "
	    "(default: 100000, 0 disables it)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s", JOIN_FLAT_SEARCH_MAX_PASSING_ROWS,
			                                parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS), IS_HIDDEN);
}

idx_t VSSSettings::GetJoinFlatSearchMaxPassingRows(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_FLAT_SEARCH_MAX_PASSING_ROWS, value) && !value.IsNull()) {
		const auto max_rows = value.GetValue<int64_t>();
		if (max_rows >= 0) {
			return static_cast<idx_t>(max_rows);
		}
	}
	return static_cast<idx_t>(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS);
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_ON_THE_FLY_INDEXING_MODE = "duckir_vss_join_on_the_fly_indexing_mode";
static constexpr const char *DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE_STR = "never";
static constexpr OnTheFlyIndexingMode DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE = OnTheFlyIndexingMode::NEVER;

static OnTheFlyIndexingMode ParseJoinOnTheFlyIndexingMode(const Value &value, string *normalized = nullptr) {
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
	throw InvalidInputException("%s must be 'always', 'never' or 'auto', not %s", JOIN_ON_THE_FLY_INDEXING_MODE,
	                            value.IsNull() ? "NULL" : value.ToSQLString());
}

static void RegisterJoinOnTheFlyIndexingMode(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_ON_THE_FLY_INDEXING_MODE,
	    "filtered LATERAL index joins whose passing rows are too many for a flat search build indexes over only "
	    "the passing rows and search them instead of the row groups: 'always', 'never' or 'auto' (when there are at "
	    "most duckir_vss_join_on_the_fly_indexing_max_passing_rows_per_query passing rows per query, queries as "
	    "estimated; default: never)",
	    LogicalType::VARCHAR,
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseJoinOnTheFlyIndexingMode(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    Value(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE_STR));
}

OnTheFlyIndexingMode VSSSettings::GetJoinOnTheFlyIndexingMode(const ClientContext &context) {
	Value value;
	if (!context.TryGetCurrentSetting(JOIN_ON_THE_FLY_INDEXING_MODE, value) || value.IsNull()) {
		return DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE;
	}
	return ParseJoinOnTheFlyIndexingMode(value);
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY =
    "duckir_vss_join_on_the_fly_indexing_max_passing_rows_per_query";
static constexpr int64_t DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY = 20;

static void RegisterJoinOnTheFlyIndexingMaxPassingRowsPerQuery(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY,
	    "with duckir_vss_join_on_the_fly_indexing_mode = 'auto', the indexes over the passing rows are built when "
	    "there are at most this many passing rows per query, queries as estimated (default: 20)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s",
			                                JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY, parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY), IS_HIDDEN);
}

idx_t VSSSettings::GetJoinOnTheFlyIndexingMaxPassingRowsPerQuery(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY, value) && !value.IsNull()) {
		const auto max_passing_rows_per_query = value.GetValue<int64_t>();
		if (max_passing_rows_per_query >= 0) {
			return static_cast<idx_t>(max_passing_rows_per_query);
		}
	}
	return static_cast<idx_t>(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY);
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX =
    "duckir_vss_join_on_the_fly_indexing_max_row_groups_per_index";
static constexpr int64_t DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX = 0;

static void RegisterJoinOnTheFlyIndexingMaxRowGroupsPerIndex(DatabaseInstance &db) {
	AddSetting(
	    db, JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX,
	    "the most consecutive row groups whose passing rows go into one index built on the "
	    "fly (default: 0, no limit: the memory left decides)",
	    LogicalType::BIGINT,
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s",
			                                JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX, parameter.ToString());
		    }
	    },
	    Value::BIGINT(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX), IS_HIDDEN);
}

idx_t VSSSettings::GetJoinOnTheFlyIndexingMaxRowGroupsPerIndex(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX, value) && !value.IsNull()) {
		const auto max_row_groups_per_index = value.GetValue<int64_t>();
		if (max_row_groups_per_index >= 0) {
			return static_cast<idx_t>(max_row_groups_per_index);
		}
	}
	return static_cast<idx_t>(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX);
}

//===--------------------------------------------------------------------===//
// Module registration
//===--------------------------------------------------------------------===//

void VSSModule::RegisterSettings(DatabaseInstance &db) {
	// Out-of-core / storage and maintenance settings (database-global)
	RegisterEnableClusterPaging(db);
	RegisterEnableClusterPagingCounters(db);
	RegisterEnableClusterCacheTiers(db);
	RegisterClusterSketchCheckMode(db);
	RegisterMaxClusterSize(db);

	// Search settings
	RegisterNProbeOverride(db);

	// LATERAL join settings
	RegisterJoinEnableGlobalClusterRanking(db);
	RegisterJoinFlatSearchMaxPassingRowsPerCluster(db);
	RegisterJoinFlatSearchMaxPassingRows(db);
	RegisterJoinOnTheFlyIndexingMode(db);
	RegisterJoinOnTheFlyIndexingMaxPassingRowsPerQuery(db);
	RegisterJoinOnTheFlyIndexingMaxRowGroupsPerIndex(db);
}

} // namespace duckdb
