#include "index/vss/vss_settings.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/config.hpp"
#include "duckdb/main/database.hpp"

#include "index/vss/vss_index_options.hpp"
#include "index/vss/vss_module.hpp"

namespace duckdb {

// DuckIR VSS extension settings.
//
// Setting visibility in documentation:
// - VISIBLE (`is_debug = false`): User-facing settings shown in default `duckdb_settings()` output and in
//   auto-generated user docs (https://duckdb.org/community_extensions/extensions/duckir).
//   - EXPERIMENTAL (`is_debug = false`, `[EXPERIMENTAL]` description prefix): User-facing settings for experimental
//     features; still shown in default `duckdb_settings()` output and user docs, but tagged as experimental. We're in
//     alpha, so everything is subject to change; this prefix just serves as an additional warning.
// - HIDDEN (`is_debug = true`, `[HIDDEN]` description prefix): Internal settings for experimentation, benchmarking, and
//   debugging. Setting `is_debug = true` excludes them from default `duckdb_settings()` output and auto-generated user
//   docs (https://duckdb.org/community_extensions/extensions/duckir). For convenience we use a runtime setting for
//   these internal knobs instead of a compile-time constant, accepting the reduced compile-time optimization
//   opportunities.
//
// As of DuckDB v2.0.1, using `is_debug = true` on a setting only affects the visibility of that setting. A hidden
// setting will still be compiled into the extension and accessible. It does not relate to release vs. debug builds.
//
// Inspecting settings in SQL:
// - `FROM duckdb_settings()` returns VISIBLE (and EXPERIMENTAL) settings (`is_debug = false`).
// - `FROM duckdb_settings(debug := true)` returns only HIDDEN settings (`is_debug = true`).
// - `FROM duckdb_settings(include_all := true)` returns all settings, including HIDDEN ones.
//
// Scopes (`SESSION` vs. `GLOBAL`, see https://duckdb.org/docs/2.0/sql/statements/set#scopes). We can categorize
// settings into two groups based on when they're read:
// - Database-global settings are (usually) read only once when an index is created or loaded and apply database-wide
//   (across all DuckDB connections): `SET`/`RESET` and `SET GLOBAL`/ `RESET GLOBAL` are supported; we disallow `SET
//   SESSION`/`RESET SESSION`.
// - Query-time settings (e.g., tweaking n_probe per concurrent query) can be set per session (so per database
//   connection) or database-wide: `SET [SESSION]`/`RESET [SESSION]` apply to the current session/connection, while `SET
//   GLOBAL`/`RESET GLOBAL` sets a database-wide default (that can be overwritten at the session level).

//===--------------------------------------------------------------------===//
// Out-of-core / storage and maintenance settings (database-global)
//===--------------------------------------------------------------------===//

static constexpr const char *ENABLE_CLUSTER_PAGING = "duckir_vss_enable_cluster_paging";
static constexpr bool DEFAULT_ENABLE_CLUSTER_PAGING = true;

static void RegisterEnableClusterPaging(DatabaseInstance &db) {
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "Whether indexes created or loaded with this setting enabled page clusters from storage on "
	        "demand so indexes can exceed DuckDB's memory_limit; when false, all clusters stay in memory "
	        "(default: %s; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/OUT_OF_CORE.md).",
	        DEFAULT_ENABLE_CLUSTER_PAGING ? "true" : "false"),
	    /*type_p=*/LogicalType::BOOLEAN,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_PAGING);
		    }
	    },
	    /*default_value_p=*/Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_PAGING),
	    /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	db.config.AddExtensionOption(ENABLE_CLUSTER_PAGING, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "Whether indexes created or loaded with both this setting and %s enabled record "
	        "cluster-paging cache and storage I/O counters, readable via CALL duckir_vss_index_info() "
	        "(default: %s).",
	        ENABLE_CLUSTER_PAGING, DEFAULT_ENABLE_CLUSTER_PAGING_COUNTERS ? "true" : "false"),
	    /*type_p=*/LogicalType::BOOLEAN,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_PAGING_COUNTERS);
		    }
	    },
	    /*default_value_p=*/Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_PAGING_COUNTERS),
	    /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	db.config.AddExtensionOption(ENABLE_CLUSTER_PAGING_COUNTERS, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "Whether indexes created or loaded with both this setting and %s enabled keep frequently "
	        "probed clusters and sketches in higher-priority DuckDB eviction queues so hot clusters and "
	        "sketches are evicted after cold ones (default: %s; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/OUT_OF_CORE.md#cluster-cache).",
	        ENABLE_CLUSTER_PAGING, DEFAULT_ENABLE_CLUSTER_CACHE_TIERS ? "true" : "false"),
	    /*type_p=*/LogicalType::BOOLEAN,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", ENABLE_CLUSTER_CACHE_TIERS);
		    }
	    },
	    /*default_value_p=*/Value::BOOLEAN(DEFAULT_ENABLE_CLUSTER_CACHE_TIERS),
	    /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	db.config.AddExtensionOption(ENABLE_CLUSTER_CACHE_TIERS, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "A cluster's 1-bit sketch (built when the index's %s option is true) lets searches skip "
	        "clusters that cannot enter the top-k before fetching and probing them. This setting, "
	        "captured when an index is created or loaded with %s enabled, controls when sketches are "
	        "checked: 'never' or 'when_cluster_not_cached' (only when the cluster is not cached in "
	        "memory; default: '%s'; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/OUT_OF_CORE.md#pruning-via-1-bit-rabitq-"
	        "sketches).",
	        VSSIndexOptions::ENABLE_CLUSTER_SKETCHES, ENABLE_CLUSTER_PAGING, DEFAULT_CLUSTER_SKETCH_CHECK_MODE_STR),
	    /*type_p=*/LogicalType::VARCHAR,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseClusterSketchCheckMode(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    /*default_value_p=*/Value(DEFAULT_CLUSTER_SKETCH_CHECK_MODE_STR),
	    /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	db.config.AddExtensionOption(CLUSTER_SKETCH_CHECK_MODE, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "[HIDDEN] Cluster size limit between %d and %d (inclusive) for open row groups (builds and "
	        "promotions split clusters above this size; appends split clusters when they reach it), "
	        "captured when an index is created or loaded (default: %d).",
	        PDX::MAX_CLUSTER_SIZE_LOWER_BOUND, MAX_CLUSTER_SIZE_UPPER_BOUND, DEFAULT_MAX_CLUSTER_SIZE),
	    /*type_p=*/LogicalType::BIGINT,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < PDX::MAX_CLUSTER_SIZE_LOWER_BOUND ||
		        parameter.GetValue<int64_t>() > MAX_CLUSTER_SIZE_UPPER_BOUND) {
			    throw InvalidInputException("%s must be an integer between %d and %d (inclusive), not %s",
			                                MAX_CLUSTER_SIZE, PDX::MAX_CLUSTER_SIZE_LOWER_BOUND,
			                                MAX_CLUSTER_SIZE_UPPER_BOUND, parameter.ToString());
		    }
	    },
	    /*default_value_p=*/Value::BIGINT(DEFAULT_MAX_CLUSTER_SIZE),
	    /*default_scope_p=*/SetScope::GLOBAL, /*is_debug_p=*/true, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	db.config.AddExtensionOption(MAX_CLUSTER_SIZE, std::move(option));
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

static constexpr const char *N_PROBE = "duckir_vss_n_probe";

static void RegisterNProbe(DatabaseInstance &db) {
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "Query-time override for an index's %s option (>= %d, where %d probes all clusters); NULL "
	        "defers to the index's %s option, which defaults to %d (default: NULL; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md#tuning-n_probe).",
	        VSSIndexOptions::N_PROBE, VSSIndexOptions::MIN_N_PROBE, VSSIndexOptions::MIN_N_PROBE,
	        VSSIndexOptions::N_PROBE, VSSIndexOptions::DEFAULT_N_PROBE),
	    /*type_p=*/LogicalType::INTEGER,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (!parameter.IsNull() && parameter.GetValue<int32_t>() < VSSIndexOptions::MIN_N_PROBE) {
			    throw InvalidInputException("%s must be between %d and %d (inclusive) or NULL, not %d", N_PROBE,
			                                VSSIndexOptions::MIN_N_PROBE, VSSIndexOptions::MAX_N_PROBE,
			                                parameter.GetValue<int32_t>());
		    }
	    },
	    /*default_value_p=*/Value(LogicalType::INTEGER),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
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

static constexpr const char *JOIN_ENABLE_GLOBAL_CLUSTER_RANKING = "duckir_vss_join_enable_global_cluster_ranking";
static constexpr bool DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING = true;

static void RegisterJoinEnableGlobalClusterRanking(DatabaseInstance &db) {
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "Whether LATERAL index joins rank and probe the nearest clusters globally across all row "
	        "groups using the combined probe budget, instead of probing each row group independently "
	        "(default: %s; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md#bulk-queries-lateral-"
	        "join).",
	        DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING ? "true" : "false"),
	    /*type_p=*/LogicalType::BOOLEAN,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull()) {
			    throw InvalidInputException("%s must be a boolean, not NULL", JOIN_ENABLE_GLOBAL_CLUSTER_RANKING);
		    }
	    },
	    /*default_value_p=*/Value::BOOLEAN(DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_ENABLE_GLOBAL_CLUSTER_RANKING, std::move(option));
}

bool VSSSettings::IsJoinGlobalClusterRankingEnabled(const ClientContext &context) {
	Value value;
	if (context.TryGetCurrentSetting(JOIN_ENABLE_GLOBAL_CLUSTER_RANKING, value) && !value.IsNull()) {
		return value.GetValue<bool>();
	}
	return DEFAULT_JOIN_ENABLE_GLOBAL_CLUSTER_RANKING;
}

// -------------------------------------------------------------------- //

static constexpr const char *JOIN_FLAT_SEARCH_MAX_PASSING_ROWS = "duckir_vss_join_flat_search_max_passing_rows";
static constexpr int64_t DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS = 100000;

static void RegisterJoinFlatSearchMaxPassingRows(DatabaseInstance &db) {
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "[HIDDEN] Maximum total passing rows a filtered LATERAL index join scans "
	        "directly with a temporary flat index instead of probing row-group clusters, subject to "
	        "duckir_vss_join_flat_search_max_passing_rows_per_cluster (0 disables flat search; "
	        "default: %lld).",
	        DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS),
	    /*type_p=*/LogicalType::BIGINT,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s", JOIN_FLAT_SEARCH_MAX_PASSING_ROWS,
			                                parameter.ToString());
		    }
	    },
	    /*default_value_p=*/Value::BIGINT(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/true, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_FLAT_SEARCH_MAX_PASSING_ROWS, std::move(option));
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

static constexpr const char *JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER =
    "duckir_vss_join_flat_search_max_passing_rows_per_cluster";
static constexpr double DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER = 2.0;

static void RegisterJoinFlatSearchMaxPassingRowsPerCluster(DatabaseInstance &db) {
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "[HIDDEN] Maximum average passing rows per cluster (across row groups with passing rows; "
	        "can be fractional, e.g., 2.0) for which a filtered LATERAL index join scans passing rows "
	        "directly with a temporary flat index instead of probing row-group clusters, subject to %s "
	        "(0 disables flat search; default: %s).",
	        JOIN_FLAT_SEARCH_MAX_PASSING_ROWS,
	        Value::DOUBLE(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER).ToString()),
	    /*type_p=*/LogicalType::DOUBLE,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || !Value::DoubleIsFinite(parameter.GetValue<double>()) ||
		        parameter.GetValue<double>() < 0.0) {
			    throw InvalidInputException("%s must be a finite number >= 0, not %s",
			                                JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER, parameter.ToString());
		    }
	    },
	    /*default_value_p=*/Value::DOUBLE(DEFAULT_JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/true, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_FLAT_SEARCH_MAX_PASSING_ROWS_PER_CLUSTER, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "[EXPERIMENTAL] Whether filtered LATERAL index joins with too many passing rows for a flat "
	        "search build temporary indexes over only the passing rows instead of probing the row-group "
	        "indexes (not supported for 'u4' indexes): 'always', 'never', or 'auto' (enabled when "
	        "estimated queries amortize the build; default: '%s'; see "
	        "https://github.com/cwida/DuckIR/blob/main/docs/VECTOR_INDEX.md#on-the-fly-index-creation).",
	        DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE_STR),
	    /*type_p=*/LogicalType::VARCHAR,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    string normalized;
		    ParseJoinOnTheFlyIndexingMode(parameter, &normalized);
		    parameter = Value(normalized);
	    },
	    /*default_value_p=*/Value(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MODE_STR),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/false, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_ON_THE_FLY_INDEXING_MODE, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format("[HIDDEN] Maximum passing rows per estimated query for which %s = 'auto' "
	                                         "builds temporary indexes over the passing rows (default: %lld).",
	                                         JOIN_ON_THE_FLY_INDEXING_MODE,
	                                         DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY),
	    /*type_p=*/LogicalType::BIGINT,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s",
			                                JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY, parameter.ToString());
		    }
	    },
	    /*default_value_p=*/Value::BIGINT(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/true, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_ON_THE_FLY_INDEXING_MAX_PASSING_ROWS_PER_QUERY, std::move(option));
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
	ExtensionOption option(
	    /*description_p=*/StringUtil::Format(
	        "[HIDDEN] Maximum consecutive row groups whose passing rows are merged into "
	        "each temporary index built when %s is active (0 means no limit beyond available memory; "
	        "default: %lld).",
	        JOIN_ON_THE_FLY_INDEXING_MODE, DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX),
	    /*type_p=*/LogicalType::BIGINT,
	    /*set_function_p=*/
	    [](ClientContext &, SetScope, Value &parameter) {
		    if (parameter.IsNull() || parameter.GetValue<int64_t>() < 0) {
			    throw InvalidInputException("%s must be an integer >= 0, not %s",
			                                JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX, parameter.ToString());
		    }
	    },
	    /*default_value_p=*/Value::BIGINT(DEFAULT_JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX),
	    /*default_scope_p=*/SetScope::SESSION, /*is_debug_p=*/true, /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = true;
	db.config.AddExtensionOption(JOIN_ON_THE_FLY_INDEXING_MAX_ROW_GROUPS_PER_INDEX, std::move(option));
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
	RegisterNProbe(db);

	// LATERAL join settings
	RegisterJoinEnableGlobalClusterRanking(db);
	RegisterJoinFlatSearchMaxPassingRows(db);
	RegisterJoinFlatSearchMaxPassingRowsPerCluster(db);
	RegisterJoinOnTheFlyIndexingMode(db);
	RegisterJoinOnTheFlyIndexingMaxPassingRowsPerQuery(db);
	RegisterJoinOnTheFlyIndexingMaxRowGroupsPerIndex(db);
}

} // namespace duckdb
