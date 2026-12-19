#pragma once

#include "duckdb/common/optional_idx.hpp"
#include "duckdb/common/typedefs.hpp"

#include "pdx/common.hpp"

namespace duckdb {

class ClientContext;
class DatabaseInstance;

// Whether a filtered LATERAL index join builds on-the-fly indexes over the passing rows.
enum class OnTheFlyIndexingMode { NEVER, ALWAYS, AUTO };

struct VSSSettings {
	VSSSettings() = delete;

	// Out-of-core / storage and maintenance settings (database-global)
	static bool GetClusterPaging(const DatabaseInstance &db);
	static bool GetPagingCounters(const DatabaseInstance &db);
	static bool GetCacheTiers(const DatabaseInstance &db);
	static PDX::ClusterSketchCheck GetClusterSketchCheck(const DatabaseInstance &db);
	static uint32_t GetMaxClusterSize(const DatabaseInstance &db);

	// Search settings
	static optional_idx TryGetNProbe(const ClientContext &context);

	// LATERAL join settings
	static bool GetRankClustersAcrossRowGroups(const ClientContext &context);
	static double GetBruteforceRowsPerCluster(const ClientContext &context);
	static idx_t GetBruteforceMaxRows(const ClientContext &context);
	static OnTheFlyIndexingMode GetOnTheFlyIndexingMode(const ClientContext &context);
	static idx_t GetOnTheFlyIndexingThreshold(const ClientContext &context);
	static idx_t GetOnTheFlyIndexingMaxRowGroups(const ClientContext &context);
};

} // namespace duckdb
