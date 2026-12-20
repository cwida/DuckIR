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
	static bool IsClusterPagingEnabled(const DatabaseInstance &db);
	static bool AreClusterPagingCountersEnabled(const DatabaseInstance &db);
	static bool AreClusterCacheTiersEnabled(const DatabaseInstance &db);
	static PDX::ClusterSketchCheck GetClusterSketchCheckMode(const DatabaseInstance &db);
	static uint32_t GetMaxClusterSize(const DatabaseInstance &db);

	// Search settings
	static optional_idx TryGetNProbeOverride(const ClientContext &context);

	// LATERAL join settings
	static bool IsJoinGlobalClusterRankingEnabled(const ClientContext &context);
	static idx_t GetJoinFlatSearchMaxPassingRows(const ClientContext &context);
	static double GetJoinFlatSearchMaxPassingRowsPerCluster(const ClientContext &context);
	static OnTheFlyIndexingMode GetJoinOnTheFlyIndexingMode(const ClientContext &context);
	static idx_t GetJoinOnTheFlyIndexingMaxPassingRowsPerQuery(const ClientContext &context);
	static idx_t GetJoinOnTheFlyIndexingMaxRowGroupsPerIndex(const ClientContext &context);
};

} // namespace duckdb
