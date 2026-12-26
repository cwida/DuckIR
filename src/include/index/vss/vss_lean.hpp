#pragma once

#include "duckdb/common/mutex.hpp"
#include <atomic>
#include <vector>
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "duckdb/transaction/transaction_data.hpp"

namespace duckdb {

class DataTable;
class Allocator;

// Lean mode prototype (the `lean` index option): a probed cluster of a u8 index on a QVEC8 column is filled from the
// table's QVEC8 rows instead of from the index's own storage. The index uses QVEC8's rotation, so a QVEC8 code maps to
// the index's code with one affine map per row.
class VSSLeanSource {
public:
	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions, bool is_normalized);

	struct QuantizationParams {
		float base;
		float scale;
	};
	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);
	bool HasTable() const {
		return table.load() != nullptr;
	}
	// The u8 index's base and scale for the rows `row_ids` (ascending), as PDX computes them in the build: the minimum
	// and maximum of all its rotated, normalized values, which here are the dequantized QVEC8 codes. The rows the index
	// holds give the index's own values; deleted rows count, as for the build.
	QuantizationParams ComputeParams(const std::vector<uint32_t> &row_ids);
	// The base and scale a lean row group stored (VSSWrapperParallel::WriteIndex), which its fills use.
	void SetParams(row_t row_start, QuantizationParams params);

	// dst holds the cluster's num_embeddings row ids (as the index stored them), and receives after them the cluster's
	// u8 codes in PDX's compact layout, as SaveClusterData writes them. row_start: the row group's first row.
	void FillCluster(row_t row_start, idx_t row_count, idx_t num_embeddings, char *dst);

	// Whether every paged index, lean or not, drops a cluster on release (duckir_vss_lean_drop_clusters), to measure
	// misses. Set by each search.
	static std::atomic<bool> drop_clusters;

	static constexpr const char *DROP_CLUSTERS_SETTING = "duckir_vss_lean_drop_clusters";

private:
	Allocator &allocator;
	const StorageIndex column;
	const idx_t num_dimensions;
	const bool is_normalized;
	mutex lock;
	std::atomic<DataTable *> table {nullptr};
	unordered_map<row_t, QuantizationParams> params;
};

} // namespace duckdb
