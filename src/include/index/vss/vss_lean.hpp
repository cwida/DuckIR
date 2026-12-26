#pragma once

#include "duckdb/common/mutex.hpp"
#include <atomic>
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

	// Set at the start of each search, under the index's search lock: the table and the committed snapshot to read.
	void SetTable(DataTable &table, const TransactionData &snapshot);

	// dst holds the cluster's num_embeddings row ids (as the index stored them), and receives after them the cluster's
	// u8 codes in PDX's compact layout, as SaveClusterData writes them. row_start: the row group's first row.
	void FillCluster(row_t row_start, idx_t row_count, idx_t num_embeddings, char *dst);

	// Whether every paged index, lean or not, drops a cluster on release (duckir_vss_lean_drop_clusters), to measure
	// misses. Set by each search.
	static std::atomic<bool> drop_clusters;

	static constexpr const char *DROP_CLUSTERS_SETTING = "duckir_vss_lean_drop_clusters";

private:
	struct QuantizationParams {
		float base;
		float scale;
	};
	// The u8 index's global base and scale for the row group: PDX takes the minimum and maximum of all its rotated,
	// normalized values, which here are the dequantized QVEC8 codes.
	QuantizationParams GetParams(row_t row_start, idx_t row_count);

	Allocator &allocator;
	const StorageIndex column;
	const idx_t num_dimensions;
	const bool is_normalized;
	mutex lock;
	DataTable *table = nullptr;
	unique_ptr<TransactionData> snapshot;
	unordered_map<row_t, QuantizationParams> params;
};

} // namespace duckdb
