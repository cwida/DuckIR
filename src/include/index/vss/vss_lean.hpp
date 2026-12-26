#pragma once

#include "duckdb/common/mutex.hpp"
#include "duckdb/common/shared_ptr.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "pdx/indexes/ivf_core.hpp"

#include <atomic>
#include <cstdint>

namespace duckdb {

class Allocator;
class DataTable;
class QVec8Rotation;

// Lean mode (the `lean` index option): an SAQ index on a QVEC8 column keeps only its first chunks, a quarter of the
// dimensions (PDX's SetSavedSAQChunks). PDX ranks the rows that survive them on their QVEC8 values, which this source
// reads from the table (PDX's IClusterSource::FetchRows).
class VSSLeanSource {
public:
	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions);
	~VSSLeanSource();

	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);

	// The SAQ chunks a lean index of num_dimensions keeps: a quarter of the dimensions, in whole chunks
	static uint32_t GetNumStoredChunks(idx_t num_dimensions);

	// The rows row_ids as LVQ8, as IClusterSource::FetchRows returns them
	void FetchRows(const uint32_t *row_ids, idx_t count, PDX::LVQ8Rows &out);
	// The rows row_ids as floats, un-rotated: to rebuild a lean row group's index, which cannot be loaded fully
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	// The query in QVEC8's rotation, as PDX ranks fetched rows (SAQQuery::SetFetchedRowsQuery). normalized_query:
	// normalized if the index normalizes.
	unique_ptr<float[]> RotateQuery(const float *normalized_query) const;

	// Whether every paged index, lean or not, drops a cluster on release (duckir_vss_lean_drop_clusters), to measure
	// misses. Set by each search.
	static std::atomic<bool> drop_clusters;

	static constexpr const char *DROP_CLUSTERS_SETTING = "duckir_vss_lean_drop_clusters";

private:
	// Rows per factor block
	static constexpr idx_t FACTOR_BLOCK_SIZE = 2048;
	struct FactorBlock;
	shared_ptr<const FactorBlock> ReadFactorBlock(DataTable &table, idx_t block_index) const;
	shared_ptr<const FactorBlock> GetFactorBlock(DataTable &table, row_t row_id);

	Allocator &allocator;
	const StorageIndex column;
	const idx_t num_dimensions;
	std::atomic<DataTable *> table {nullptr};
	unique_ptr<QVec8Rotation> rotation;
	// The base, step and squared norm of the table's rows, in blocks of FACTOR_BLOCK_SIZE rows read on first use.
	// Fetching only the codes of a row is cheap, and a row's values never change in place.
	mutex factor_lock;
	std::vector<shared_ptr<const FactorBlock>> factor_blocks;
};

} // namespace duckdb
