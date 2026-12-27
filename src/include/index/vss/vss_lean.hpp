#pragma once

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "pdx/indexes/ivf_core.hpp"

#include <atomic>
#include <cstdint>

namespace duckdb {

class Allocator;
class DataChunk;
class DataTable;
class QVec8Rotation;

// Lean mode (the `lean` index option): an SAQ index on a QVEC8 column at LEAN_SAQ_BITS_PER_DIMENSION, which codes only
// a prefix of the dimensions. PDX ranks the rows that survive the prefix on their QVEC8 values, PDX's LVQ8 records,
// which this source fetches from the table.
class VSSLeanSource : public PDX::IRowSource {
public:
	// 6, 4, 2 and 1 bits on a sixth of the dimensions each, and none on the rest (PDX's prefix plan)
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;

	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions);
	~VSSLeanSource() override;

	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);

	void FetchRows(const uint32_t *row_ids, size_t count, PDX::LVQ8Rows &out) override;
	// The rows row_ids as floats, un-rotated: to rebuild a paged row group's index, which cannot be loaded fully
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	// The query in QVEC8's rotation, as PDX ranks fetched rows (SAQQuery::SetFetchedRowsQuery). normalized_query:
	// normalized if the index normalizes.
	unique_ptr<float[]> RotateQuery(const float *normalized_query) const;

	const idx_t num_dimensions;

private:
	// Reads the records and row ids of row_ids (at most STANDARD_VECTOR_SIZE) into chunk, in their order, leaving out
	// rows the table does not hold
	void FetchRecords(const uint32_t *row_ids, idx_t count, DataChunk &chunk) const;

	Allocator &allocator;
	const StorageIndex column;
	std::atomic<DataTable *> table {nullptr};
	unique_ptr<QVec8Rotation> rotation;
};

} // namespace duckdb
