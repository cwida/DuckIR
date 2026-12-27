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

// Lean mode (the `lean` index option): an SAQ index on a QVEC8 column at LEAN_SAQ_BITS_PER_DIMENSION, which codes only
// a prefix of the dimensions. PDX ranks the rows that survive the prefix on their QVEC8 values, which this source reads
// from the table.
class VSSLeanSource : public PDX::IRowSource {
public:
	// 4 bits on the leading principal dimensions and none on the rest (PDX's prefix plan)
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;

	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions);
	~VSSLeanSource() override;

	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);

	void FetchRows(const uint32_t *row_ids, size_t count, PDX::LVQ8Rows &out) override;
	// The rows row_ids as floats, un-rotated: to rebuild a lean row group's index, which cannot be loaded fully
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	// The query in QVEC8's rotation, as PDX ranks fetched rows (SAQQuery::SetFetchedRowsQuery). normalized_query:
	// normalized if the index normalizes.
	unique_ptr<float[]> RotateQuery(const float *normalized_query) const;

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
