#pragma once

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "index/vss/vss_qvec8.hpp"
#include "pdx/indexes/ivf_core.hpp"

#include <atomic>
#include <cstdint>

namespace duckdb {

class Allocator;
class DataChunk;
class DataTable;

// Lean mode (quantization 'u2'): an SAQ index on a QVEC8 column at LEAN_SAQ_BITS_PER_DIMENSION, which codes only a
// prefix of the dimensions. PDX ranks the rows that survive the prefix on their QVEC8 values (LVQ8 parameters and
// codes), which this source fetches from the table.
class VSSLeanSource : public PDX::IRowSource {
public:
	// a prefix of the dimensions, e.g. 4 bits on the first 192 of 768, 2 on the next 384, none on the rest (PDX's plan)
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;

	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions);

	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);

	void FetchRows(const uint32_t *row_ids, size_t count, const RowFunction &row) override;
	// The rows row_ids as floats, un-rotated: to rebuild a paged row group's index, which cannot be loaded fully
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	const QVec8Codec codec;

private:
	// Calls row(i, record) for each row i of row_ids the table holds, in their order
	template <class ROW_ID, class ROW_FUNCTION>
	void ForEachRecord(const ROW_ID *row_ids, idx_t count, ROW_FUNCTION &&row) const;

	Allocator &allocator;
	const StorageIndex column;
	std::atomic<DataTable *> table {nullptr};
};

} // namespace duckdb
