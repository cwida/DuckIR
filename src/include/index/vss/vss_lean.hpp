#pragma once

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/common/vector.hpp"
#include "duckdb/storage/storage_index.hpp"
#include "pdx/indexes/ivf_core.hpp"

#include <atomic>
#include <cstdint>
#include <iosfwd>

namespace duckdb {

class Allocator;
class DataChunk;
class DataTable;
class QVec8Rotation;

// Lean mode (the `lean` index option): an SAQ index on a QVEC8 column at LEAN_SAQ_BITS_PER_DIMENSION, which codes only
// a prefix of the dimensions. PDX ranks the rows that survive the prefix on their QVEC8 values: the index stores their
// base, step and squared norm (VSSLeanRows), and this source fetches their codes from the table.
class VSSLeanSource {
public:
	// 4 bits on the leading principal dimensions and none on the rest (PDX's prefix plan)
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;

	VSSLeanSource(Allocator &allocator, StorageIndex column, idx_t num_dimensions);
	~VSSLeanSource();

	// The table to read, set before a build or a search. The index's table does not change.
	void SetTable(DataTable &table);

	// Reads the codes and row ids of row_ids (at most STANDARD_VECTOR_SIZE) into chunk, in their order, leaving out
	// rows the table does not hold
	void FetchCodes(const uint32_t *row_ids, idx_t count, DataChunk &chunk) const;

	// The query in QVEC8's rotation, as PDX ranks fetched rows (SAQQuery::SetFetchedRowsQuery). normalized_query:
	// normalized if the index normalizes.
	unique_ptr<float[]> RotateQuery(const float *normalized_query) const;
	// A dequantized row, back from QVEC8's rotation
	void Unrotate(float *row) const;

	const idx_t num_dimensions;

private:
	Allocator &allocator;
	const StorageIndex column;
	std::atomic<DataTable *> table {nullptr};
	unique_ptr<QVec8Rotation> rotation;
};

// The base, step and squared norm of a QVEC8 value: what ranking a row needs besides its codes
struct LVQ8Factors {
	float base;
	float step;
	float squared_norm;
};

// A lean row group's rows for PDX: their factors, which the index keeps and persists with the row group, and their
// codes, fetched from the table
class VSSLeanRows : public PDX::IRowSource {
public:
	VSSLeanRows(const VSSLeanSource &source, row_t row_start);

	// The factors of rows of the row group, as they are indexed
	void SetFactors(const row_t *row_ids, const LVQ8Factors *row_factors, idx_t count);

	void FetchRows(const uint32_t *row_ids, size_t count, PDX::LVQ8Rows &out) override;
	// The rows row_ids as floats, un-rotated: to rebuild a paged row group's index, which cannot be loaded fully
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	// Before the row group's index in its chain
	void Write(std::ostream &out) const;
	void Read(std::istream &in);

	uint64_t GetInMemorySizeInBytes() const {
		return sizeof(*this) + factors.capacity() * sizeof(LVQ8Factors);
	}

private:
	const VSSLeanSource &source;
	const row_t row_start;
	// By row id - row_start. Rows the index never held are zero.
	std::vector<LVQ8Factors> factors;
};

} // namespace duckdb
