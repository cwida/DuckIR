#pragma once

#include "duckdb/storage/storage_index.hpp"
#include "index/vss/vss_qvec8.hpp"
#include "pdx/indexes/ivf_core.hpp"

#include <atomic>
#include <cstdint>

namespace duckdb {

class DataTable;

// PDX ranks the candidates left by SAQ on the QVEC8 records fetched from the table.
class VSSLeanSource : public PDX::IRowSource {
public:
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;

	VSSLeanSource(vector<StorageIndex> column_ids, vector<LogicalType> types)
	    : codec(QVec8Type::GetNumDimensions(types[0])), column_ids(std::move(column_ids)), types(std::move(types)) {
	}

	void SetTable(DataTable &table_p) {
		table = &table_p;
	}

	void FetchRows(const uint32_t *row_ids, size_t count, const RowFunction &row) override;
	// Rebuilding a paged mirror needs the original, unrotated vectors.
	void ReadEmbeddings(const row_t *row_ids, idx_t count, float *out);

	const PDX::LVQ8Codec codec;

private:
	// Calls row(i, record) for each row i of row_ids the table holds, in their order
	template <class ROW_ID, class ROW_FUNCTION>
	void ForEachRecord(const ROW_ID *row_ids, idx_t count, ROW_FUNCTION &&row) const;

	const vector<StorageIndex> column_ids;
	const vector<LogicalType> types;
	// Concurrent searches can bind the same table. A plan must not retain it across ALTER TABLE.
	std::atomic<DataTable *> table {nullptr};
};

} // namespace duckdb
