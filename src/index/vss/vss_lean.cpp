#include <algorithm>
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/vss_lean.hpp"

namespace duckdb {

// FORCE_FETCH includes deleted rows. Updating an indexed embedding creates a new row ID.
template <class ROW_ID, class ROW_FUNCTION>
void VSSLeanSource::ForEachRecord(const ROW_ID *row_ids, const idx_t count, ROW_FUNCTION &&row) const {
	auto &storage = *table.load();
	DataChunk chunk;
	chunk.Initialize(Allocator::Get(storage.GetAttached()), types);
	Vector row_id_vector(LogicalType::ROW_TYPE);
	auto row_id_data = FlatVector::GetDataMutable<row_t>(row_id_vector);
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		std::copy_n(row_ids + start, batch, row_id_data);
		chunk.Reset();
		ColumnFetchState fetch_state;
		fetch_state.fetch_type = FetchType::FORCE_FETCH;
		storage.GetRowGroupCollection()->Fetch(TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()),
		                                       chunk, column_ids, row_id_vector, batch, fetch_state);
		const auto records = FlatVector::GetData<string_t>(chunk.data[0]);
		const auto &validity = FlatVector::Validity(chunk.data[0]);
		const auto fetched_row_ids = FlatVector::GetData<row_t>(chunk.data[1]);
		// The fetch keeps the order of row_ids, leaving out rows the table does not hold
		idx_t i = 0;
		const auto size = chunk.size();
		for (idx_t fetched = 0; fetched < size; fetched++, i++) {
			while (row_id_data[i] != fetched_row_ids[fetched]) {
				i++;
			}
			if (validity.RowIsValid(fetched)) {
				row(start + i, records[fetched]);
			}
		}
	}
}

void VSSLeanSource::FetchRows(const uint32_t *row_ids, const size_t count, const RowFunction &row) {
	ForEachRecord(row_ids, count, [&](const idx_t i, const string_t &value) {
		const auto record = QVec8Type::GetRecord(value, codec.num_dimensions);
		row(i, record.params, record.codes);
	});
}

void VSSLeanSource::ReadEmbeddings(const row_t *row_ids, const idx_t count, float *out) {
	idx_t num_read = 0;
	ForEachRecord(row_ids, count, [&](const idx_t i, const string_t &value) {
		codec.Decode(QVec8Type::GetRecord(value, codec.num_dimensions), out + i * codec.num_dimensions);
		num_read++;
	});
	if (num_read != count) {
		throw InternalException("DuckIR VSS: the table no longer holds a row of a lean row group");
	}
}

} // namespace duckdb
