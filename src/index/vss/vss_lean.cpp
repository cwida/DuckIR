#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/vss_lean.hpp"

namespace duckdb {

VSSLeanSource::VSSLeanSource(Allocator &allocator_p, StorageIndex column_p, const idx_t num_dimensions)
    : codec(num_dimensions), allocator(allocator_p), column(std::move(column_p)) {
}

void VSSLeanSource::SetTable(DataTable &table_p) {
	table = &table_p;
}

// Every row the table holds, deleted ones included (FORCE_FETCH): an indexed QVEC8 value never changes in place (DuckDB
// makes an UPDATE of an indexed column a delete and an insert), and an index serves every transaction, also those that
// still see a row another one deleted. Searches apply each reader's snapshot before ranking.
template <class ROW_ID, class ROW_FUNCTION>
void VSSLeanSource::ForEachRecord(const ROW_ID *row_ids, const idx_t count, ROW_FUNCTION &&row) const {
	DataChunk chunk;
	chunk.Initialize(allocator, {QVec8Type::Get(codec.num_dimensions), LogicalType::ROW_TYPE});
	Vector row_id_vector(LogicalType::ROW_TYPE);
	auto row_id_data = FlatVector::GetDataMutable<row_t>(row_id_vector);
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		for (idx_t i = 0; i < batch; i++) {
			row_id_data[i] = static_cast<row_t>(row_ids[start + i]);
		}
		chunk.Reset();
		ColumnFetchState fetch_state;
		fetch_state.fetch_type = FetchType::FORCE_FETCH;
		table.load()->GetRowGroupCollection()->Fetch(
		    TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()), chunk, {column, StorageIndex()},
		    row_id_vector, batch, fetch_state);
		const auto records = FlatVector::GetData<string_t>(chunk.data[0]);
		const auto &validity = FlatVector::Validity(chunk.data[0]);
		const auto fetched_row_ids = FlatVector::GetData<row_t>(chunk.data[1]);
		// The fetch keeps the order of row_ids, leaving out rows the table does not hold
		idx_t i = start;
		for (idx_t fetched = 0; fetched < chunk.size(); fetched++, i++) {
			while (static_cast<row_t>(row_ids[i]) != fetched_row_ids[fetched]) {
				i++;
			}
			if (validity.RowIsValid(fetched)) {
				row(i, QVec8Type::GetRecord(records[fetched], codec.num_dimensions));
			}
		}
	}
}

void VSSLeanSource::FetchRows(const uint32_t *row_ids, const size_t count, const RowFunction &row) {
	ForEachRecord(row_ids, count, [&](const idx_t i, const uint8_t *record) {
		row(i, PDX::LVQ8RecordHeader::Read(record).params, PDX::LVQ8RecordHeader::GetCodes(record));
	});
}

void VSSLeanSource::ReadEmbeddings(const row_t *row_ids, const idx_t count, float *out) {
	idx_t num_read = 0;
	ForEachRecord(row_ids, count, [&](const idx_t i, const uint8_t *record) {
		codec.Decode(record, out + i * codec.num_dimensions);
		num_read++;
	});
	if (num_read != count) {
		throw InternalException("DuckIR VSS: the table no longer holds a row of a lean row group");
	}
}

} // namespace duckdb
