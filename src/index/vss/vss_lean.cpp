#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_lean.hpp"
#include "index/vss/vss_qvec8.hpp"

#include <cstring>
#include <memory>

namespace duckdb {

VSSLeanSource::VSSLeanSource(Allocator &allocator_p, StorageIndex column_p, const idx_t num_dimensions_p)
    : num_dimensions(num_dimensions_p), allocator(allocator_p), column(std::move(column_p)),
      rotation(QVec8Rotation::Create(num_dimensions_p)) {
}

VSSLeanSource::~VSSLeanSource() = default;

void VSSLeanSource::SetTable(DataTable &table_p) {
	table = &table_p;
}

// Every row the table holds, deleted ones included (FORCE_FETCH): an indexed QVEC8 value never changes in place (DuckDB
// makes an UPDATE of an indexed column a delete and an insert), and an index serves every transaction, also those that
// still see a row another one deleted. Searches apply each reader's snapshot before ranking.
void VSSLeanSource::FetchRecords(const uint32_t *row_ids, const idx_t count, DataChunk &chunk) const {
	D_ASSERT(count <= STANDARD_VECTOR_SIZE);
	chunk.Initialize(allocator, {QVec8Type::Get(num_dimensions), LogicalType::ROW_TYPE}, count);
	Vector row_id_vector(LogicalType::ROW_TYPE, count);
	auto data = FlatVector::GetDataMutable<row_t>(row_id_vector);
	for (idx_t i = 0; i < count; i++) {
		data[i] = static_cast<row_t>(row_ids[i]);
	}
	ColumnFetchState fetch_state;
	fetch_state.fetch_type = FetchType::FORCE_FETCH;
	table.load()->GetRowGroupCollection()->Fetch(TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()),
	                                             chunk, {column, StorageIndex()}, row_id_vector, count, fetch_state);
}

namespace {
// The rows FetchRows returns: pointers into the fetched records
struct LVQ8RowsBuffer {
	std::vector<const uint8_t *> records;
	std::vector<unique_ptr<DataChunk>> chunks;
};
} // namespace

void VSSLeanSource::FetchRows(const uint32_t *row_ids, const size_t count, PDX::LVQ8Rows &out) {
	const auto record_size = QVec8Type::GetRecordSize(num_dimensions);
	auto buffer = std::make_shared<LVQ8RowsBuffer>();
	buffer->records.assign(count, nullptr);
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		auto chunk = make_uniq<DataChunk>();
		FetchRecords(row_ids + start, batch, *chunk);
		const auto records = FlatVector::GetData<string_t>(chunk->data[0]);
		const auto &validity = FlatVector::Validity(chunk->data[0]);
		const auto fetched_row_ids = FlatVector::GetData<row_t>(chunk->data[1]);
		// The fetch keeps the order of row_ids
		idx_t next = start;
		for (idx_t i = 0; i < chunk->size(); i++, next++) {
			while (static_cast<row_t>(row_ids[next]) != fetched_row_ids[i]) {
				next++;
			}
			if (!validity.RowIsValid(i)) {
				continue;
			}
			if (records[i].GetSize() != record_size) {
				throw InvalidInputException("A %s holds %llu bytes, not %llu",
				                            QVec8Type::Get(num_dimensions).ToString(), record_size,
				                            records[i].GetSize());
			}
			buffer->records[next] = const_data_ptr_cast(records[i].GetData());
		}
		buffer->chunks.push_back(std::move(chunk));
	}
	out.records = buffer->records.data();
	out.keep_alive = std::move(buffer);
}

void VSSLeanSource::ReadEmbeddings(const row_t *row_ids, const idx_t count, float *out) {
	PDX::LVQ8Rows rows;
	std::vector<uint32_t> ids(row_ids, row_ids + count);
	FetchRows(ids.data(), count, rows);
	for (idx_t i = 0; i < count; i++) {
		if (!rows.records[i]) {
			throw InternalException("DuckIR VSS: the table no longer holds a row of a lean row group");
		}
		const auto header = PDX::LVQ8RecordHeader::Read(rows.records[i]);
		float *row = out + i * num_dimensions;
		DequantizeCodes(header.params.quantization_base, header.params.quantization_step,
		                PDX::LVQ8RecordHeader::GetCodes(rows.records[i]), num_dimensions, row);
		if (rotation) {
			rotation->Unrotate(row, row);
		}
	}
}

unique_ptr<float[]> VSSLeanSource::RotateQuery(const float *normalized_query) const {
	auto query = make_uniq_array<float>(num_dimensions);
	if (rotation) {
		rotation->Rotate(normalized_query, query.get());
	} else {
		memcpy(query.get(), normalized_query, num_dimensions * sizeof(float));
	}
	return query;
}

} // namespace duckdb
