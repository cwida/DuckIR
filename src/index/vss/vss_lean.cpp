#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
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

// Every row the table holds, deleted ones included (FORCE_FETCH): a QVEC8 value never changes in place (an UPDATE of
// it is a delete and an insert, since it holds an array), and an index serves every transaction, also those that still
// see a row another one deleted. Searches apply each reader's snapshot before ranking.
void VSSLeanSource::FetchCodes(const uint32_t *row_ids, const idx_t count, DataChunk &chunk) const {
	D_ASSERT(count <= STANDARD_VECTOR_SIZE);
	StorageIndex codes(column.GetPrimaryIndex(), {StorageIndex(QVec8Type::CODES_INDEX)});
	codes.SetPushdownExtract();
	chunk.Initialize(allocator, {LogicalType::ARRAY(LogicalType::UTINYINT, num_dimensions), LogicalType::ROW_TYPE});
	Vector row_id_vector(LogicalType::ROW_TYPE, count);
	auto data = FlatVector::GetDataMutable<row_t>(row_id_vector);
	for (idx_t i = 0; i < count; i++) {
		data[i] = static_cast<row_t>(row_ids[i]);
	}
	ColumnFetchState fetch_state;
	fetch_state.fetch_type = FetchType::FORCE_FETCH;
	table.load()->GetRowGroupCollection()->Fetch(TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()),
	                                             chunk, {std::move(codes), StorageIndex()}, row_id_vector, count,
	                                             fetch_state);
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

void VSSLeanSource::Unrotate(float *row) const {
	if (rotation) {
		rotation->Unrotate(row, row);
	}
}

VSSLeanRows::VSSLeanRows(const VSSLeanSource &source_p, const row_t row_start_p)
    : source(source_p), row_start(row_start_p) {
}

void VSSLeanRows::SetFactors(const row_t *row_ids, const LVQ8Factors *row_factors, const idx_t count) {
	for (idx_t i = 0; i < count; i++) {
		D_ASSERT(row_ids[i] >= row_start);
		const auto offset = static_cast<idx_t>(row_ids[i] - row_start);
		if (offset >= factors.size()) {
			factors.resize(offset + 1, LVQ8Factors {0.0f, 0.0f, 0.0f});
		}
		factors[offset] = row_factors[i];
	}
}

namespace {
// The rows FetchRows returns: factors copied, codes copied, or pointed at in the one fetch of them that holds all rows
struct LVQ8RowsBuffer {
	explicit LVQ8RowsBuffer(const idx_t count) : base(count), step(count), squared_norm(count), present(count, 1) {
	}
	std::vector<float> base;
	std::vector<float> step;
	std::vector<float> squared_norm;
	std::vector<uint8_t> present;
	std::vector<uint8_t> codes;
	DataChunk codes_chunk;
};
} // namespace

void VSSLeanRows::FetchRows(const uint32_t *row_ids, const size_t count, PDX::LVQ8Rows &out) {
	const idx_t num_dimensions = source.num_dimensions;
	auto buffer = std::make_shared<LVQ8RowsBuffer>(count);
	for (idx_t i = 0; i < count; i++) {
		const auto offset = static_cast<idx_t>(static_cast<row_t>(row_ids[i]) - row_start);
		if (offset >= factors.size()) {
			buffer->present[i] = 0;
			continue;
		}
		const auto &row = factors[offset];
		buffer->base[i] = row.base;
		buffer->step[i] = row.step;
		buffer->squared_norm[i] = row.squared_norm;
	}
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		auto &chunk = buffer->codes_chunk;
		chunk.Destroy();
		source.FetchCodes(row_ids + start, batch, chunk);
		auto &codes = ArrayVector::GetChildMutable(chunk.data[0]);
		codes.Flatten();
		const auto fetched_codes = FlatVector::GetData<uint8_t>(codes);
		// Usually all rows in one fetch: out points at its codes
		if (batch == count && chunk.size() == count) {
			out.codes = fetched_codes;
			break;
		}
		buffer->codes.resize(count * num_dimensions);
		const auto fetched_row_ids = FlatVector::GetData<row_t>(chunk.data[1]);
		// The fetch keeps the order of row_ids
		idx_t next = start;
		for (idx_t i = 0; i < chunk.size(); i++) {
			for (; static_cast<row_t>(row_ids[next]) != fetched_row_ids[i]; next++) {
				buffer->present[next] = 0;
			}
			memcpy(buffer->codes.data() + next * num_dimensions, fetched_codes + i * num_dimensions, num_dimensions);
			next++;
		}
		for (; next < start + batch; next++) {
			buffer->present[next] = 0;
		}
		out.codes = buffer->codes.data();
	}
	out.base = buffer->base.data();
	out.step = buffer->step.data();
	out.squared_norm = buffer->squared_norm.data();
	out.present = buffer->present.data();
	out.keep_alive = std::move(buffer);
}

void VSSLeanRows::ReadEmbeddings(const row_t *row_ids, const idx_t count, float *out) {
	const idx_t num_dimensions = source.num_dimensions;
	PDX::LVQ8Rows rows;
	std::vector<uint32_t> ids(row_ids, row_ids + count);
	FetchRows(ids.data(), count, rows);
	for (idx_t i = 0; i < count; i++) {
		float *row = out + i * num_dimensions;
		if (!rows.present[i]) {
			throw InternalException("DuckIR VSS: the table no longer holds a row of a lean row group");
		}
		DequantizeCodes(rows.base[i], rows.step[i], rows.codes + i * num_dimensions, num_dimensions, row);
		source.Unrotate(row);
	}
}

void VSSLeanRows::Write(std::ostream &out) const {
	PDX::WriteValue(out, static_cast<uint64_t>(factors.size()));
	out.write(reinterpret_cast<const char *>(factors.data()),
	          static_cast<std::streamsize>(factors.size() * sizeof(LVQ8Factors)));
}

void VSSLeanRows::Read(std::istream &in) {
	PDX::StreamReader reader {in};
	factors.resize(PDX::ReadValue<uint64_t>(reader));
	reader.Read(factors.data(), factors.size() * sizeof(LVQ8Factors));
}

} // namespace duckdb
