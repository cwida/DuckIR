#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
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
    : allocator(allocator_p), column(std::move(column_p)), num_dimensions(num_dimensions_p),
      rotation(QVec8Rotation::Create(num_dimensions_p)) {
}

VSSLeanSource::~VSSLeanSource() = default;

void VSSLeanSource::SetTable(DataTable &table_p) {
	table = &table_p;
}

// The base, step and squared norm of FACTOR_BLOCK_SIZE rows from a multiple of it
struct VSSLeanSource::FactorBlock {
	// The rows of the block the table held when it was read
	idx_t count = 0;
	float base[FACTOR_BLOCK_SIZE];
	float step[FACTOR_BLOCK_SIZE];
	float squared_norm[FACTOR_BLOCK_SIZE];
};

// Reads the block with one scan of the three fields: a fetch of single rows would decode a whole vector of each
// compressed field per row. Every row the table holds, deleted ones included, as FetchQVec8Codes reads them.
shared_ptr<const VSSLeanSource::FactorBlock> VSSLeanSource::ReadFactorBlock(DataTable &data_table,
                                                                            const idx_t block_index) const {
	auto block = make_shared_ptr<FactorBlock>();
	const auto first_row = static_cast<row_t>(block_index * FACTOR_BLOCK_SIZE);
	const std::vector<VSSRowRange> ranges {{first_row, first_row + static_cast<row_t>(FACTOR_BLOCK_SIZE)}};
	StorageIndex factors(column.GetPrimaryIndex(),
	                     {StorageIndex(QVec8Type::BASE_INDEX), StorageIndex(QVec8Type::STEP_INDEX),
	                      StorageIndex(QVec8Type::SQUARED_NORM_INDEX)});
	TableRangeScanner scanner(data_table, allocator, {std::move(factors), StorageIndex()},
	                          {QVec8Type::Get(num_dimensions), LogicalType::ROW_TYPE},
	                          TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()), ranges,
	                          DeletedScanType::INCLUDE_ALL_DELETED);
	while (scanner.Next()) {
		auto &entries = StructVector::GetEntries(scanner.chunk.data[0]);
		UnifiedVectorFormat base, step, squared_norm;
		entries[QVec8Type::BASE_INDEX].ToUnifiedFormat(base);
		entries[QVec8Type::STEP_INDEX].ToUnifiedFormat(step);
		entries[QVec8Type::SQUARED_NORM_INDEX].ToUnifiedFormat(squared_norm);
		const auto row_ids = FlatVector::GetData<row_t>(scanner.chunk.data[1]);
		for (idx_t sel_idx = 0; sel_idx < scanner.sel_count; sel_idx++) {
			const idx_t i = scanner.sel.IsSet() ? scanner.sel.get_index(sel_idx) : sel_idx;
			const auto offset = static_cast<idx_t>(row_ids[i] - first_row);
			// A NULL value has no index entry, so nothing fetches it
			block->base[offset] = UnifiedVectorFormat::GetData<float>(base)[base.sel->get_index(i)];
			block->step[offset] = UnifiedVectorFormat::GetData<float>(step)[step.sel->get_index(i)];
			block->squared_norm[offset] =
			    UnifiedVectorFormat::GetData<float>(squared_norm)[squared_norm.sel->get_index(i)];
			block->count = MaxValue(block->count, offset + 1);
		}
	}
	return std::move(block);
}

// The block that holds row_id, read again if the table held fewer rows when it was read
shared_ptr<const VSSLeanSource::FactorBlock> VSSLeanSource::GetFactorBlock(DataTable &data_table, const row_t row_id) {
	const idx_t block_index = static_cast<idx_t>(row_id) / FACTOR_BLOCK_SIZE;
	const idx_t offset = static_cast<idx_t>(row_id) % FACTOR_BLOCK_SIZE;
	{
		const lock_guard<mutex> guard(factor_lock);
		if (block_index < factor_blocks.size() && factor_blocks[block_index] &&
		    offset < factor_blocks[block_index]->count) {
			return factor_blocks[block_index];
		}
	}
	auto block = ReadFactorBlock(data_table, block_index);
	const lock_guard<mutex> guard(factor_lock);
	if (block_index >= factor_blocks.size()) {
		factor_blocks.resize(block_index + 1);
	}
	factor_blocks[block_index] = block;
	return block;
}

namespace {
// The rows FetchRows returns: factors copied from the factor blocks, codes copied, or pointed at in the one fetch of
// them that holds all rows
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

// Reads the codes and row ids of row_ids (at most STANDARD_VECTOR_SIZE) into chunk, in their order, leaving out rows
// the table does not hold. Every row the table holds, deleted ones included (FORCE_FETCH): a QVEC8 value never changes
// in place (an UPDATE of it is a delete and an insert, since it holds an array), and an index serves every
// transaction, also those that still see a row another one deleted. Searches apply each reader's snapshot before
// ranking.
static void FetchQVec8Codes(DataTable &table, Allocator &allocator, const StorageIndex &column,
                            const idx_t num_dimensions, const uint32_t *row_ids, const idx_t count, DataChunk &chunk) {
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
	table.GetRowGroupCollection()->Fetch(TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()), chunk,
	                                     {std::move(codes), StorageIndex()}, row_id_vector, count, fetch_state);
}

void VSSLeanSource::FetchRows(const uint32_t *row_ids, const size_t count, PDX::LVQ8Rows &out) {
	auto &data_table = *table.load();
	auto buffer = std::make_shared<LVQ8RowsBuffer>(count);
	shared_ptr<const FactorBlock> block;
	for (idx_t i = 0; i < count; i++) {
		const idx_t offset = row_ids[i] % FACTOR_BLOCK_SIZE;
		if (!block || row_ids[i] / FACTOR_BLOCK_SIZE != row_ids[i - 1] / FACTOR_BLOCK_SIZE) {
			block = GetFactorBlock(data_table, static_cast<row_t>(row_ids[i]));
		}
		if (offset >= block->count) {
			buffer->present[i] = 0;
			continue;
		}
		buffer->base[i] = block->base[offset];
		buffer->step[i] = block->step[offset];
		buffer->squared_norm[i] = block->squared_norm[offset];
	}
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		auto &chunk = buffer->codes_chunk;
		chunk.Destroy();
		FetchQVec8Codes(data_table, allocator, column, num_dimensions, row_ids + start, batch, chunk);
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

void VSSLeanSource::ReadEmbeddings(const row_t *row_ids, const idx_t count, float *out) {
	PDX::LVQ8Rows rows;
	std::vector<uint32_t> ids(row_ids, row_ids + count);
	FetchRows(ids.data(), count, rows);
	for (idx_t i = 0; i < count; i++) {
		float *row = out + i * num_dimensions;
		if (rows.present && !rows.present[i]) {
			throw InternalException("DuckIR VSS: the table no longer holds a row of a lean row group");
		}
		DequantizeCodes(rows.base[i], rows.step[i], rows.codes + i * num_dimensions, num_dimensions, row);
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
