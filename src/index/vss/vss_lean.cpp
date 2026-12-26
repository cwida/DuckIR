#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/index_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_lean.hpp"
#include "index/vss/vss_module.hpp"
#include "index/vss/vss_qvec8.hpp"

#include <cstring>
#include <memory>

namespace duckdb {

VSSLeanSource::VSSLeanSource(Allocator &allocator_p, StorageIndex column_p, const idx_t num_dimensions_p)
    : allocator(allocator_p), column(std::move(column_p)), num_dimensions(num_dimensions_p),
      rotation(QVec8Rotation::Create(num_dimensions_p)) {
}

VSSLeanSource::~VSSLeanSource() = default;

std::atomic<bool> VSSLeanSource::drop_clusters {false};

void VSSLeanSource::SetTable(DataTable &table_p) {
	table = &table_p;
}

uint32_t VSSLeanSource::GetNumStoredChunks(const idx_t num_dimensions) {
	const idx_t kept_dimensions = (num_dimensions + 3) / 4;
	return static_cast<uint32_t>((kept_dimensions + PDX::SAQ_CHUNK_SIZE - 1) / PDX::SAQ_CHUNK_SIZE);
}

// TEMP experiment: rows, fetches and 256 KiB blocks of codes per query
#include <cstdlib>
#include <mutex>
#include <set>
static std::mutex exp_lock;
static std::set<uint64_t> exp_blocks;
static uint64_t exp_rows = 0, exp_calls = 0, exp_blocks_total = 0, exp_queries = 0;
void LeanExperimentEndQuery() {
	std::lock_guard<std::mutex> g(exp_lock);
	exp_blocks_total += exp_blocks.size();
	exp_blocks.clear();
	exp_queries++;
	if (exp_queries % 100 == 0 && std::getenv("LEAN_STATS")) {
		fprintf(stderr, "LEANSTATS rows/query %.1f calls/query %.1f blocks/query %.1f\n", double(exp_rows) / 100,
		        double(exp_calls) / 100, double(exp_blocks_total) / 100);
		exp_rows = exp_calls = exp_blocks_total = 0;
	}
}
static void CountExperiment(const uint32_t *row_ids, idx_t count, idx_t num_dimensions) {
	std::lock_guard<std::mutex> g(exp_lock);
	exp_rows += count;
	exp_calls++;
	for (idx_t i = 0; i < count; i++) {
		const uint64_t rg = row_ids[i] / 122880, off = row_ids[i] % 122880;
		exp_blocks.insert((rg << 32) | (off * num_dimensions / 262144));
	}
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
		entries[QVec8Type::BASE_INDEX].ToUnifiedFormat(scanner.chunk.size(), base);
		entries[QVec8Type::STEP_INDEX].ToUnifiedFormat(scanner.chunk.size(), step);
		entries[QVec8Type::SQUARED_NORM_INDEX].ToUnifiedFormat(scanner.chunk.size(), squared_norm);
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
shared_ptr<const VSSLeanSource::FactorBlock> VSSLeanSource::GetFactorBlock(DataTable &data_table,
                                                                          const row_t row_id) {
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
	LVQ8RowsBuffer(const idx_t count) : base(count), step(count), squared_norm(count), present(count, 1) {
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

void VSSLeanSource::FetchRows(const uint32_t *row_ids, const idx_t count, PDX::LVQ8Rows &out) {
	auto &data_table = *table.load();
	CountExperiment(row_ids, count, num_dimensions); // TEMP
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
		codes.Flatten(chunk.size() * num_dimensions);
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

void LeanExperimentEndQuery();
unique_ptr<float[]> VSSLeanSource::RotateQuery(const float *normalized_query) const {
	LeanExperimentEndQuery(); // TEMP: counts the previous query
	auto query = make_uniq_array<float>(num_dimensions);
	if (rotation) {
		rotation->Rotate(normalized_query, query.get());
	} else {
		memcpy(query.get(), normalized_query, num_dimensions * sizeof(float));
	}
	return query;
}

//------------------------------------------------------------------------------
// duckir_lean_cluster_order(index_name): each indexed row's id and the key that orders the table by cluster as the
// index stores its clusters. Prototype only: `CREATE TABLE sorted AS SELECT t.* FROM t JOIN
// duckir_lean_cluster_order('idx') o ON t.rowid = o.row_id ORDER BY o.sort_key, o.row_id`.
//------------------------------------------------------------------------------

struct LeanClusterOrderBindData : public TableFunctionData {
	string index_name;
};

struct LeanClusterOrderState : public GlobalTableFunctionState {
	std::vector<std::pair<row_t, uint64_t>> rows;
	bool loaded = false;
	idx_t offset = 0;
};

static unique_ptr<FunctionData> LeanClusterOrderBind(ClientContext &, TableFunctionBindInput &input,
                                                     vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto result = make_uniq<LeanClusterOrderBindData>();
	result->index_name = input.inputs[0].GetValue<string>();
	names.emplace_back("row_id");
	return_types.push_back(LogicalType::BIGINT);
	names.emplace_back("sort_key");
	return_types.push_back(LogicalType::UBIGINT);
	return std::move(result);
}

static unique_ptr<GlobalTableFunctionState> LeanClusterOrderInit(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<LeanClusterOrderState>();
}

static void LeanClusterOrderExecute(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	auto &state = data_p.global_state->Cast<LeanClusterOrderState>();
	if (!state.loaded) {
		auto &bind = data_p.bind_data->Cast<LeanClusterOrderBindData>();
		bool found = false;
		for (auto &schema : Catalog::GetAllSchemas(context)) {
			schema.get().Scan(context, CatalogType::INDEX_ENTRY, [&](CatalogEntry &entry) {
				auto &index_entry = entry.Cast<IndexCatalogEntry>();
				if (found || index_entry.index_type != VSSIndex::TYPE_NAME || index_entry.name != bind.index_name) {
					return;
				}
				auto &table_entry = Catalog::GetEntry<TableCatalogEntry>(
				    context, QualifiedName(index_entry.schema.catalog.GetName(), index_entry.GetSchemaName(),
				                           index_entry.GetTableName()));
				auto &table = table_entry.GetStorage();
				auto &info = *table.GetDataTableInfo();
				info.BindIndexes(context, VSSIndex::TYPE_NAME);
				for (auto index : info.GetIndexes().IndexEntries()) {
					if (index->GetBindState() == IndexBindState::BOUND && index->GetName() == bind.index_name) {
						auto handle = index->GetReadHandle<VSSIndex>();
						auto &vss_index = const_cast<VSSIndex &>(*handle.operator->()); // NOLINT
						auto lock = vss_index.SyncAndLockForSearch(context, table);
						vss_index.GetClusterOrder(state.rows);
						found = true;
					}
				}
			});
		}
		if (!found) {
			throw BinderException("DuckIR VSS index '%s' not found", bind.index_name);
		}
		state.loaded = true;
	}
	idx_t count = 0;
	auto row_ids = FlatVector::GetDataMutable<int64_t>(output.data[0]);
	auto keys = FlatVector::GetDataMutable<uint64_t>(output.data[1]);
	while (state.offset < state.rows.size() && count < STANDARD_VECTOR_SIZE) {
		row_ids[count] = state.rows[state.offset].first;
		keys[count] = state.rows[state.offset].second;
		state.offset++;
		count++;
	}
	output.SetChildCardinality(count);
}

void VSSModule::RegisterLeanPrototype(ExtensionLoader &loader) {
	TableFunction cluster_order("duckir_lean_cluster_order",
	                            FunctionSignature().AddPositionalOnly("index_name", LogicalType::VARCHAR),
	                            LeanClusterOrderExecute, LeanClusterOrderBind, LeanClusterOrderInit);
	loader.RegisterFunction(CreateTableFunctionInfo(std::move(cluster_order)));
	ExtensionOption option(
	    "[HIDDEN] Whether searches drop each paged cluster when they release it, so that every probe reads it "
	    "again (default: false).",
	    LogicalType::BOOLEAN, nullptr, Value::BOOLEAN(false), SetScope::GLOBAL, /*is_debug_p=*/true,
	    /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	loader.GetDatabaseInstance().config.AddExtensionOption(VSSLeanSource::DROP_CLUSTERS_SETTING, std::move(option));
}

} // namespace duckdb
