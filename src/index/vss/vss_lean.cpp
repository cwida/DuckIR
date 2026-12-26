#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/index_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/storage/table/row_group.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_lean.hpp"
#include "index/vss/vss_module.hpp"
#include "pdx/common.hpp"
#include "pdx/indexes/cluster.hpp"
#include "index/vss/vss_qvec8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace duckdb {

// Lean mode prototype: reads a cluster's row range of a QVEC8 column from the table.

// Reads rows [row_start, row_start + count) of the columns `column_ids` that are visible to `transaction` into
// `result`, which must hold count rows. DuckDB's bulk row fetch: deleted rows are left out.
static void FetchRowRange(DuckTransaction &transaction, DataTable &table, const vector<StorageIndex> &column_ids,
                          const row_t row_start, const idx_t count, DataChunk &result, ColumnFetchState &fetch_state) {
	Vector row_ids(LogicalType::ROW_TYPE, count);
	auto data = reinterpret_cast<row_t *>(FlatVector::GetDataMutable(row_ids));
	for (idx_t i = 0; i < count; i++) {
		data[i] = row_start + static_cast<row_t>(i);
	}
	table.Fetch(transaction, result, column_ids, row_ids, count, fetch_state);
}

//------------------------------------------------------------------------------
// VSSLeanSource
//------------------------------------------------------------------------------

VSSLeanSource::VSSLeanSource(Allocator &allocator_p, StorageIndex column_p, const idx_t num_dimensions_p,
                             const bool is_normalized_p)
    : allocator(allocator_p), column(std::move(column_p)), num_dimensions(num_dimensions_p),
      is_normalized(is_normalized_p) {
}

std::atomic<bool> VSSLeanSource::drop_clusters {false};

void VSSLeanSource::SetTable(DataTable &table_p) {
	table = &table_p;
}

// The factor that normalizes a row whose dequantized values have squared norm squared_norm (1 without normalization)
static float NormalizeFactor(const bool is_normalized, const float squared_norm) {
	return is_normalized && squared_norm > 0 ? 1.0f / std::sqrt(squared_norm) : 1.0f;
}

// Lean reads see every committed row and every deleted one: a QVEC8 value never changes in place (an UPDATE of it is
// a delete and an insert, since it holds an array), and a filled cluster serves every transaction, also those that
// still see a row another one deleted. Searches apply each reader's snapshot before ranking.
static TableRangeScanner MakeLeanScanner(DataTable &table, Allocator &allocator, const StorageIndex &column,
                                         const idx_t num_dimensions, const std::vector<VSSRowRange> &ranges) {
	return TableRangeScanner(table, allocator, {column, StorageIndex()},
	                         {QVec8Type::Get(num_dimensions), LogicalType::ROW_TYPE},
	                         TransactionData(MAX_TRANSACTION_ID, VisibilityBound::AllCommitted()), ranges,
	                         DeletedScanType::INCLUDE_ALL_DELETED);
}

VSSLeanSource::QuantizationParams VSSLeanSource::ComputeParams(const std::vector<uint32_t> &row_ids) {
	std::vector<VSSRowRange> ranges;
	for (const auto row_id : row_ids) {
		if (!ranges.empty() && ranges.back().end == static_cast<row_t>(row_id)) {
			ranges.back().end++;
		} else {
			ranges.push_back({static_cast<row_t>(row_id), static_cast<row_t>(row_id) + 1});
		}
	}
	// Every row's codes span 0 to 255 (QVEC8's step is its range / 255), so its values span base to base + 255 * step
	auto scanner = MakeLeanScanner(*table.load(), allocator, column, num_dimensions, ranges);
	float lo = NumericLimits<float>::Maximum();
	float hi = NumericLimits<float>::Minimum();
	while (scanner.Next()) {
		const QVec8VectorReader reader(scanner.chunk.data[0]);
		for (idx_t i = 0; i < scanner.sel_count; i++) {
			QVec8Row row;
			if (!reader.GetRow(scanner.sel.IsSet() ? scanner.sel.get_index(i) : i, row)) {
				continue;
			}
			const float factor = NormalizeFactor(is_normalized, row.squared_norm);
			lo = std::min(lo, row.base * factor);
			hi = std::max(hi, (row.base + 255.0f * row.step) * factor);
		}
	}
	const float range = hi - lo;
	return {lo, range > 0 ? 255.0f / range : 1.0f};
}

void VSSLeanSource::SetParams(const row_t row_start, const QuantizationParams params_p) {
	lock_guard<mutex> guard(lock);
	params[row_start] = params_p;
}

void VSSLeanSource::FillCluster(const row_t row_start, const idx_t row_count, const idx_t num_embeddings,
                                char *const dst) {
	QuantizationParams quantization;
	{
		lock_guard<mutex> guard(lock);
		const auto it = params.find(row_start);
		if (it == params.end()) {
			throw InternalException("DuckIR VSS: a lean row group has no quantization parameters");
		}
		quantization = it->second;
	}
	const idx_t n = num_dimensions;
	const auto row_ids = reinterpret_cast<const uint32_t *>(dst);
	// The cluster's rows in row id order (usually already), as row ranges
	std::vector<uint32_t> order(num_embeddings);
	std::iota(order.begin(), order.end(), 0);
	if (!std::is_sorted(row_ids, row_ids + num_embeddings)) {
		std::vector<uint64_t> keys(num_embeddings);
		for (idx_t i = 0; i < num_embeddings; i++) {
			keys[i] = (static_cast<uint64_t>(row_ids[i]) << 32) | i;
		}
		std::sort(keys.begin(), keys.end());
		for (idx_t i = 0; i < num_embeddings; i++) {
			order[i] = static_cast<uint32_t>(keys[i]);
		}
	}
	std::vector<VSSRowRange> ranges;
	for (const auto position : order) {
		const auto row_id = static_cast<row_t>(row_ids[position]);
		if (!ranges.empty() && ranges.back().end == row_id) {
			ranges.back().end++;
		} else {
			ranges.push_back({row_id, row_id + 1});
		}
	}
	// Each row's codes go straight to PDX's compact u8 layout: the vertical dimensions in groups of
	// U8_INTERLEAVE_SIZE, each group's rows one after the other, then the horizontal dimensions in blocks of H_DIM_SIZE
	const auto split = PDX::GetPDXDimensionSplit(static_cast<uint32_t>(n));
	const idx_t vertical = split.vertical_dimensions;
	D_ASSERT(vertical % PDX::U8_INTERLEAVE_SIZE == 0 && (n - vertical) % PDX::H_DIM_SIZE == 0);
	uint8_t *const data = reinterpret_cast<uint8_t *>(dst) + num_embeddings * sizeof(uint32_t);
	uint8_t *const horizontal = data + num_embeddings * vertical;
	std::vector<bool> filled(num_embeddings, false);
	auto row_codes = make_unsafe_uniq_array_uninitialized<uint8_t>(n);
	auto scanner = MakeLeanScanner(*table.load(), allocator, column, num_dimensions, ranges);
	idx_t next = 0;
	while (scanner.Next()) {
		const QVec8VectorReader reader(scanner.chunk.data[0]);
		const auto scanned_row_ids = FlatVector::GetData<row_t>(scanner.chunk.data[1]);
		for (idx_t i = 0; i < scanner.sel_count; i++) {
			const idx_t chunk_row = scanner.sel.IsSet() ? scanner.sel.get_index(i) : i;
			const auto row_id = scanned_row_ids[chunk_row];
			while (next < num_embeddings && static_cast<row_t>(row_ids[order[next]]) < row_id) {
				next++;
			}
			if (next == num_embeddings || static_cast<row_t>(row_ids[order[next]]) != row_id) {
				continue;
			}
			QVec8Row row;
			if (!reader.GetRow(chunk_row, row)) {
				continue;
			}
			// code' = round((factor * (base + step * c) - index_base) * index_scale) = floor(a + b * c)
			const float factor = NormalizeFactor(is_normalized, row.squared_norm);
			const float a = (row.base * factor - quantization.base) * quantization.scale + 0.5f;
			const float b = row.step * factor * quantization.scale;
			uint8_t *__restrict const codes = row_codes.get();
			const uint8_t *__restrict const source = row.codes;
			for (idx_t d = 0; d < n; d++) {
				const float v = std::min(std::max(a + b * static_cast<float>(source[d]), 0.0f), 255.0f);
				codes[d] = static_cast<uint8_t>(static_cast<int32_t>(v));
			}
			const idx_t r = order[next];
			for (idx_t d = 0; d < vertical; d += PDX::U8_INTERLEAVE_SIZE) {
				memcpy(data + d * num_embeddings + r * PDX::U8_INTERLEAVE_SIZE, codes + d, PDX::U8_INTERLEAVE_SIZE);
			}
			for (idx_t d = vertical; d < n; d += PDX::H_DIM_SIZE) {
				memcpy(horizontal + (d - vertical) * num_embeddings + r * PDX::H_DIM_SIZE, codes + d, PDX::H_DIM_SIZE);
			}
			filled[r] = true;
		}
	}
	// Rows the table no longer holds (a checkpoint dropped them once no transaction could see them) get zero codes:
	// no search ranks them
	for (idx_t r = 0; r < num_embeddings; r++) {
		if (filled[r]) {
			continue;
		}
		for (idx_t d = 0; d < vertical; d += PDX::U8_INTERLEAVE_SIZE) {
			memset(data + d * num_embeddings + r * PDX::U8_INTERLEAVE_SIZE, 0, PDX::U8_INTERLEAVE_SIZE);
		}
		for (idx_t d = vertical; d < n; d += PDX::H_DIM_SIZE) {
			memset(horizontal + (d - vertical) * num_embeddings + r * PDX::H_DIM_SIZE, 0, PDX::H_DIM_SIZE);
		}
	}
}

//------------------------------------------------------------------------------
// duckir_lean_read_benchmark(table, column, starts, count, mode): reads `count` rows from each start with
// DuckDB's bulk row fetch (mode 'fetch') or with a table scan from the vector holding the start (mode 'scan'), and
// returns the microseconds and the rows each read. Prototype only.
//------------------------------------------------------------------------------

struct LeanReadBenchmarkBindData : public TableFunctionData {
	DataTable *table = nullptr;
	PhysicalIndex column {0};
	LogicalType type;
	vector<idx_t> starts;
	idx_t count = 0;
	string mode;
};

struct LeanReadBenchmarkState : public GlobalTableFunctionState {
	bool done = false;
};

static unique_ptr<FunctionData> LeanReadBenchmarkBind(ClientContext &context, TableFunctionBindInput &input,
                                                      vector<LogicalType> &return_types, vector<Identifier> &names) {
	auto result = make_uniq<LeanReadBenchmarkBindData>();
	auto &table_entry = Catalog::GetEntry<TableCatalogEntry>(
	    context, QualifiedName(Identifier(""), Identifier(""), Identifier(input.inputs[0].GetValue<string>())));
	result->table = &table_entry.GetStorage();
	auto &column = table_entry.GetColumn(Identifier(input.inputs[1].GetValue<string>()));
	result->column = column.Physical();
	result->type = column.Type();
	for (auto &start : ListValue::GetChildren(input.inputs[2])) {
		result->starts.push_back(start.GetValue<idx_t>());
	}
	result->count = input.inputs[3].GetValue<idx_t>();
	result->mode = input.inputs[4].GetValue<string>();
	if (result->mode != "fetch" && result->mode != "scan") {
		throw BinderException("mode must be 'fetch' or 'scan'");
	}
	names.emplace_back("microseconds");
	return_types.push_back(LogicalType::DOUBLE);
	names.emplace_back("rows_read");
	return_types.push_back(LogicalType::UBIGINT);
	names.emplace_back("checksum");
	return_types.push_back(LogicalType::UBIGINT);
	return std::move(result);
}

static unique_ptr<GlobalTableFunctionState> LeanReadBenchmarkInit(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<LeanReadBenchmarkState>();
}

static uint64_t Checksum(Vector &vector, const idx_t count) {
	uint64_t sum = 0;
	if (QVec8Type::Is(vector.GetType())) {
		auto &codes = ArrayVector::GetChild(StructVector::GetEntries(vector)[QVec8Type::CODES_INDEX]);
		const auto n = QVec8Type::GetNumDimensions(vector.GetType());
		const auto data = FlatVector::GetData(codes);
		for (idx_t i = 0; i < count * n; i++) {
			sum += data[i];
		}
	}
	return sum;
}

static void LeanReadBenchmarkExecute(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	auto &state = data_p.global_state->Cast<LeanReadBenchmarkState>();
	if (state.done) {
		return;
	}
	auto &bind = data_p.bind_data->Cast<LeanReadBenchmarkBindData>();
	uint64_t rows_read = 0;
	uint64_t checksum = 0;
	const auto begin = std::chrono::steady_clock::now();
	vector<StorageIndex> column_ids {StorageIndex(bind.column.index)};
	if (bind.mode == "fetch") {
		auto &transaction = DuckTransaction::Get(context, bind.table->db);
		ColumnFetchState fetch_state;
		DataChunk chunk;
		chunk.Initialize(context, {bind.type}, bind.count);
		for (auto start : bind.starts) {
			chunk.Reset();
			FetchRowRange(transaction, *bind.table, column_ids, static_cast<row_t>(start), bind.count, chunk,
			              fetch_state);
			rows_read += chunk.size();
			checksum += Checksum(chunk.data[0], chunk.size());
		}
	} else {
		DataChunk chunk;
		chunk.Initialize(context, {bind.type});
		auto &transaction = DuckTransaction::Get(context, bind.table->db);
		ScanOptions options(transaction);
		for (auto start : bind.starts) {
			TableScanState scan_state;
			scan_state.Initialize(column_ids);
			bind.table->GetRowGroupCollection()->InitializeScanWithOffset(QueryContext(context), scan_state.table_state,
			                                                              column_ids, start, start + bind.count);
			while (true) {
				chunk.Reset();
				scan_state.table_state.Scan(options, chunk);
				if (chunk.size() == 0) {
					break;
				}
				chunk.Flatten();
				rows_read += chunk.size();
				checksum += Checksum(chunk.data[0], chunk.size());
			}
		}
	}
	const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
	output.data[0].Append(Value::DOUBLE(us));
	output.data[1].Append(Value::UBIGINT(rows_read));
	output.data[2].Append(Value::UBIGINT(checksum));
	output.CheckCardinality(1);
	state.done = true;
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
	TableFunction function("duckir_lean_read_benchmark",
	                       FunctionSignature()
	                           .AddPositionalOnly("table_name", LogicalType::VARCHAR)
	                           .AddPositionalOnly("column_name", LogicalType::VARCHAR)
	                           .AddPositionalOnly("starts", LogicalType::LIST(LogicalType::UBIGINT))
	                           .AddPositionalOnly("count", LogicalType::UBIGINT)
	                           .AddPositionalOnly("mode", LogicalType::VARCHAR),
	                       LeanReadBenchmarkExecute, LeanReadBenchmarkBind, LeanReadBenchmarkInit);
	loader.RegisterFunction(CreateTableFunctionInfo(std::move(function)));
	TableFunction cluster_order("duckir_lean_cluster_order",
	                            FunctionSignature().AddPositionalOnly("index_name", LogicalType::VARCHAR),
	                            LeanClusterOrderExecute, LeanClusterOrderBind, LeanClusterOrderInit);
	loader.RegisterFunction(CreateTableFunctionInfo(std::move(cluster_order)));

	ExtensionOption option(
	    "[HIDDEN] Lean mode prototype: whether searches drop each cluster filled from the table when they "
	    "release it, so that every probe reads the table (default: false).",
	    LogicalType::BOOLEAN, nullptr, Value::BOOLEAN(false), SetScope::GLOBAL, /*is_debug_p=*/true,
	    /*is_deprecated_p=*/false);
	option.supports_global = true;
	option.supports_session = false;
	loader.GetDatabaseInstance().config.AddExtensionOption(VSSLeanSource::DROP_CLUSTERS_SETTING, std::move(option));
}

} // namespace duckdb
