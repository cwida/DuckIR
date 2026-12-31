#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/main/attached_database.hpp"
#include "duckdb/parallel/async_result.hpp"
#include "duckdb/parallel/task_executor.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/storage/table/row_group_collection.hpp"
#include "duckdb/storage/table/row_group_segment_tree.hpp"
#include "duckdb/storage/table/scan_state.hpp"
#include "duckdb/storage/table_io_manager.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/transaction/duck_transaction_manager.hpp"
#include "duckdb/transaction/transaction_data.hpp"
#include "pdx/common.hpp"
#include "pdx/utils.hpp"
#include "index/vss/vss_index.hpp"
#include "index/vss/vss_parallel_executor.hpp"
#include "index/vss/vss_settings.hpp"

#include "index/vss/vss_module.hpp"

#include "duckdb/planner/operator/logical_get.hpp"

namespace duckdb {

VSSIndex::VSSIndex(const Identifier &name, IndexConstraintType index_constraint_type,
                   const vector<column_t> &column_ids, TableIOManager &table_io_manager,
                   const vector<unique_ptr<Expression>> &unbound_expressions, AttachedDatabase &db,
                   const case_insensitive_map_t<Value> &index_creation_options,
                   const IndexStorageInfo &persistence_info)
    : BoundIndex(name, TYPE_NAME, index_constraint_type, column_ids, table_io_manager, unbound_expressions, db),
      memory_allocator(BufferAllocator::Get(db.GetDatabase())), buffer_manager(BufferManager::GetBufferManager(db)) {
	if (index_constraint_type != IndexConstraintType::NONE) {
		throw NotImplementedException("DuckIR VSS indexes do not support unique or primary key constraints");
	}

	// We only support one ARRAY column
	D_ASSERT(logical_types.size() == 1);
	const auto &embedding_type = logical_types[0];
	D_ASSERT(embedding_type.id() == LogicalTypeId::ARRAY);

	const auto num_dimensions = ArrayType::GetSize(embedding_type);

	// The VSSIndex constructor is called in two scenarios: 1) on CREATE INDEX and 2) when loading a persisted index. In
	// scenario 1, we only have index_creation_options, so we use it. In scenario 2, although the index_creation_options
	// is valid, it only contains what the user explicitly wrote in WITH (...). We prefer to parse the persisted options
	// (persistence_info) since it also holds the drawn seed when omitted from WITH (...).
	const auto index_options =
	    VSSIndexOptions::Parse(persistence_info.IsValid() ? persistence_info.options : index_creation_options);

	auto &db_instance = db.GetDatabase();
	const auto max_cluster_size = VSSSettings::GetMaxClusterSize(db_instance);
	const auto cluster_sketch_check_mode = VSSSettings::GetClusterSketchCheckMode(db_instance);
	enable_cluster_paging = VSSSettings::IsClusterPagingEnabled(db_instance);
	enable_cluster_paging_counters = VSSSettings::AreClusterPagingCountersEnabled(db_instance);

	auto &block_manager = table_io_manager.GetIndexBlockManager();
	allocator = make_uniq<FixedSizeAllocator>(VSSBlockChain::GetSegmentSize(block_manager), block_manager);
	// A persisted index keeps its rotation. Its row groups are loaded once the wrapper exists. If its storage cannot be
	// opened (bind_error), the wrapper gets no pruner.
	VSSDirectory directory;
	unique_ptr<PDX::ADSamplingPruner> pruner;
	std::optional<PDX::SAQModel> saq_model;
	if (persistence_info.IsValid()) {
		persisted_storage_info = CopyStorageInfo(persistence_info);
		try {
			storage_reader =
			    OpenStorage(persistence_info, static_cast<uint32_t>(num_dimensions), directory, pruner, saq_model);
		} catch (std::exception &ex) {
			bind_error = ErrorData(ex);
			pruner.reset();
			saq_model.reset();
		}
	}

	const idx_t row_group_size = table_io_manager.GetRowGroupSize();
	if (index_options.quantization == PDX::Quantization::F32) {
		D_ASSERT(ArrayType::GetChildType(embedding_type).id() == LogicalTypeId::FLOAT);

		vss_wrapper =
		    make_uniq<VSSWrapperF32>(index_options, num_dimensions, max_cluster_size, cluster_sketch_check_mode,
		                             row_group_size, std::move(pruner), std::nullopt, memory_allocator);
	} else if (index_options.quantization == PDX::Quantization::U8) {
		vss_wrapper =
		    make_uniq<VSSWrapperU8>(index_options, num_dimensions, max_cluster_size, cluster_sketch_check_mode,
		                            row_group_size, std::move(pruner), std::nullopt, memory_allocator);
	} else if (index_options.quantization == PDX::Quantization::SAQ) {
		vss_wrapper =
		    make_uniq<VSSWrapperSAQ>(index_options, num_dimensions, max_cluster_size, cluster_sketch_check_mode,
		                             row_group_size, std::move(pruner), std::move(saq_model), memory_allocator);
	} else {
		throw InternalException("Unsupported quantization: %s", index_options.quantization);
	}
	// The pruner, before any row group. A persisted index creates or restores and reserves it as it loads, below.
	if (!persistence_info.IsValid()) {
		vss_wrapper->CreatePruner();
		UpdateReservedMemory(static_cast<int64_t>(vss_wrapper->GetSelfManagedMemorySizeInBytes()));
	}
	enable_cluster_cache_tiers = VSSSettings::AreClusterCacheTiersEnabled(db_instance);
	// An index created in this session pages its row groups from their temporary chains.
	if (enable_cluster_paging && !storage_reader) {
		storage_reader = make_uniq<VSSBlockChainReader>(table_io_manager.GetIndexBlockManager(), allocator->GetInfo());
	}
	if (storage_reader) {
		storage_reader->counters.enabled = enable_cluster_paging_counters;
		storage_reader->enable_cluster_cache_tiers = enable_cluster_cache_tiers;
	}
	if (persistence_info.IsValid() && !bind_error.HasError()) {
		try {
			vss_wrapper->CreatePruner();
			UpdateReservedMemory(static_cast<int64_t>(vss_wrapper->GetSelfManagedMemorySizeInBytes()));
			LoadRowGroups(*storage_reader, directory, enable_cluster_paging);
			persisted_row_end = directory.row_groups.empty() ? 0 : directory.row_groups.back().row_end;
			// If first_reused_row_id is among the persisted options, a row id was reused. The reconcile must rebuild
			// the affected row groups from the table. See SerializeToDisk for more details.
			const auto first_reused = persistence_info.options.find("first_reused_row_id");
			if (first_reused != persistence_info.options.end()) {
				first_reused_row_id = first_reused->second.GetValue<row_t>();
				RemoveRowGroupsOverlapping(first_reused_row_id, NumericLimits<row_t>::Maximum());
			}
			needs_reconciliation = true;
		} catch (std::exception &ex) {
			bind_error = ErrorData(ex);
		}
	}

	function_matcher = MakeFunctionMatcher(*vss_wrapper.get());
}

// Indexes are destroyed before DuckDB's buffer manager (DatabaseInstance::~DatabaseInstance).
VSSIndex::~VSSIndex() {
	UpdateReservedMemory(-static_cast<int64_t>(reserved_memory_bytes.load()));
	buffer_manager.FreeReservedMemory(table_scan_reserved_bytes.load());
}

void VSSIndex::ReserveTableScanMetadata(const idx_t num_rows) {
	const idx_t block_size = table_io_manager.GetBlockManagerForRowData().GetBlockSize();
	const idx_t column_bytes = num_rows * vss_wrapper->GetNumDimensions() * sizeof(float);
	const idx_t bytes = (column_bytes + block_size - 1) / block_size * DUCKDB_TABLE_SCAN_METADATA_BYTES_PER_BLOCK;
	buffer_manager.ReserveMemory(bytes);
	table_scan_reserved_bytes += bytes;
}

void VSSIndex::UpdateReservedMemory(const int64_t delta) {
	if (delta > 0) {
		buffer_manager.ReserveMemory(static_cast<idx_t>(delta));
		reserved_memory_bytes += static_cast<idx_t>(delta);
	} else if (delta < 0) {
		buffer_manager.FreeReservedMemory(static_cast<idx_t>(-delta));
		reserved_memory_bytes -= static_cast<idx_t>(-delta);
	}
}

/******************************************************************
 * Index creation and search methods specific to the parallel implementation
 ******************************************************************/

bool VSSIndex::IsInSyncWithTable(DataTable &table) const {
	return !bind_error.HasError() && !needs_reconciliation && !has_unindexed_rows && !has_staged_deletes &&
	       FindStaleRowGroups(table).empty();
}

unique_ptr<StorageLockKey> VSSIndex::SyncAndLockForSearch(ClientContext &context, DataTable &table) {
	bool in_sync;
	{
		auto _lock = rwlock.GetSharedLock();
		in_sync = IsInSyncWithTable(table);
	}
	if (!in_sync) {
		SyncWithTable(context, table);
	}
	return rwlock.GetSharedLock();
}

idx_t VSSIndex::GetRowGroupSize() const {
	return table_io_manager.GetRowGroupSize();
}

bool VSSIndex::TryGetPhysicalRowGroup(DataTable &table, const row_t row_id, VSSRowGroupBounds &result) const {
	auto row_groups = table.GetRowGroupCollection()->GetRowGroups();
	auto lock = row_groups->Lock();
	idx_t segment_index;
	if (!row_groups->TryGetSegmentIndex(lock, static_cast<idx_t>(row_id), segment_index)) {
		return false;
	}
	auto node = row_groups->GetSegmentByIndex(lock, static_cast<int64_t>(segment_index));
	result = {static_cast<row_t>(node->GetRowStart()), node->GetCount()};
	return true;
}

bool VSSIndex::IsClosedRowGroup(DataTable &table, const VSSRowGroupBounds &row_group) const {
	VSSRowGroupBounds next_row_group;
	return row_group.count >= GetRowGroupSize() ||
	       TryGetPhysicalRowGroup(table, row_group.row_start + static_cast<row_t>(row_group.count), next_row_group);
}

vector<VSSRowGroupBounds> VSSIndex::GetPhysicalRowGroups(DataTable &table) const {
	vector<VSSRowGroupBounds> result;
	auto row_groups = table.GetRowGroupCollection()->GetRowGroups();
	auto lock = row_groups->Lock();
	for (auto node = row_groups->GetRootSegment(lock); node; node = row_groups->GetNextSegment(lock, *node)) {
		result.push_back({static_cast<row_t>(node->GetRowStart()), node->GetCount()});
	}
	return result;
}

idx_t VSSIndex::GetLargestRowGroupCount(DataTable &table) const {
	// At least the attach's row group size, which an open row group can still grow to.
	idx_t largest = GetRowGroupSize();
	for (const auto &row_group : GetPhysicalRowGroups(table)) {
		largest = MaxValue(largest, row_group.count);
	}
	return largest;
}

optional_idx VSSIndex::LookupRowGroup(const row_t row_id) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.LookupRowGroup(row_id); });
}

bool VSSIndex::IsEmptyRowGroup(const idx_t row_group_idx) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.IsEmptyRowGroup(row_group_idx); });
}

VSSRowRange VSSIndex::GetRowGroupRange(const idx_t row_group_idx) const {
	return DispatchWrapper([&](auto &wrapper) {
		const auto &row_group = wrapper.GetRowGroup(row_group_idx);
		return VSSRowRange {row_group.row_start, row_group.row_end};
	});
}

std::optional<std::vector<size_t>> VSSIndex::GetVisibleRowIds(DuckTransaction &transaction, DataTable &table,
                                                              const idx_t row_group_idx,
                                                              const bool has_own_transaction_deletes) const {
	const auto &mirror =
	    DispatchWrapper([&](auto &wrapper) -> const PDXRowGroup & { return wrapper.GetRowGroup(row_group_idx); });
	// Sync applied committed deletes. Only newer inserts in this mirror or the reader's own deletes need filtering.
	if (!has_own_transaction_deletes && transaction.GetSnapshotView().Sees(mirror.max_insert_commit)) {
		return std::nullopt;
	}
	const auto start = static_cast<idx_t>(mirror.row_start);
	const auto count = static_cast<idx_t>(mirror.row_end - mirror.row_start);
	auto groups = table.GetRowGroupCollection()->GetRowGroups();
	auto node = groups->GetSegment(start);
	// A checkpoint can merge row groups. Never apply a selection at the wrong offset.
	if (node->GetRowStart() != start || node->GetCount() < count) {
		throw TransactionException("Row group changed during DuckIR search, retry the query");
	}
	auto &group = node->GetNode();
	const auto visible = group.GetVisibleRowCount(transaction, 0, count);
	if (visible == count) {
		return std::nullopt;
	}
	std::vector<size_t> rows;
	rows.reserve(visible);
	const ScanOptions options(transaction);
	SelectionVector sel(STANDARD_VECTOR_SIZE);
	for (idx_t offset = 0; offset < count; offset += STANDARD_VECTOR_SIZE) {
		const auto size = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - offset);
		const auto selected = group.GetSelVector(options, offset / STANDARD_VECTOR_SIZE, sel, size);
		for (idx_t i = 0; i < selected; i++) {
			rows.push_back(start + offset + (selected == size ? i : sel.get_index(i)));
		}
	}
	return rows;
}

vector<row_t> VSSIndex::GetRowIdsOutsideIndex(DuckTransaction &transaction, DataTable &table,
                                              const idx_t num_own_transaction_rows) const {
	auto &local_storage = transaction.GetLocalStorage();
	auto local_table = local_storage.GetStorage(table);
	const bool has_deleted_own_rows = local_table && local_table->deleted_rows > 0;
	vector<row_t> result;
	for (idx_t i = 0; i < num_own_transaction_rows; i++) {
		const auto row_id = MAX_ROW_ID + static_cast<row_t>(i);
		if (has_deleted_own_rows && !local_storage.CanFetch(table, row_id)) {
			// The transaction inserted this row and deleted it again.
			continue;
		}
		result.push_back(row_id);
	}
	// The top-k heap has 32-bit ids: the row ids of the index, and the last ones for these rows.
	if (table.GetNextRowId() + result.size() > NumericLimits<uint32_t>::Maximum()) {
		throw NotImplementedException("DuckIR VSS cannot search a table with row ids above 4,294,967,295");
	}
	return result;
}

std::unique_ptr<PDX::IPDXIndex> VSSIndex::BuildFlatIndex(ClientContext &context, DataTable &table,
                                                         const row_t *const row_ids, const idx_t count,
                                                         const idx_t first_id) {
	auto &transaction = DuckTransaction::Get(context, db);
	auto sink_state = InitializeIndexSinkState(context, IndexSinkInput({0, count}, count, /*num_threads=*/1));
	const auto end = row_ids[count - 1] + 1;
	if (end - row_ids[0] == static_cast<row_t>(count)) {
		// Consecutive rows: a scan is much faster than a fetch.
		std::vector<idx_t> rows_returned;
		ScanAndSinkRows(table, {{row_ids[0], end}}, *sink_state, rows_returned, /*all_committed=*/false, &transaction);
	} else {
		DataChunk chunk;
		chunk.Initialize(context, GetScanTypes());
		// NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
		const Vector row_ids_v(LogicalType::ROW_TYPE, data_ptr_cast(const_cast<row_t *>(row_ids)), count);
		ColumnFetchState fetch_state;
		table.Fetch(transaction, chunk, GetScanColumnIds(), row_ids_v, count, fetch_state);
		chunk.data[1].Flatten();
		Sink(*sink_state, chunk, SelectionVector(), chunk.size());
	}
	const auto &state = sink_state->Cast<VSSIndexSinkState>();
	// Sink skipped the rows without an indexable embedding.
	std::vector<size_t> ids(state.count);
	for (idx_t i = 0; i < state.count; i++) {
		ids[i] = first_id + static_cast<idx_t>(std::lower_bound(row_ids, row_ids + count, state.row_ids[i]) - row_ids);
	}
	auto result =
	    std::make_unique<PDX::FlatIndex>(MakePDXIndexConfig(/*num_clusters=*/0, nullptr, first_id), GetPruner());
	result->BuildIndex(ids.data(), state.embeddings, state.count);
	return result;
}

void VSSIndex::AppendRows(const idx_t row_group_idx, const row_t *const row_ids, float *const transformed_embeddings,
                          const idx_t count, PDX::ParallelExecutor *const executor) {
	DispatchWrapper([&](auto &wrapper) {
		wrapper.AppendRows(row_group_idx, row_ids, transformed_embeddings, count, storage_reader.get(), buffer_manager,
		                   executor);
	});
}

void VSSIndex::DeleteRow(const row_t row_id) {
	DispatchWrapper([&](auto &wrapper) { wrapper.DeleteRow(row_id); });
}

vector<VSSRowGroupBounds> VSSIndex::FindStaleRowGroups(DataTable &table) const {
	const auto physical_row_groups = GetPhysicalRowGroups(table);
	return DispatchWrapper([&](auto &wrapper) { return wrapper.FindStaleRowGroups(physical_row_groups); });
}

void VSSIndex::RemoveRowGroupsOverlapping(const row_t start, const row_t end) {
	DispatchWrapper([&](auto &wrapper) { wrapper.RemoveRowGroupsOverlapping(start, end); });
}

void VSSIndex::DeleteStaleRowIds(const std::vector<VSSRowRange> &ranges) {
	DispatchWrapper([&](auto &wrapper) {
		for (const auto &range : ranges) {
			wrapper.DeleteStaleRowIds(range.start, range.end);
		}
	});
}

// todo@gropaul: Move to RGPartitionedIndex
// The mirror holds committed rows. Searches apply the reader's snapshot before ranking.
TransactionData VSSIndex::GetCommittedSnapshot(const bool all_committed) const {
	return TransactionData(MAX_TRANSACTION_ID,
	                       all_committed ? VisibilityBound::AllCommitted()
	                                     : VisibilityBound::Through(DuckTransactionManager::Get(db).GetLastCommit()));
}

// todo@gropaul: Move to RGPartitionedIndex
vector<StorageIndex> VSSIndex::GetScanColumnIds() const {
	return {StorageIndex(GetColumnIds()[0]), StorageIndex()};
}

// todo@gropaul: Move to RGPartitionedIndex
vector<LogicalType> VSSIndex::GetScanTypes() const {
	return {logical_types[0], LogicalType::ROW_TYPE};
}

TableRangeScanner::TableRangeScanner(DataTable &table, Allocator &allocator, vector<StorageIndex> column_ids_p,
                                     const vector<LogicalType> &types, const TransactionData &transaction,
                                     const std::vector<VSSRowRange> &row_id_ranges)
    : rows_returned(row_id_ranges.size(), 0), table(table), scan_options(transaction),
      column_ids(std::move(column_ids_p)), row_id_ranges(row_id_ranges) {
	chunk.Initialize(allocator, types);
}

bool TableRangeScanner::Next() {
	const auto &ranges = row_id_ranges;
	while (true) {
		if (!table_scan_state) {
			while (current_ranges.start < ranges.size() && ranges[current_ranges.start].IsEmpty()) {
				current_ranges.start++;
			}
			if (current_ranges.start >= ranges.size()) {
				return false;
			}
			// Ranges less than a vector apart share one scan: the scan of each would read that vector anyway.
			current_ranges.end = current_ranges.start + 1;
			while (current_ranges.end < ranges.size() &&
			       ranges[current_ranges.end].start - ranges[current_ranges.end - 1].end <
			           static_cast<row_t>(STANDARD_VECTOR_SIZE)) {
				current_ranges.end++;
			}
			table_scan_state = make_uniq<TableScanState>();
			table_scan_state->Initialize(column_ids);
			auto rows = table.GetRowGroupCollection().get();
			if (ranges[current_ranges.start].start >= MAX_ROW_ID) {
				// Uncommitted rows are in the transaction's local storage, not in the table.
				auto transaction = scan_options.transaction.transaction;
				rows = &transaction->GetLocalStorage().GetStorage(table)->GetCollection();
			}
			rows->InitializeScanWithOffset(QueryContext(), table_scan_state->table_state, column_ids,
			                               static_cast<idx_t>(ranges[current_ranges.start].start),
			                               static_cast<idx_t>(ranges[current_ranges.end - 1].end));
		}
		chunk.Reset();
		// Deleted rows are gone, NULL values are NULL.
		table_scan_state->table_state.Scan(scan_options, chunk);
		if (chunk.size() == 0) {
			table_scan_state.reset();
			current_ranges.start = current_ranges.end;
			continue;
		}
		// The row ids are the last column. The index flattens the other columns if it needs to.
		auto &row_id_column = chunk.data[chunk.ColumnCount() - 1];
		row_id_column.Flatten();
		const auto scanned_row_ids = FlatVector::GetData<row_t>(row_id_column);
		const idx_t chunk_size = chunk.size();
		// Row ids ascend: a chunk whose first and last row are in the current range needs no selection.
		const auto &range = ranges[current_ranges.start];
		if (range.Contains(scanned_row_ids[0]) && range.Contains(scanned_row_ids[chunk_size - 1])) {
			rows_returned[current_ranges.start] += chunk_size;
			sel.Initialize(nullptr, 0);
			sel_count = chunk_size;
			return true;
		}
		if (!sel.IsSet()) {
			sel.Initialize(STANDARD_VECTOR_SIZE);
		}
		sel_count = 0;
		for (idx_t i = 0; i < chunk_size; i++) {
			// The scan starts at the vector that holds the first range's start, and reads the gaps between ranges.
			while (current_ranges.start + 1 < current_ranges.end &&
			       ranges[current_ranges.start].end <= scanned_row_ids[i]) {
				current_ranges.start++;
			}
			if (!ranges[current_ranges.start].Contains(scanned_row_ids[i])) {
				continue;
			}
			rows_returned[current_ranges.start]++;
			sel.set_index(sel_count++, i);
		}
		if (sel_count > 0) {
			return true;
		}
	}
}

template <bool HAS_SEL>
static idx_t GetOptionalIndex(const SelectionVector &sel, const idx_t idx) {
	return HAS_SEL ? sel.get_index_unsafe(idx) : idx;
}

// todo@gropaul: the NULL part moves to RGPartitionedIndex
// Selects the valid, finite rows of `sel` into indexable_sel, up to max_rows. Throws on a non-finite one if asked.
template <bool HAS_SEL>
static idx_t SelectIndexableRows(VSSIndexSinkState &state, Vector &embedding_column, const row_t *scanned_row_ids,
                                 const idx_t num_dimensions, const SelectionVector &sel, const idx_t count) {
	const auto &validity = FlatVector::Validity(embedding_column);
	const bool cannot_have_null = validity.CannotHaveNull();
	const auto scanned_embeddings = FlatVector::GetData<float>(ArrayVector::GetChild(embedding_column));
	idx_t indexable_count = 0;
	optional_idx first_non_finite;
	for (idx_t sel_idx = 0; sel_idx < count && state.count + indexable_count < state.max_rows; sel_idx++) {
		const idx_t i = GetOptionalIndex<HAS_SEL>(sel, sel_idx);
		if (!cannot_have_null && !validity.RowIsValid(i)) {
			continue;
		}
		if (!IsFiniteEmbedding(scanned_embeddings + i * num_dimensions, num_dimensions)) {
			if (!first_non_finite.IsValid()) {
				first_non_finite = i;
			}
			continue;
		}
		state.indexable_sel.set_index(indexable_count++, i);
	}
	if (first_non_finite.IsValid()) {
		switch (state.input.unindexable_row_action) {
		case UnindexableRowAction::SKIP:
			break;
		case UnindexableRowAction::THROW:
			throw InvalidInputException("DuckIR VSS: the embedding of row %lld has NaN, infinite or too large values, "
			                            "which cannot be indexed",
			                            scanned_row_ids[first_non_finite.GetIndex()]);
		default:
			throw NotImplementedException("DuckIR VSS: unknown UnindexableRowAction");
		}
	}
	return indexable_count;
}

// The `count` rows `sel` selects, one after the other. Rows to rotate stay in the chunk (the scan copied its array
// data) if none were dropped, else they are copied into raw_embeddings. Without a rotation they go into the output.
template <bool HAS_SEL>
static float *GatherEmbeddings(VSSIndexSinkState &state, float *const scanned_embeddings, const SelectionVector &sel,
                               const idx_t count, const idx_t num_dimensions, float *const output_embeddings) {
	if (!HAS_SEL && state.rotate) {
		return scanned_embeddings;
	}
	if (state.rotate && !state.raw_embeddings) {
		state.raw_embeddings = make_uniq_array_uninitialized<float>(STANDARD_VECTOR_SIZE * num_dimensions);
	}
	float *const target = state.rotate ? state.raw_embeddings.get() : output_embeddings;
	for (idx_t i = 0; i < count; i++) {
		memcpy(target + i * num_dimensions, scanned_embeddings + GetOptionalIndex<HAS_SEL>(sel, i) * num_dimensions,
		       num_dimensions * sizeof(float));
	}
	return target;
}

template <bool HAS_SEL>
static void GatherRowIds(const row_t *row_ids, const SelectionVector &sel, const idx_t count, row_t *const target) {
	for (idx_t i = 0; i < count; i++) {
		target[i] = row_ids[GetOptionalIndex<HAS_SEL>(sel, i)];
	}
}

template <bool HAS_SEL>
SinkResultType VSSIndex::SinkInternal(VSSIndexSinkState &state, DataChunk &chunk, const idx_t indexable_count) {
	auto &embeddings_v = chunk.data[0];
	D_ASSERT(embeddings_v.GetVectorType() == VectorType::FLAT_VECTOR);
	const auto num_dimensions = GetNumDimensions();
	const auto scanned_embeddings = FlatVector::GetDataMutable<float>(ArrayVector::GetChildMutable(embeddings_v));
	float *const output_embeddings = state.embeddings + state.count * num_dimensions;
	float *const indexable_embeddings = GatherEmbeddings<HAS_SEL>(state, scanned_embeddings, state.indexable_sel,
	                                                              indexable_count, num_dimensions, output_embeddings);

	const auto &row_ids_v = chunk.data[1];
	D_ASSERT(row_ids_v.GetVectorType() == VectorType::FLAT_VECTOR);
	const auto scanned_row_ids = FlatVector::GetData<row_t>(row_ids_v);
	if (state.row_ids) {
		GatherRowIds<HAS_SEL>(scanned_row_ids, state.indexable_sel, indexable_count, state.row_ids.get() + state.count);
	}
	if (state.rotate) {
		vss_wrapper->PreprocessEmbeddings(indexable_embeddings, output_embeddings, indexable_count,
		                                  state.executor.get());
	} else {
		vss_wrapper->NormalizeEmbeddings(indexable_embeddings, indexable_count);
	}
	state.count += indexable_count;
	// FINISHED only for the SAQ sample, which sets max_rows.
	return state.count < state.max_rows ? SinkResultType::NEED_MORE_INPUT : SinkResultType::FINISHED;
}

SinkResultType VSSIndex::Sink(IndexSinkState &sink_state, DataChunk &chunk, const SelectionVector &sel,
                              const idx_t count) {
	D_ASSERT(chunk.ColumnCount() == 2);
	auto &state = sink_state.Cast<VSSIndexSinkState>();
	const auto num_dimensions = GetNumDimensions();
	auto &embedding_column = chunk.data[0];
	embedding_column.Flatten();
	const auto scanned_row_ids = FlatVector::GetData<row_t>(chunk.data[1]);
	const idx_t indexable_count =
	    sel.IsSet() ? SelectIndexableRows<true>(state, embedding_column, scanned_row_ids, num_dimensions, sel, count)
	                : SelectIndexableRows<false>(state, embedding_column, scanned_row_ids, num_dimensions, sel, count);
	if (indexable_count == 0) {
		return SinkResultType::NEED_MORE_INPUT;
	}
	// Without a scan selection and with every row indexable, the rows are read in place.
	if (sel.IsSet() || indexable_count < count) {
		return SinkInternal<true>(state, chunk, indexable_count);
	}
	return SinkInternal<false>(state, chunk, indexable_count);
}

VSSIndexSinkState::VSSIndexSinkState(ClientContext &context, const IndexSinkInput &input, float *const embeddings,
                                     const bool rotate, const idx_t max_rows)
    : IndexSinkState(input), embeddings(embeddings), rotate(rotate),
      executor(make_uniq<DuckDBParallelExecutor>(context, input.num_threads)), max_rows(max_rows) {
}

// todo@gropaul: Move to RGPartitionedIndex
void VSSIndex::ScanAndSinkRows(DataTable &table, const std::vector<VSSRowRange> &ranges, IndexSinkState &sink_state,
                               std::vector<idx_t> &rows_returned, const bool all_committed,
                               optional_ptr<DuckTransaction> transaction) {
	TableRangeScanner scanner(table, Allocator::Get(db), GetScanColumnIds(), GetScanTypes(),
	                          transaction ? TransactionData(*transaction) : GetCommittedSnapshot(all_committed),
	                          ranges);
	while (scanner.Next()) {
		// A sink can decide to stop, for example, if it only needs a sample of rows.
		const auto sink_result = Sink(sink_state, scanner.chunk, scanner.sel, scanner.sel_count);
		if (sink_result == SinkResultType::FINISHED) {
			break;
		}
	}
	rows_returned = std::move(scanner.rows_returned);
}

idx_t VSSIndex::FetchCommittedRowIds(DataTable &table, const row_t start, const row_t end, row_t *const row_ids) {
	const auto committed = GetCommittedSnapshot();
	const std::vector<VSSRowRange> ranges {{start, end}};
	TableRangeScanner scanner(table, Allocator::Get(db), {StorageIndex()}, {LogicalType::ROW_TYPE}, committed, ranges);
	idx_t count = 0;
	while (scanner.Next()) {
		const auto scanned_row_ids = FlatVector::GetData<row_t>(scanner.chunk.data[0]);
		if (!scanner.sel.IsSet()) {
			memcpy(row_ids + count, scanned_row_ids, scanner.sel_count * sizeof(row_t));
			count += scanner.sel_count;
			continue;
		}
		for (idx_t sel_idx = 0; sel_idx < scanner.sel_count; sel_idx++) {
			row_ids[count++] = scanned_row_ids[scanner.sel.get_index(sel_idx)];
		}
	}
	return count;
}

// One DuckDB row group of row ids at a time
void VSSIndex::ReconcileWithTable(DataTable &table) {
	auto row_ids = make_uniq_array<row_t>(GetLargestRowGroupCount(table));
	const auto stage = [&](const row_t start, const row_t end) {
		StageUnindexedRange(unindexed_row_ranges, {start, end});
	};
	for (const auto &physical : GetPhysicalRowGroups(table)) {
		if (physical.count == 0) {
			continue;
		}
		const row_t end = physical.row_start + static_cast<row_t>(physical.count);
		const idx_t count = FetchCommittedRowIds(table, physical.row_start, end, row_ids.get());
		ReconcileRowGroup(physical.row_start, end, row_ids.get(), count, stage);
	}
}

void VSSIndex::ReconcileRowGroup(const row_t start, const row_t end, const row_t *const row_ids, const idx_t count,
                                 const std::function<void(row_t, row_t)> &stage) {
	DispatchWrapper([&](auto &wrapper) { wrapper.ReconcileRowGroup(start, end, row_ids, count, stage); });
}

void VSSIndex::RebuildStaleRowGroups(ClientContext &context, DataTable &table) {
	for (const auto &stale : FindStaleRowGroups(table)) {
		RemoveRowGroupsOverlapping(stale.row_start, stale.row_start + static_cast<row_t>(stale.count));
		VSSRowGroupBounds bounds;
		if (TryGetPhysicalRowGroup(table, stale.row_start, bounds)) {
			RebuildRowGroup(context, table, bounds);
		}
	}
}

void VSSIndex::RebuildRowGroup(ClientContext &context, DataTable &table, const VSSRowGroupBounds &bounds) {
	const auto num_threads = static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());
	const row_t bounds_end = bounds.row_start + static_cast<row_t>(bounds.count);
	std::vector<idx_t> rows_returned;
	try {
		const IndexSinkInput sink_input(bounds, bounds.count, num_threads);
		auto sink_state = InitializeIndexSinkState(context, sink_input);
		// As of every commit: a DELETE in flight already removed some of these rows from the index. The rows of an
		// INSERT in flight it brings are in the inbox, whose ids the next DeleteStaleRowIds evicts.
		ScanAndSinkRows(table, {{bounds.row_start, bounds_end}}, *sink_state, rows_returned, /*all_committed=*/true);
		BuildRowGroupIndex(*sink_state, table);
	} catch (...) {
		// A failed rebuild leaves no mirror, and its rows staged: the next sync builds them.
		RemoveRowGroupsOverlapping(bounds.row_start, bounds_end);
		StageUnindexedRange(unindexed_row_ranges, {bounds.row_start, bounds_end});
		has_unindexed_rows = true;
		throw;
	}
}

void VSSIndex::SyncWithTable(ClientContext &context, DataTable &table) {
	auto _lock = rwlock.GetExclusiveLock();

	// The index failed to load when DuckDB bound it: the queries that use it raise the error. Rethrowing an INTERNAL
	// (or FATAL) error as it is would make DuckDB invalidate the whole database: every later query, on any table, would
	// fail until a restart. It is rethrown as an IO error instead, so that only the queries on this index fail.
	if (bind_error.HasError()) {
		if (bind_error.Type() == ExceptionType::INTERNAL || bind_error.Type() == ExceptionType::FATAL) {
			throw IOException("%s index %s could not be loaded: %s", GetIndexType(), name, bind_error.RawMessage());
		}
		bind_error.Throw();
	}

	const auto num_threads = static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());

	// Row groups a checkpoint merged or dropped: their mirrors go, and the ones still in the table are rebuilt.
	RebuildStaleRowGroups(context, table);
	std::vector<idx_t> rows_returned;

	// The first query after the first index bind or CREATE INDEX, or after a change the index could not take (a merge
	// that ran out of memory, a failed Insert or Delete). Taken before the reconcile: a request meanwhile stays set.
	if (needs_reconciliation.exchange(false)) {
		try {
			ReconcileWithTable(table);
		} catch (...) {
			needs_reconciliation = true;
			throw;
		}
	}

	// The commits' inbox. The deletes go first: the rebuilds and the reconcile above read the table as of the last
	// published commit, where a row deleted by a commit in flight is still there, and the new row of a reused row id is
	// in the inbox's ranges.
	{
		std::vector<VSSRowRange> committed_ranges;
		std::vector<row_t> committed_deletes;
		{
			const lock_guard<mutex> staging(commit_staging_lock);
			std::swap(committed_ranges, staged_row_ranges);
			std::swap(committed_deletes, staged_deletes);
			has_staged_deletes = false;
		}
		ApplyStagedDeletes(committed_deletes.data(), committed_deletes.size());
		for (const auto &range : committed_ranges) {
			StageUnindexedRange(unindexed_row_ranges, range);
		}
		// New rows at reused ids replace the stale ones a mirror still holds
		DeleteStaleRowIds(unindexed_row_ranges);
	}

	// Unindexed rows, gathered per DuckDB row group: a row group without a mirror is clustered once from all of its
	// rows. Each range is retired on its own because rows of one commit become visible together.
	std::vector<VSSRowRange> still_unindexed;
	idx_t range_idx = 0;
	while (range_idx < unindexed_row_ranges.size()) {
		VSSRowGroupBounds bounds;
		if (!TryGetPhysicalRowGroup(table, unindexed_row_ranges[range_idx].start, bounds)) {
			// The rows are not in the table yet: their commit is still in flight.
			still_unindexed.push_back(unindexed_row_ranges[range_idx++]);
			continue;
		}
		const row_t bounds_end = bounds.row_start + static_cast<row_t>(bounds.count);
		idx_t num_unindexed_rows = 0;
		for (idx_t i = range_idx; i < unindexed_row_ranges.size() && unindexed_row_ranges[i].start < bounds_end; i++) {
			const auto &range = unindexed_row_ranges[i];
			num_unindexed_rows += static_cast<idx_t>(MinValue<row_t>(range.end, bounds_end) - range.start);
		}
		auto row_group_idx = LookupRowGroup(bounds.row_start);
		std::vector<VSSRowRange> row_group_ranges;
		for (idx_t i = range_idx; i < unindexed_row_ranges.size() && unindexed_row_ranges[i].start < bounds_end; i++) {
			row_group_ranges.push_back(
			    {unindexed_row_ranges[i].start, MinValue<row_t>(unindexed_row_ranges[i].end, bounds_end)});
		}
		try {
			const IndexSinkInput sink_input(bounds, num_unindexed_rows, num_threads);
			auto sink_state = InitializeIndexSinkState(context, sink_input);
			// One scan for the row group's ranges, each of them retired on its own
			ScanAndSinkRows(table, row_group_ranges, *sink_state, rows_returned);
			const idx_t count = sink_state->count;
			for (idx_t i = 0; i < row_group_ranges.size(); i++) {
				if (rows_returned[i] == 0) {
					// Not committed yet: a later sync indexes them.
					still_unindexed.push_back(row_group_ranges[i]);
				}
			}
			while (range_idx < unindexed_row_ranges.size() && unindexed_row_ranges[range_idx].start < bounds_end) {
				// A range that continues past this row group goes on in the next one
				if (unindexed_row_ranges[range_idx].end > bounds_end) {
					unindexed_row_ranges[range_idx].start = bounds_end;
					break;
				}
				range_idx++;
			}
			if (count == 0) {
				continue;
			}
			// Every row of this mirror was deleted from our index:
			// we remove the mirror and rebuild it from the new rows
			if (row_group_idx.IsValid() && IsEmptyRowGroup(row_group_idx.GetIndex())) {
				RemoveRowGroupsOverlapping(bounds.row_start, bounds_end);
				row_group_idx = optional_idx();
			}
			// A mirror that cannot perform proper maintenance is rebuilt from the table, the scanned rows included
			if (row_group_idx.IsValid() && GetRowGroupIndex(row_group_idx.GetIndex()).HasCodesAroundLeafCentroids()) {
				RemoveRowGroupsOverlapping(bounds.row_start, bounds_end);
				row_group_idx = optional_idx();
				sink_state.reset();
				RebuildRowGroup(context, table, bounds);
				// The rebuild also indexes rows of commits still in flight, which searches must not see yet.
				// We remove those rows here, and a later sync indexes them once their commit finishes.
				DeleteStaleRowIds(still_unindexed);
				const lock_guard<mutex> staging(commit_staging_lock);
				DeleteStaleRowIds(staged_row_ranges);
				continue;
			}
			// The scanned rows are appended to the mirror if it exists. Otherwise, the scanned rows build a new mirror.
			if (row_group_idx.IsValid()) {
				AppendToRowGroupIndex(*sink_state, row_group_idx.GetIndex());
			} else {
				BuildRowGroupIndex(*sink_state, table);
			}
		} catch (...) {
			// The row group's staged rows stay staged: the next sync appends them again (rows already appended are
			// skipped) or builds them. A failed build leaves no mirror. A merge before the append that ran out of
			// memory can have dropped rows of the mirror: the next sync reconciles them back.
			if (!row_group_idx.IsValid()) {
				RemoveRowGroupsOverlapping(bounds.row_start, bounds_end);
			} else {
				needs_reconciliation = true;
			}
			for (const auto &range : row_group_ranges) {
				StageUnindexedRange(unindexed_row_ranges, range);
			}
			has_unindexed_rows = true;
			throw;
		}
	}
	unindexed_row_ranges = std::move(still_unindexed);
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		has_unindexed_rows = !unindexed_row_ranges.empty() || !staged_row_ranges.empty();
	}

	FinishSync(context, table);

	// After a sync, the self-managed size of the index can differ from the reserved memory. Reserving the difference
	// makes the two equal again. A negative difference frees memory that the index no longer uses.
	const auto self_managed_bytes = static_cast<int64_t>(vss_wrapper->GetSelfManagedMemorySizeInBytes());
	UpdateReservedMemory(self_managed_bytes - static_cast<int64_t>(reserved_memory_bytes.load()));
}

void VSSIndex::FinishSync(ClientContext &context, DataTable &table) {
	const auto is_closed = [&](const row_t row_start) {
		VSSRowGroupBounds row_group;
		return TryGetPhysicalRowGroup(table, row_start, row_group) && IsClosedRowGroup(table, row_group);
	};
	// Sample after reading the rows, while the exclusive search lock still protects the mirrors.
	const auto last_commit = DuckTransactionManager::Get(db).GetLastCommit();
	DispatchWrapper([&](auto &wrapper) { wrapper.FinalizeRowGroups(is_closed, last_commit); });
	if (vss_wrapper->options.quantization == PDX::Quantization::SAQ) {
		ReencodeClosedRowGroups(context, table);
	}
	// Page closed mirrors without append headroom. The open one stays on the heap.
	if (enable_cluster_paging) {
		WriteTemporaryChains();
	}
}

void VSSIndex::ReencodeClosedRowGroups(ClientContext &context, DataTable &table) {
	auto &wrapper = *static_cast<VSSWrapperSAQ *>(vss_wrapper.get());
	const auto num_threads = static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());
	std::vector<idx_t> rows_returned;
	for (idx_t row_group_idx = 0; row_group_idx < wrapper.GetNumRowGroups(); row_group_idx++) {
		const auto &row_group = wrapper.GetRowGroup(row_group_idx);
		VSSRowGroupBounds bounds;
		if (!row_group.needs_reencoding || !TryGetPhysicalRowGroup(table, row_group.row_start, bounds)) {
			continue;
		}
		// After a failed re-encoding, the row group can have reopened or lost all its rows
		if (!row_group.is_closed || !IsClosedRowGroup(table, bounds) || IsEmptyRowGroup(row_group_idx)) {
			continue;
		}
		try {
			const IndexSinkInput sink_input(bounds, bounds.count, num_threads);
			auto sink_state = InitializeIndexSinkState(context, sink_input);
			ScanAndSinkRows(table, {{bounds.row_start, bounds.row_start + static_cast<row_t>(bounds.count)}},
			                *sink_state, rows_returned, /*all_committed=*/true);
			const auto &state = sink_state->Cast<VSSIndexSinkState>();
			// A commit changed the rows during this sync, so the next one tries again
			if (state.count != row_group.index->GetNumEmbeddings()) {
				continue;
			}
			wrapper.ReencodeRowGroupAroundLeafCentroids(row_group_idx, state.row_ids.get(), state.embeddings,
			                                            state.count, storage_reader.get(), buffer_manager,
			                                            state.executor.get());
		} catch (std::exception &) {
			// The index stays correct, and the next sync tries again (e.g., out of memory)
		}
	}
}

unique_ptr<IndexSinkState> VSSIndex::InitializeIndexSinkState(ClientContext &context,
                                                              const IndexSinkInput &sink_input) {
	D_ASSERT(sink_input.num_rows <= sink_input.row_group.count);
	// One DuckDB row group of transformed embeddings at a time, in a DuckDB buffer of the rows fetched.
	const auto num_dimensions = GetNumDimensions();
	auto embeddings_buffer =
	    buffer_manager.Allocate(MemoryTag::EXTENSION, sink_input.num_rows * num_dimensions * sizeof(float),
	                            /*can_destroy=*/false);
	auto state = make_uniq<VSSIndexSinkState>(
	    context, sink_input, reinterpret_cast<float *>(embeddings_buffer.GetDataMutable()), /*rotate=*/true);
	state->embeddings_buffer = std::move(embeddings_buffer);
	state->row_ids = make_uniq_array_uninitialized<row_t>(sink_input.num_rows);
	return std::move(state);
}

void VSSIndex::BuildRowGroupIndex(IndexSinkState &sink_state, DataTable &table) {
	const auto &state = sink_state.Cast<VSSIndexSinkState>();
	if (state.count == 0) {
		return;
	}
	const auto &input = state.input;
	SetUpIndexForRowGroup(state.row_ids.get(), state.embeddings, state.count, input.row_group.row_start,
	                      input.row_group.count, IsClosedRowGroup(table, input.row_group), state.executor.get());
}

void VSSIndex::AppendToRowGroupIndex(IndexSinkState &sink_state, const idx_t row_group_idx) {
	const auto &state = sink_state.Cast<VSSIndexSinkState>();
	if (state.count == 0) {
		return;
	}
	AppendRows(row_group_idx, state.row_ids.get(), state.embeddings, state.count, state.executor.get());
}

void VSSIndex::FitSAQModelForCreate(ClientContext &context, DataTable &table) {
	// No row group can reach MIN_EMBEDDINGS_FOR_CLUSTERING rows: they are all Flat, and the first sync that clusters
	// one fits.
	if (!vss_wrapper->NeedsSAQFit() || table.GetTotalRows() < VSSWrapperSAQ::MIN_EMBEDDINGS_FOR_CLUSTERING) {
		return;
	}
	// The first non-NULL rows of every row group, SAQ_FIT_SAMPLE_SIZE in all.
	const auto physical_row_groups = GetPhysicalRowGroups(table);
	const idx_t rows_per_row_group =
	    (PDX::SAQ_FIT_SAMPLE_SIZE + physical_row_groups.size() - 1) / physical_row_groups.size();
	idx_t max_sampled = 0;
	for (const auto &row_group : physical_row_groups) {
		max_sampled += MinValue<idx_t>(row_group.count, rows_per_row_group);
	}
	const auto num_dimensions = GetNumDimensions();
	auto sample = skmeans::AllocateBuffer<float>(memory_allocator, max_sampled * num_dimensions);
	DuckDBParallelExecutor executor(context,
	                                static_cast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads()));
	idx_t num_sampled = 0;
	std::vector<idx_t> rows_returned;
	for (const auto &row_group : physical_row_groups) {
		const row_t end = row_group.row_start + static_cast<row_t>(row_group.count);
		const IndexSinkInput sink_input(row_group, MinValue<idx_t>(row_group.count, rows_per_row_group),
		                                executor.NumWorkers());
		// The identity rotation of an index not fitted yet leaves the rows as they are.
		VSSIndexSinkState sink_state(context, sink_input, sample.get() + num_sampled * num_dimensions,
		                             /*rotate=*/false, sink_input.num_rows);
		ScanAndSinkRows(table, {{row_group.row_start, end}}, sink_state, rows_returned);
		num_sampled += sink_state.count;
	}
	if (num_sampled == 0) {
		return;
	}
	DispatchWrapper([&](auto &wrapper) { wrapper.FitSAQIfNeeded(sample.get(), num_sampled, &executor); });
}

// Called by CREATE INDEX's threads in parallel: each reserves the self-managed memory its row group grew by. PDX's
// buffers are charged as it allocates them.
void VSSIndex::SetUpIndexForRowGroup(const row_t *const row_ids, float *const vectors, const idx_t num_vectors,
                                     const row_t row_start, const idx_t count, const bool is_closed,
                                     PDX::ParallelExecutor *const executor) {
	// Without paging, the row groups stay in memory.
	const auto reader = enable_cluster_paging ? storage_reader.get() : nullptr;
	const int64_t self_managed_growth_bytes = DispatchWrapper([&](auto &wrapper) {
		return wrapper.SetUpIndexForRowGroup(row_ids, vectors, num_vectors, row_start, count, is_closed, executor,
		                                     reader, buffer_manager);
	});
	UpdateReservedMemory(self_managed_growth_bytes);
}

uint64_t VSSIndex::EstimateBuildPeakBytes(const idx_t num_embeddings) const {
	return DispatchWrapper([&](auto &wrapper) { return wrapper.EstimateBuildPeakBytes(num_embeddings); });
}

unique_ptr<PDX::ClusterSketchQueryTable>
VSSIndex::CreateSketchQueryTable(const float *const preprocessed_query_embedding) const {
	const auto check_mode = vss_wrapper->GetClusterSketchCheckMode();
	// Without paging every cluster is in memory, so WHEN_CLUSTER_NOT_CACHED never checks
	if (!vss_wrapper->options.enable_cluster_sketches || check_mode == PDX::ClusterSketchCheck::NEVER ||
	    (check_mode == PDX::ClusterSketchCheck::WHEN_CLUSTER_NOT_CACHED && !enable_cluster_paging)) {
		return nullptr;
	}
	return DispatchWrapper([&](auto &wrapper) { return wrapper.CreateSketchQueryTable(preprocessed_query_embedding); });
}

/******************************************************************
 * Index maintenance
 ******************************************************************/

ErrorData VSSIndex::Append(IndexLock &lock, DataChunk &entries, Vector &row_ids) {
	// Only the row ids are needed, so the index expressions are not evaluated.
	return Insert(lock, entries, row_ids);
}

// Called by DuckDB at commit with the final row ids, before the rows enter the table's row groups. Which row group
// they land in is not knowable here, so only the ids are recorded; SyncWithTable indexes them once the table knows.
ErrorData VSSIndex::Insert(IndexLock &lock, DataChunk &data, Vector &row_ids) {
	// A commit never waits for a search
	const lock_guard<mutex> staging(commit_staging_lock);

	const idx_t count = data.size();
	if (count == 0) {
		return ErrorData();
	}
	try {
		row_ids.Flatten();
		const auto row_id_data = FlatVector::GetData<row_t>(row_ids);
		const auto stage = [&](const VSSRowRange &staged) {
			StageUnindexedRange(staged_row_ranges, staged);
			// Appends land past the persisted row groups: a row id below persisted_row_end was reused.
			if (staged.start < persisted_row_end) {
				first_reused_row_id = MinValue(first_reused_row_id, staged.start);
			}
		};
		// Determine consecutive ranges of row ids.
		// For example: `1, 2, 3, 5, 6 --> [1, 3] + [5, 6]`
		VSSRowRange range {row_id_data[0], row_id_data[0] + 1};
		for (idx_t i = 1; i < count; i++) {
			if (row_id_data[i] == range.end) {
				range.end++;
				continue;
			}
			stage(range);
			range = {row_id_data[i], row_id_data[i] + 1};
		}
		stage(range);
		has_unindexed_rows = true;
	} catch (...) {
		// DuckDB turns an exception here into a fatal error: the next sync reconciles with the table instead
		RequireReconciliation();
	}
	return ErrorData();
}

// Called by DuckDB at commit. Row ids that are not in the index (never indexed, or reverted before they were) are
// skipped.
void VSSIndex::Delete(IndexLock &lock, DataChunk &entries, Vector &row_ids) {
	// A commit never waits for a search. Before the first sync after a load or CREATE INDEX, deletes wait for it too:
	// its reconcile reads the table as of the last published commit, where the rows of this commit are still there.
	auto search_lock = rwlock.TryGetExclusiveLock();
	if (search_lock && needs_reconciliation) {
		search_lock.reset();
	}
	const lock_guard<mutex> staging(commit_staging_lock);

	try {
		const idx_t count = entries.size();
		row_ids.Flatten();
		const auto row_id_data = FlatVector::GetData<row_t>(row_ids);
		RemoveUnindexedRows(staged_row_ranges, row_id_data, count);
		staged_deletes.insert(staged_deletes.end(), row_id_data, row_id_data + count);
		if (!search_lock) {
			has_staged_deletes = true;
			return;
		}
		// Holding the lock: this commit's deletes, and those staged meanwhile.
		ApplyStagedDeletes(staged_deletes.data(), staged_deletes.size());
		staged_deletes.clear();
		has_staged_deletes = false;
		has_unindexed_rows = !unindexed_row_ranges.empty() || !staged_row_ranges.empty();
	} catch (...) {
		// DuckDB turns an exception here into a fatal error: the staged deletes wait for the next sync, which also
		// reconciles with the table
		has_staged_deletes = !staged_deletes.empty();
		RequireReconciliation();
	}
}

void VSSIndex::StageUnindexedRange(std::vector<VSSRowRange> &ranges, const VSSRowRange range) {
	// The first staged range that starts after this one.
	auto it = std::upper_bound(ranges.begin(), ranges.end(), range.start,
	                           [](row_t start, const VSSRowRange &staged) { return start < staged.start; });
	if (it != ranges.begin() && std::prev(it)->end > range.start) {
		--it;
		it->end = MaxValue<row_t>(it->end, range.end);
	} else {
		it = ranges.insert(it, range);
	}
	// Absorb the following ranges this one now overlaps.
	auto next = std::next(it);
	while (next != ranges.end() && next->start < it->end) {
		it->end = MaxValue<row_t>(it->end, next->end);
		next = ranges.erase(next);
	}
}

// Deleted rows that were never indexed have nothing left to index: take them out of their staged ranges. Only the
// ranges between the smallest and the largest row id are rebuilt, and spliced back at once.
void VSSIndex::RemoveUnindexedRows(std::vector<VSSRowRange> &ranges, const row_t *const row_ids, const idx_t count) {
	if (ranges.empty() || count == 0) {
		return;
	}
	std::vector<row_t> sorted_ids(row_ids, row_ids + count);
	std::sort(sorted_ids.begin(), sorted_ids.end());
	// The first range that ends after the smallest row id, and the first that starts after the largest one.
	const auto first = std::upper_bound(ranges.begin(), ranges.end(), sorted_ids.front(),
	                                    [](row_t id, const VSSRowRange &range) { return id < range.end; });
	const auto last = std::upper_bound(first, ranges.end(), sorted_ids.back(),
	                                   [](row_t id, const VSSRowRange &range) { return id < range.start; });
	if (first == last) {
		return;
	}
	std::vector<VSSRowRange> rebuilt;
	auto id = sorted_ids.begin();
	for (auto it = first; it != last; ++it) {
		row_t start = it->start;
		for (; id != sorted_ids.end() && *id < it->end; ++id) {
			// Row ids in the gap before the range, or repeated, are skipped
			if (*id < start) {
				continue;
			}
			if (*id > start) {
				rebuilt.push_back({start, *id});
			}
			start = *id + 1;
		}
		if (start < it->end) {
			rebuilt.push_back({start, it->end});
		}
	}
	const auto position = ranges.erase(first, last);
	ranges.insert(position, rebuilt.begin(), rebuilt.end());
}

void VSSIndex::ApplyStagedDeletes(const row_t *const row_ids, const idx_t count) {
	for (idx_t i = 0; i < count; i++) {
		// PDX Delete is idempotent: if the row was never indexed, it is a no-op
		DeleteRow(row_ids[i]);
	}
	RemoveUnindexedRows(unindexed_row_ranges, row_ids, count);
}

// Called by DROP INDEX.
// Dropping the allocator's buffers marks their blocks modified; DuckDB frees them at the next checkpoint.
void VSSIndex::ResetStorage(IndexLock &lock) {
	// DuckDB destroys the index next (it rebuilds only ART indexes in place): first, the queries searching it finish.
	{
		std::unique_lock<std::mutex> pins(search_pins_lock);
		is_retired = true;
		search_pins_released.wait(pins, [&] { return search_pins == 0; });
	}
	auto _lock = rwlock.GetExclusiveLock();

	allocator->Reset();
	directory_chain = VSSBlockChain();
	rotation_chain = VSSBlockChain();
	saq_model_chain = VSSBlockChain();
	ResetPersistedChains();
}

bool VSSIndex::MergeIndexes(IndexLock &state, BoundIndex &other_index) {
	throw NotImplementedException("VSSIndex::MergeIndexes() not implemented");
}

void VSSIndex::Vacuum(IndexLock &state) {
}

void VSSIndex::Verify(IndexLock &state) {
	throw NotImplementedException("VSSIndex::Verify() not implemented");
}

string VSSIndex::ToString(IndexLock &state, bool display_ascii) {
	throw NotImplementedException("VSSIndex::ToString() not implemented");
}

void VSSIndex::VerifyAllocations(IndexLock &state) {
	throw NotImplementedException("VSSIndex::VerifyAllocations() not implemented");
}

// Called in debug builds: at most one empty buffer.
void VSSIndex::VerifyBuffers(IndexLock &state) {
	allocator->VerifyBuffers();
}

idx_t VSSIndex::GetInMemorySize(IndexLock &state) const {
	auto _lock = rwlock.GetSharedLock();

	// The allocator only holds the buffers that were not written to disk yet.
	return vss_wrapper->GetInMemorySizeInBytes() + allocator->GetInMemorySize();
}

unique_ptr<VSSIndexStats> VSSIndex::GetStats(const ClientContext &context) const {
	// A concurrent sync changes the mirrors under the search lock. A query that searches this index holds it already:
	// taking it again would wait for any writer queued behind the query.
	unique_ptr<StorageLockKey> search_lock;
	if (!HasSearchGuard(context, *this)) {
		search_lock = rwlock.GetSharedLock();
	}
	auto result = make_uniq<VSSIndexStats>();

	// Make sure to sync any changes made here to `vss_index_info_function.cpp`.
	const auto &options = vss_wrapper->options;
	result->metric = options.DistanceMetricToString();
	result->quantization = options.QuantizationToString();
	result->num_dimensions = static_cast<int64_t>(GetNumDimensions());
	result->n_probe = options.n_probe;
	result->seed = options.seed;
	result->is_normalized = IsNormalized();
	result->enable_cluster_sketches = options.enable_cluster_sketches;
	result->approximate_lower_bound_memory_usage_bytes = static_cast<int64_t>(vss_wrapper->GetInMemorySizeInBytes());
	result->table_scan_reserved_bytes = static_cast<int64_t>(table_scan_reserved_bytes.load());
	if (storage_reader) {
		const auto &counters = storage_reader->counters;
		result->cluster_acquires = static_cast<int64_t>(counters.cluster_acquires.load());
		result->cluster_cache_misses = static_cast<int64_t>(counters.cluster_cache_misses.load());
		result->cluster_bytes_fetched = static_cast<int64_t>(counters.cluster_bytes_fetched.load());
		result->cluster_sketch_acquires = static_cast<int64_t>(counters.cluster_sketch_acquires.load());
		result->cluster_sketch_cache_misses = static_cast<int64_t>(counters.cluster_sketch_cache_misses.load());
		result->cluster_sketch_bytes_fetched = static_cast<int64_t>(counters.cluster_sketch_bytes_fetched.load());
		result->blocks_read = static_cast<int64_t>(counters.blocks_read.load());
	}
	result->leaf_coded_row_groups = 0;
	for (idx_t row_group_idx = 0; row_group_idx < GetNumRowGroups(); row_group_idx++) {
		if (GetRowGroupIndex(row_group_idx).HasCodesAroundLeafCentroids()) {
			result->leaf_coded_row_groups++;
		}
	}

	return result;
}

VSSIndexPlanInfo VSSIndex::GetPlanInfo(const idx_t oid) const {
	auto _lock = rwlock.GetSharedLock();
	VSSIndexPlanInfo info;
	info.oid = oid;
	info.name = GetIndexName().GetIdentifierName();
	info.num_dimensions = GetNumDimensions();
	info.total_num_clusters = GetTotalNumClusters();
	info.num_row_groups = GetNumRowGroups();
	return info;
}

/******************************************************************
 * Index persistence
 ******************************************************************/

unique_ptr<VSSBlockChainReader> VSSIndex::OpenStorage(const IndexStorageInfo &info, const uint32_t num_dimensions,
                                                      VSSDirectory &directory,
                                                      unique_ptr<PDX::ADSamplingPruner> &pruner,
                                                      std::optional<PDX::SAQModel> &saq_model) {
	const auto version = info.options.find("storage_version");
	if (version == info.options.end() || version->second.GetValue<uint32_t>() != VSS_STORAGE_VERSION) {
		throw SerializationException(
		    "The persisted DuckIR VSS index %s cannot be loaded. The persisted index's storage format version (%s) is "
		    "incompatible with the storage version (%u) supported by this version of the DuckIR extension. Indexes are "
		    "currently not backward compatible. Delete the index (DROP INDEX) and recreate it.",
		    name, (version == info.options.end() ? "unknown" : to_string(version->second.GetValue<uint32_t>())),
		    VSS_STORAGE_VERSION);
	}
	const auto &allocator_info = info.allocator_infos[0];
	if (allocator_info.segment_size != allocator->GetSegmentSize()) {
		throw SerializationException("The DuckIR VSS index \"%s\" has segments of %llu bytes instead of %llu", name,
		                             allocator_info.segment_size, allocator->GetSegmentSize());
	}
	// Registers the persisted blocks without reading them: the next checkpoints keep or free them.
	allocator->Init(allocator_info);

	auto reader = make_uniq<VSSBlockChainReader>(table_io_manager.GetIndexBlockManager(), allocator_info);
	// Only DuckDB's WAL replay of a READ_ONLY database sets transient_block_handles (ReplayIndexData), and the only
	// index data this index writes to the WAL is the empty directory of SerializeToWAL (CREATE INDEX). Those buffers
	// have no block to read: there is nothing to load, and the first sync builds the index from the table.
	if (allocator_info.transient_block_handles) {
		directory.num_dimensions = num_dimensions;
		return reader;
	}
	VSSChainInputStream in(*reader);
	VSSBlockChain root;
	root.head.Set(info.root);
	root.num_bytes = info.options.at("directory_bytes").GetValue<idx_t>();
	reader->Open(root);
	directory = VSSDirectory::Read(in);
	directory_chain = reader->Finish();
	if (directory.num_dimensions != num_dimensions) {
		throw SerializationException("The DuckIR VSS index \"%s\" was persisted with %u dimensions instead of %u. DROP "
		                             "INDEX and create it again.",
		                             name, directory.num_dimensions, num_dimensions);
	}
	// If a row group exists without a rotator, we need to throw an error.
	if (directory.rotation.num_bytes == 0 && !directory.row_groups.empty()) {
		throw SerializationException(
		    "The DuckIR VSS index \"%s\" has row groups but no rotation. DROP INDEX and create it again.", name);
	}
	PrefetchResidentData(*reader, directory);
	reader->counters.enabled = enable_cluster_paging_counters;
	// A directory written to the WAL has no rotation.
	if (directory.rotation.num_bytes > 0) {
		reader->Open(directory.rotation);
		PDX::StreamReader rotation_reader {in};
		pruner = unique_ptr<PDX::ADSamplingPruner>(PDX::ReadRotation(rotation_reader, memory_allocator).release());
		rotation_chain = reader->Finish();
		if (pruner->num_dimensions != num_dimensions) {
			throw SerializationException("The DuckIR VSS index \"%s\" has a rotation of %u dimensions instead of %u. "
			                             "DROP INDEX and create it again.",
			                             name, pruner->num_dimensions, num_dimensions);
		}
	}
	if (directory.saq_model.num_bytes > 0) {
		reader->Open(directory.saq_model);
		PDX::StreamReader saq_model_reader {in};
		saq_model.emplace();
		saq_model->Load(saq_model_reader);
		saq_model_chain = reader->Finish();
	}
	return reader;
}

// Runs one of the buffer manager's prefetch tasks on a TaskExecutor.
class VSSPrefetchTask : public BaseExecutorTask {
public:
	VSSPrefetchTask(TaskExecutor &executor, unique_ptr<AsyncTask> task_p)
	    : BaseExecutorTask(executor), task(std::move(task_p)) {
	}
	void ExecuteTask() override {
		task->Execute();
	}

private:
	unique_ptr<AsyncTask> task;
};

// DuckDB reads each run of adjacent blocks at once and skips what does not fit in memory, which the load then reads.
void VSSIndex::PrefetchResidentData(VSSBlockChainReader &reader, const VSSDirectory &directory) {
	if (!enable_cluster_paging || !table_io_manager.GetIndexBlockManager().Prefetch()) {
		return;
	}
	vector<shared_ptr<BlockHandle>> handles;
	unordered_set<block_id_t> seen;
	reader.GetBlockHandles(directory.rotation, directory.rotation.num_bytes, handles, seen);
	reader.GetBlockHandles(directory.saq_model, directory.saq_model.num_bytes, handles, seen);
	for (const auto &entry : directory.row_groups) {
		reader.GetBlockHandles(entry.chain, entry.resident_bytes, handles, seen);
	}
	TaskExecutor executor(TaskScheduler::GetScheduler(db.GetDatabase()), TaskSchedulerType::ASYNC);
	for (auto &task : buffer_manager.CreatePrefetchTasks(QueryContext(), handles)) {
		executor.ScheduleTask(make_uniq<VSSPrefetchTask>(executor, std::move(task)));
	}
	executor.WorkOnTasks();
}

// Reserves each row group's self-managed memory as it loads, so DuckDB evicts other data while the index grows. PDX's
// buffers are charged as it allocates them.
void VSSIndex::LoadRowGroups(VSSBlockChainReader &reader, const VSSDirectory &directory, const bool page_clusters) {
	for (const auto &entry : directory.row_groups) {
		const uint64_t self_managed_bytes = DispatchWrapper(
		    [&](auto &wrapper) { return wrapper.LoadRowGroup(reader, entry, buffer_manager, page_clusters); });
		UpdateReservedMemory(static_cast<int64_t>(self_managed_bytes));
	}
}

// IndexStorageInfo cannot be copied. A checkpointed index's info has no WAL buffers.
IndexStorageInfo VSSIndex::CopyStorageInfo(const IndexStorageInfo &info) {
	IndexStorageInfo copy(info.name);
	copy.root = info.root;
	copy.options = info.options;
	copy.allocator_infos = info.allocator_infos;
	copy.root_block_ptr = info.root_block_ptr;
	return copy;
}

void VSSIndex::PersistDirtyRowGroups(const std::function<void(idx_t persisted_bytes)> &write_partial_blocks) {
	const bool merge_ran_out_of_memory = DispatchWrapper([&](auto &wrapper) {
		return wrapper.PersistDirtyRowGroups(*allocator, write_partial_blocks, storage_reader.get(), buffer_manager,
		                                     enable_cluster_paging);
	});
	if (merge_ran_out_of_memory) {
		needs_reconciliation = true;
	}
}

void VSSIndex::WriteTemporaryChains() {
	DispatchWrapper([&](auto &wrapper) { wrapper.WriteTemporaryChains(*storage_reader, buffer_manager); });
}

void VSSIndex::AddRowGroupEntries(VSSDirectory &directory) const {
	DispatchWrapper([&](auto &wrapper) { wrapper.AddRowGroupEntries(directory); });
}

void VSSIndex::ResetPersistedChains() {
	DispatchWrapper([&](auto &wrapper) { wrapper.ResetPersistedChains(); });
}

// Like ART::WritePartialBlocks. Flushing every time keeps a later New() from landing in a buffer whose block is not on
// disk yet. Empty buffers go first: DuckDB asserts that the buffers it serializes are not empty.
void VSSIndex::WritePartialBlocks(QueryContext context) {
	allocator->RemoveEmptyBuffers();
	PartialBlockManager partial_block_manager(context, table_io_manager.GetIndexBlockManager(),
	                                          PartialBlockType::FULL_CHECKPOINT);
	allocator->SerializeBuffers(partial_block_manager);
	partial_block_manager.FlushPartialBlocks();
}

void VSSIndex::WriteDirectory(const VSSDirectory &directory) {
	directory_chain.Free(*allocator);
	VSSBlockChainWriter writer(*allocator);
	VSSChainOutputStream out(writer);
	directory.Write(out);
	directory_chain = writer.Finish();
}

IndexStorageInfo VSSIndex::MakeStorageInfo() const {
	IndexStorageInfo info(name);
	info.root = directory_chain.head.Get();
	info.options.emplace("storage_version", Value::UINTEGER(VSS_STORAGE_VERSION));
	info.options.emplace("directory_bytes", Value::UBIGINT(directory_chain.num_bytes));
	vss_wrapper->options.AddIndexOptionsToStorageInfo(info);
	info.allocator_infos.push_back(allocator->GetInfo());
	return info;
}

// Called at every checkpoint, also when nothing changed: only the dirty row groups and the directory are rewritten.
IndexStorageInfo VSSIndex::SerializeToDisk(QueryContext context,
                                           const case_insensitive_map_t<Value> &serialization_options) {
	// Not loaded: the index stays as persisted.
	if (bind_error.HasError()) {
		return CopyStorageInfo(persisted_storage_info);
	}
	// DuckDB holds its checkpoint locks here, which a running search can wait for: a busy index keeps its persisted
	// directory and chains.
	auto _lock = rwlock.TryGetExclusiveLock();
	if (!_lock) {
		// Never checkpointed: it persists the empty directory it wrote to the WAL.
		if (rotation_chain.segments.empty()) {
			VSSDirectory directory;
			directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
			WriteDirectory(directory);
		}
		WritePartialBlocks(context);
		auto info = MakeStorageInfo();
		const lock_guard<mutex> staging(commit_staging_lock);
		// The persisted chains still hold rows DuckDB dropped before reusing their ids: the next load drops those row
		// groups.
		if (first_reused_row_id < persisted_row_end) {
			info.options.emplace("first_reused_row_id", Value::BIGINT(first_reused_row_id));
		}
		return info;
	}
	// Reused ids no sync has seen yet: the inbox does not survive a restart, but the stale rows must not be persisted
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		DeleteStaleRowIds(staged_row_ranges);
	}
	idx_t bytes_written_since_sync = 0;
	PersistDirtyRowGroups([&](const idx_t persisted_bytes) {
		WritePartialBlocks(context);
		bytes_written_since_sync += persisted_bytes;
		if (bytes_written_since_sync >= MAX_UNSYNCED_CHECKPOINT_BYTES) {
			table_io_manager.GetIndexBlockManager().FileSync();
			bytes_written_since_sync = 0;
		}
	});
	// A SAQ model that is not persisted yet comes from a fit since the last checkpoint, whose rotation replaced the
	// persisted one: both are written.
	const auto saq_model = vss_wrapper->GetSAQModel();
	const bool write_saq_model = saq_model && saq_model_chain.segments.empty();
	if (write_saq_model) {
		rotation_chain.Free(*allocator);
	}
	// Written once, and again after a SAQ fit.
	if (rotation_chain.segments.empty()) {
		VSSBlockChainWriter writer(*allocator);
		VSSChainOutputStream out(writer);
		PDX::WriteRotation(out, GetPruner());
		rotation_chain = writer.Finish();
	}
	if (write_saq_model) {
		VSSBlockChainWriter writer(*allocator);
		VSSChainOutputStream out(writer);
		saq_model->Save(out);
		saq_model_chain = writer.Finish();
	}

	VSSDirectory directory;
	directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
	directory.rotation = rotation_chain;
	directory.saq_model = saq_model_chain;
	AddRowGroupEntries(directory);
	WriteDirectory(directory);
	WritePartialBlocks(context);
	// The checkpoint can have moved live segments to other blocks.
	if (storage_reader) {
		storage_reader->UpdateBlockPointers(allocator->GetInfo());
	}
	// The rewritten row groups were paged again: free what they no longer use. Reserving more could throw, which a
	// checkpoint must not: the next sync reserves any growth.
	const auto self_managed_bytes = static_cast<int64_t>(vss_wrapper->GetSelfManagedMemorySizeInBytes());
	const auto reserved = static_cast<int64_t>(reserved_memory_bytes.load());
	if (self_managed_bytes < reserved) {
		UpdateReservedMemory(self_managed_bytes - reserved);
	}
	// The chains just persisted hold no row whose id was reused.
	{
		const lock_guard<mutex> staging(commit_staging_lock);
		persisted_row_end = directory.row_groups.empty() ? 0 : directory.row_groups.back().row_end;
		first_reused_row_id = NumericLimits<row_t>::Maximum();
	}
	return MakeStorageInfo();
}

// Called when CREATE INDEX commits. The WAL only gets an empty directory and the options: if the process stops before
// the next checkpoint, replay binds an empty index and its first sync indexes the table. Logging the whole index would
// keep it in memory twice until that checkpoint (2x the index size).
IndexStorageInfo VSSIndex::SerializeToWAL(const case_insensitive_map_t<Value> &serialization_options) {
	auto _lock = rwlock.GetExclusiveLock();

	VSSDirectory directory;
	directory.num_dimensions = static_cast<uint32_t>(GetNumDimensions());
	WriteDirectory(directory);
	// Sets the buffers' allocation sizes, which GetInfo reads.
	auto buffers = allocator->InitSerializationToWAL();
	auto info = MakeStorageInfo();
	info.buffers.push_back(std::move(buffers));
	return info;
}

/******************************************************************
 * Misc.
 ******************************************************************/

bool VSSIndex::TryMatchDistanceFunction(const unique_ptr<Expression> &expr,
                                        vector<reference<Expression>> &bindings) const {
	return function_matcher->Match(*expr, bindings);
}

static void TryBindIndexExpressionInternal(Expression &expr, TableIndex table_idx,
                                           const vector<column_t> &index_columns,
                                           const vector<ColumnIndex> &table_columns, bool &success, bool &found) {
	if (expr.GetExpressionType() == ExpressionType::BOUND_COLUMN_REF) {
		found = true;
		auto &ref = expr.Cast<BoundColumnRefExpression>();

		// Rewrite the column reference to fit in the current set of bound column ids
		ref.BindingMutable().table_index = table_idx;

		const auto referenced_column = index_columns[ref.Binding().column_index];
		for (idx_t i = 0; i < table_columns.size(); i++) {
			if (table_columns[i].GetPrimaryIndex() == referenced_column) {
				ref.BindingMutable().column_index = ProjectionIndex(i);
				return;
			}
		}
		success = false;
	}

	ExpressionIterator::EnumerateChildren(expr, [&](Expression &child) {
		TryBindIndexExpressionInternal(child, table_idx, index_columns, table_columns, success, found);
	});
}

bool VSSIndex::TryBindIndexExpression(LogicalGet &get, unique_ptr<Expression> &result) const {
	auto expr_ptr = unbound_expressions.back()->Copy();

	auto &expr = *expr_ptr;
	auto &index_columns = GetColumnIds();
	auto &table_columns = get.GetColumnIds();

	auto success = true;
	auto found = false;

	TryBindIndexExpressionInternal(expr, get.table_index, index_columns, table_columns, success, found);

	if (success && found) {
		result = std::move(expr_ptr);
		return true;
	}
	return false;
}

idx_t VSSIndex::GetEffectiveNProbe(const ClientContext &context) const {
	const auto n_probe_override = VSSSettings::TryGetNProbe(context);
	const auto n_probe =
	    n_probe_override.IsValid() ? n_probe_override.GetIndex() : static_cast<idx_t>(vss_wrapper->options.n_probe);
	const auto max_num_clusters = GetMaxNumClusters();
	return n_probe == 0 ? max_num_clusters : MinValue<idx_t>(n_probe, max_num_clusters);
}

unique_ptr<ExpressionMatcher> VSSIndex::MakeFunctionMatcher(const VSSWrapper &vss_wrapper) {
	identifier_set_t distance_functions;

	switch (vss_wrapper.options.metric) {
	case PDX::DistanceMetric::L2SQ:
		distance_functions = {"array_distance", "<->"};
		break;
	case PDX::DistanceMetric::COSINE:
		distance_functions = {"array_cosine_distance", "<=>"};
		break;
	// case PDX::DistanceMetric::IP:
	// 	distance_functions = {"array_negative_inner_product", "<#>"};
	//  break;
	default:
		throw NotImplementedException("Unknown distance metric");
	}

	auto matcher = make_uniq<FunctionExpressionMatcher>();
	matcher->function = make_uniq<ManyFunctionMatcher>(distance_functions);
	matcher->expr_type = make_uniq<SpecificExpressionTypeMatcher>(ExpressionType::BOUND_FUNCTION);
	matcher->policy = SetMatcher::Policy::UNORDERED;

	auto array_type = LogicalType::ARRAY(LogicalType::FLOAT, vss_wrapper.GetNumDimensions());

	auto lhs_matcher = make_uniq<ExpressionMatcher>();
	lhs_matcher->type = make_uniq<SetTypesMatcher>(vector<LogicalType>({array_type, LogicalType::BLOB}));
	matcher->matchers.push_back(std::move(lhs_matcher));

	auto rhs_matcher = make_uniq<ExpressionMatcher>();
	rhs_matcher->type = make_uniq<SetTypesMatcher>(vector<LogicalType>({array_type, LogicalType::BLOB}));
	matcher->matchers.push_back(std::move(rhs_matcher));

	return std::move(matcher);
}

vector<StorageIndex> GetFetchColumnIds(const TableCatalogEntry &table, const vector<ColumnIndex> &column_ids) {
	vector<StorageIndex> result;
	for (auto &column_id : column_ids) {
		result.push_back(table.GetStorageIndex(column_id));
	}
	return result;
}

void AppendColumnTypes(const TableCatalogEntry &table, const vector<ColumnIndex> &column_ids,
                       vector<LogicalType> &types) {
	for (auto &column_id : column_ids) {
		if (column_id.IsRowIdColumn()) {
			types.push_back(LogicalType::ROW_TYPE);
		} else if (column_id.HasType()) {
			// A struct field DuckDB pushed into the scan: the scan returns the field.
			types.push_back(column_id.GetScanType());
		} else {
			types.push_back(table.GetColumn(LogicalIndex(column_id.GetPrimaryIndex())).Type());
		}
	}
}

string ColumnNamesToString(const TableCatalogEntry &table, const vector<ColumnIndex> &column_ids) {
	string result;
	for (auto &column_id : column_ids) {
		if (!result.empty()) {
			result += "\n";
		}
		if (column_id.IsRowIdColumn()) {
			result += "rowid";
		} else {
			result += table.GetColumn(LogicalIndex(column_id.GetPrimaryIndex())).Name();
		}
	}
	return result;
}

void VSSModule::RegisterIndex(DatabaseInstance &db) {
	IndexType index_type;

	index_type.name = VSSIndex::TYPE_NAME;
	index_type.create_instance = [](CreateIndexInput &input) -> unique_ptr<BoundIndex> {
		auto res = make_uniq<VSSIndex>(input.name, input.constraint_type, input.column_ids, input.table_io_manager,
		                               input.unbound_expressions, input.db, input.options, input.storage_info);
		return std::move(res);
	};
	index_type.create_plan = VSSIndex::CreatePlan;

	// Register the index type
	db.config.GetIndexTypes().RegisterIndexType(index_type);
}

} // namespace duckdb
