#include "index/vss/search/vss_index_scan_physical.hpp"
#include "index/vss/search/vss_query_state.hpp"
#include "duckdb/parallel/event.hpp"
#include "index/vss/vss_index.hpp"
#include "index/vss/vss_index_utils.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_lock.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/parallel/executor_task.hpp"
#include "duckdb/parallel/pipeline.hpp"
#include "duckdb/execution/executor.hpp"

#include "pdx/ivf_searcher.hpp"

namespace duckdb {

PhysicalVSSIndexScan::PhysicalVSSIndexScan(PhysicalPlan &physical_plan, vector<LogicalType> types,
                                           unique_ptr<VSSIndexScanBindData> bind_data_p,
                                           vector<ColumnIndex> column_ids_p, idx_t estimated_cardinality)
    : PhysicalOperator(physical_plan, PhysicalVSSIndexScan::TYPE, std::move(types), estimated_cardinality),
      bind_data(std::move(bind_data_p)), column_ids(std::move(column_ids_p)),
      fetch_column_ids(GetFetchColumnIds(bind_data->table, column_ids)) {
}

void VSSIndexScanState::StartSearch(ClientContext &context) {
	guard = AcquireSearchGuard(context, bind_data.table, bind_data.index_info.oid);
	query_state.SetQuery(guard->index, bind_data.query_embedding.get());
	n_probe = guard->index.GetEffectiveNProbe(context);
}

void VSSIndexScanState::SearchRowsOutsideIndex(ClientContext &context) {
	if (rows_outside_index.row_ids.empty()) {
		return;
	}
	const auto search_flat_index = [&](const std::unique_ptr<PDX::IPDXIndex> &flat_index) {
		query_state.BeginSearch(*flat_index, nullptr)->Next(1);
	};
	rows_outside_index.BuildFlatIndexes(context, guard->index, bind_data.table.GetStorage(), search_flat_index);
}

void VSSIndexScanState::EndSearch() {
	for (const auto &nearest : PDX::BuildResultSetFromHeap(query_state.limit, query_state.heap.heap)) {
		const auto heap_id = nearest.index;
		if (rows_outside_index.HasHeapId(heap_id)) {
			result_row_ids.push_back(rows_outside_index.GetRowId(heap_id));
		} else {
			// The rows of the index are in the heap under their row id.
			result_row_ids.push_back(heap_id);
		}
	}
	query_state.ClearQuery();
	guard.reset();
}

class VSSScanGlobalSourceState : public GlobalSourceState {
public:
	VSSScanGlobalSourceState(ClientContext &context, const PhysicalVSSIndexScan &op,
	                         const VSSIndexScanBindData &bind_data)
	    : scan_state(bind_data), op(op), table(bind_data.table.GetStorage()),
	      transaction(DuckTransaction::Get(context, bind_data.table.catalog)), search_started(false),
	      search_completed(false) {
	}

	// Declared first so it is destroyed last: it holds the search guard.
	VSSIndexScanState scan_state;
	const PhysicalVSSIndexScan &op;
	DataTable &table;
	DuckTransaction &transaction;

	// For Source blocking coordination.
	std::atomic<bool> search_started;
	std::atomic<bool> search_completed;
};

class VSSScanSearchTask : public ExecutorTask {
public:
	VSSScanSearchTask(shared_ptr<Event> event_p, ClientContext &context, VSSScanGlobalSourceState &g_state_p,
	                  const PhysicalOperator &op_p, idx_t row_group_id_p)
	    : ExecutorTask(context, std::move(event_p), op_p), g_state(g_state_p), row_group_id(row_group_id_p) {
	}

	TaskExecutionResult ExecuteTask(TaskExecutionMode mode) override {
		auto &scan_state = g_state.scan_state;
		const auto &guard = *scan_state.guard;
		const auto &mirror = guard.index.GetRowGroupIndex(row_group_id);
		const auto rows = guard.index.GetVisibleRowIds(g_state.transaction, g_state.table, row_group_id,
		                                               guard.has_own_transaction_deletes);
		auto &search_cursor = scan_state.query_state.cursors[row_group_id];
		search_cursor = scan_state.query_state.BeginSearch(mirror, rows ? &*rows : nullptr);
		search_cursor->Next(ScaleNProbeByLiveRows(scan_state.n_probe, mirror));
		event->FinishTask();
		return TaskExecutionResult::TASK_FINISHED;
	}

	string TaskType() const override {
		return "VSSScanSearchTask";
	}

private:
	VSSScanGlobalSourceState &g_state;
	idx_t row_group_id;
};

class VSSScanSearchEvent : public Event {
public:
	VSSScanSearchEvent(Executor &executor_p, VSSScanGlobalSourceState &g_state_p)
	    : Event(executor_p), g_state(g_state_p) {
	}

	VSSScanGlobalSourceState &g_state;

public:
	void Schedule() override {
		auto &context = GetClientContext();
		vector<shared_ptr<Task>> tasks;
		const auto num_row_groups = g_state.scan_state.guard->index.GetNumRowGroups();
		g_state.scan_state.query_state.cursors.resize(num_row_groups);
		for (idx_t row_group_id = 0; row_group_id < num_row_groups; row_group_id++) {
			tasks.push_back(
			    make_uniq<VSSScanSearchTask>(shared_from_this(), context, g_state, g_state.op, row_group_id));
		}
		if (tasks.empty()) {
			// An index without row groups
			Finish();
			return;
		}
		SetTasks(std::move(tasks));
	}

	void FinishEvent() override {
		g_state.scan_state.query_state.ProbeUntilFull();
		g_state.scan_state.EndSearch();

		g_state.search_completed = true;

		const annotated_lock_guard<annotated_mutex> guard(g_state.lock);
		g_state.UnblockTasks();
	}
};

unique_ptr<GlobalSourceState> PhysicalVSSIndexScan::GetGlobalSourceState(ClientContext &context) const {
	return make_uniq<VSSScanGlobalSourceState>(context, *this, *bind_data);
}

SourceResultType PhysicalVSSIndexScan::GetDataInternal(ExecutionContext &context, DataChunk &output_chunk,
                                                       OperatorSourceInput &input) const {
	auto &g_state = input.global_state.Cast<VSSScanGlobalSourceState>();

	// Trigger parallel search of all row groups.
	if (!g_state.search_started.exchange(true)) {
		auto &scan_state = g_state.scan_state;
		scan_state.StartSearch(context.client);
		// Without a filter, the search covers all of these rows.
		scan_state.rows_outside_index.row_ids = scan_state.guard->row_ids_outside_index;
		scan_state.SearchRowsOutsideIndex(context.client);
		auto &executor = Executor::Get(context.client);
		auto event = make_shared_ptr<VSSScanSearchEvent>(executor, g_state);
		executor.AddEvent(event);
		event->Schedule();
	}

	// Block until the search is done.
	const annotated_lock_guard<annotated_mutex> guard(g_state.lock);
	if (!g_state.search_completed) {
		return g_state.BlockSource(input.interrupt_state);
	}

	return EmitResults(context.client, g_state.scan_state, output_chunk);
}

SourceResultType PhysicalVSSIndexScan::EmitResults(ClientContext &context, VSSIndexScanState &state,
                                                   DataChunk &chunk) const {
	// With K > STANDARD_VECTOR_SIZE, the source is called several times.
	const idx_t count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, state.result_row_ids.size() - state.num_emitted);
	if (count == 0) {
		return SourceResultType::FINISHED;
	}
	const Vector row_ids(LogicalType::ROW_TYPE, data_ptr_cast(&state.result_row_ids[state.num_emitted]), count);
	state.num_emitted += count;
	auto &transaction = DuckTransaction::Get(context, bind_data->table.catalog);
	bind_data->table.GetStorage().Fetch(transaction, chunk, fetch_column_ids, row_ids, count, state.fetch_state);
	return SourceResultType::HAVE_MORE_OUTPUT;
}

void PhysicalVSSIndexScan::BuildPipelines(Pipeline &current, MetaPipeline &meta_pipeline) {
	RecordOwnTransactionRows(current.GetClientContext(), bind_data->table, bind_data->index_info.oid);
	PhysicalOperator::BuildPipelines(current, meta_pipeline);
}

InsertionOrderPreservingMap<string> PhysicalVSSIndexScan::ParamsToString() const {
	InsertionOrderPreservingMap<string> result;
	result["Table"] = bind_data->table.name.GetIdentifierName();
	// As of planning: EXPLAIN has no execution state, and the profiler calls this while the query holds the index.
	const auto &index_info = bind_data->index_info;
	result["DuckIR VSS Index"] = index_info.name;
	result["Projections"] = ColumnNamesToString(bind_data->table, column_ids);
	result["Total Clusters"] = StringUtil::Format("%zu", index_info.total_num_clusters);
	result["Row Groups"] = StringUtil::Format("%zu", index_info.num_row_groups);
	SetEstimatedCardinality(result, estimated_cardinality);

	return result;
}

} // namespace duckdb
