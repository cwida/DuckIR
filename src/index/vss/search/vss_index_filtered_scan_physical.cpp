#include "index/vss/search/vss_index_filtered_scan_physical.hpp"
#include "index/vss/search/vss_query_state.hpp"
#include "duckdb/parallel/event.hpp"
#include "index/vss/vss_index.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/storage_lock.hpp"
#include "duckdb/transaction/duck_transaction.hpp"
#include "duckdb/parallel/base_pipeline_event.hpp"
#include "duckdb/parallel/executor_task.hpp"
#include "duckdb/parallel/pipeline.hpp"
#include "duckdb/parallel/thread_context.hpp"

#include "pdx/ivf_searcher.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <numeric>

namespace duckdb {

// ------------------------------
// Sink: State, and Sink and Combine methods.
// ------------------------------

class PhysicalFilteredScanGlobalSinkState : public GlobalSinkState {
public:
	PhysicalFilteredScanGlobalSinkState(const PhysicalVSSIndexFilteredScan &op, const VSSIndexScanBindData &bind_data)
	    : scan_state(bind_data), op(op) {
	}

	void StartSearch(ClientContext &context) {
		scan_state.StartSearch(context);
		const auto &index = scan_state.guard->index;
		auto &identity_cluster_ids = identity_clusters_access_order.cluster_ids;
		identity_cluster_ids.resize(index.GetMaxNumClusters());
		std::iota(identity_cluster_ids.begin(), identity_cluster_ids.end(), 0);

		scan_state.query_state.cursors.reserve(index.GetNumRowGroups());
		clusters_access_orders.resize(index.GetNumRowGroups());
		clusters_access_orders_once = make_uniq_array<std::once_flag>(index.GetNumRowGroups());
		search_started = make_uniq_array<std::atomic<bool>>(index.GetNumRowGroups());
		late_passing_rowids.resize(index.GetNumRowGroups());
	}

	// Declared first so it is destroyed last: it holds the search guard.
	VSSIndexScanState scan_state;
	const PhysicalVSSIndexFilteredScan &op;
	std::once_flag start_search_once;

	// For iteration support:
	// `scan_state.query_state.cursors` holds one search cursor per row group that had tuples passing the filter. A
	// cursor tracks which of its clusters were already probed and reports `Done()` once no cluster with passing tuples
	// is left, so follow-up iterations only schedule the cursors that still have work. Filled by Combine(), read-only
	// afterwards.

	// Per row group, the clusters nearest to the query first: ranked by the row group's first search and reused by its
	// other searches (several when a hash join below spills). Written once, under the row group's once_flag.
	std::vector<PDX::ClustersAccessOrder> clusters_access_orders;
	unique_ptr<std::once_flag[]> clusters_access_orders_once;
	// The clusters in id order, without distances, for the row groups that are not ranked. Sized for the largest row
	// group.
	PDX::ClustersAccessOrder identity_clusters_access_order;
	// Per row group, whether the first run of it to end was searched. The row ids of its later runs (a hash join below
	// spilled and replays its rows, or verify_parallelism split the row group) go to late_passing_rowids, appended
	// under the sink lock, and get one more search of the row group at Finalize.
	unique_ptr<std::atomic<bool>[]> search_started;
	std::vector<std::vector<size_t>> late_passing_rowids;
	void TryFinalizeSinkPhase(Pipeline &pipeline, Event &event);
};

unique_ptr<GlobalSinkState> PhysicalVSSIndexFilteredScan::GetGlobalSinkState(ClientContext &context) const {
	return make_uniq<PhysicalFilteredScanGlobalSinkState>(*this, *bind_data);
}

class PhysicalFilteredScanLocalSinkState : public LocalSinkState {
public:
	explicit PhysicalFilteredScanLocalSinkState(const idx_t row_group_size) : current_row_group_passing_rowids() {
		current_row_group_passing_rowids.reserve(row_group_size);
	}

	// Temporary row group staging area.
	idx_t current_row_group_id {0};
	// The row ids covered by the row group at current_row_group_id. Empty until the first row arrives.
	VSSRowRange current_row_group_range {0, 0};
	// The row ids of the current row group that passed the predicate and were thus emitted by the child operator (e.g.,
	// sequential scan operator). size_t because they are handed to PDX as-is.
	std::vector<size_t> current_row_group_passing_rowids;

	// Merged into the global sink state's `rows_outside_index` in Combine().
	vector<row_t> passing_row_ids_outside_index;

	// The search cursors started by this thread. Moved into the global sink state's `query_state` in Combine().
	std::vector<std::unique_ptr<PDX::IIterativeSearch>> search_cursors;
};

unique_ptr<LocalSinkState> PhysicalVSSIndexFilteredScan::GetLocalSinkState(ExecutionContext &context) const {
	return make_uniq<PhysicalFilteredScanLocalSinkState>(bind_data->table.GetStorage().GetRowGroupSize());
}

// Starts the filtered search of a row group with the row ids that passed the SQL predicate, and runs its first
// iteration: the n_probe (scaled by the inverse selectivity) nearest clusters that hold passing tuples. The row group's
// clusters are ranked once for the query and shared by all of its searches. A row group with at most n_probe passing
// rows is not ranked: they are in at most n_probe clusters, which the first iteration probes in any order.
static std::unique_ptr<PDX::IIterativeSearch> BeginSearchForStagedRowGroup(const VSSIndex &index,
                                                                           PhysicalFilteredScanGlobalSinkState &g_sink,
                                                                           const idx_t row_group_idx,
                                                                           const std::vector<size_t> &passing_rowids) {
	const auto &mirror = index.GetRowGroupIndex(row_group_idx);
	auto &query_state = g_sink.scan_state.query_state;
	const idx_t n_probe = g_sink.scan_state.n_probe;
	if (passing_rowids.size() <= n_probe) {
		// Codes around leaf centroids need the query-to-centroid distances to compute query-to-point distances
		const auto preset_order =
		    mirror.HasCodesAroundLeafCentroids() ? nullptr : &g_sink.identity_clusters_access_order;
		auto search_cursor = query_state.BeginSearch(mirror, &passing_rowids, preset_order);
		search_cursor->Next(search_cursor->ClustersRemaining());
		return search_cursor;
	}
	auto &clusters_access_order = g_sink.clusters_access_orders[row_group_idx];
	std::call_once(g_sink.clusters_access_orders_once[row_group_idx], [&]() {
		clusters_access_order = mirror.GetClustersAccessOrder(query_state.query.get(), /*is_query_transformed=*/true,
		                                                      query_state.ranking_query.get());
	});
	const auto row_group_range = index.GetRowGroupRange(row_group_idx);
	const auto row_group_rows = static_cast<idx_t>(row_group_range.end - row_group_range.start);
	// Every row id in the row group's range passed, so all of its indexed rows did: search it unfiltered.
	const bool all_rows_pass = passing_rowids.size() == row_group_rows;
	auto search_cursor =
	    query_state.BeginSearch(mirror, all_rows_pass ? nullptr : &passing_rowids, &clusters_access_order);
	search_cursor->Next(ScaleNProbeBySelectivity(n_probe, row_group_rows, passing_rowids.size()));
	return search_cursor;
}

// Called when a thread's run of a row group ends. The first run of a row group to end is searched now; the row ids of
// a later run are buffered in late_passing_rowids for the row group's one more search at Finalize.
static void BeginSearchForRowGroupOrBufferRowIds(VSSIndex &index, PhysicalFilteredScanGlobalSinkState &g_sink,
                                                 PhysicalFilteredScanLocalSinkState &l_sink) {
	const auto row_group_idx = l_sink.current_row_group_id;
	const auto &passing_rowids = l_sink.current_row_group_passing_rowids;
	if (!g_sink.search_started[row_group_idx].exchange(true)) {
		l_sink.search_cursors.push_back(BeginSearchForStagedRowGroup(index, g_sink, row_group_idx, passing_rowids));
		return;
	}
	const annotated_lock_guard<annotated_mutex> guard(g_sink.lock);
	auto &late_passing_rowids = g_sink.late_passing_rowids[row_group_idx];
	late_passing_rowids.insert(late_passing_rowids.end(), passing_rowids.begin(), passing_rowids.end());
}

SinkResultType PhysicalVSSIndexFilteredScan::Sink(ExecutionContext &context, DataChunk &input_chunk,
                                                  OperatorSinkInput &input) const {
	auto &l_sink = input.local_state.Cast<PhysicalFilteredScanLocalSinkState>();
	auto &g_sink = input.global_state.Cast<PhysicalFilteredScanGlobalSinkState>();

	if (input_chunk.size() == 0) {
		return SinkResultType::NEED_MORE_INPUT;
	}
	std::call_once(g_sink.start_search_once, [&]() { g_sink.StartSearch(context.client); });
	auto &index = g_sink.scan_state.guard->index;

	// We control the query plan, so the input chunk format should always be valid.
	D_ASSERT(input_chunk.ColumnCount() == 1);
	D_ASSERT(input_chunk.data[0].GetType() == LogicalType::ROW_TYPE);

	input_chunk.data[0].Flatten();
	const auto input_chunk_row_ids = FlatVector::GetData<row_t>(input_chunk.data[0]);
	// A table scan morsel is one whole DuckDB row group, and each thread receives its morsels in increasing order, so
	// a row group reaches this sink as one run of rows on one thread (the debug setting verify_parallelism hands out
	// single vectors instead, which splits a row group over threads: its later runs are buffered, as below). Caching
	// operators between the scan and this sink (e.g. a FILTER) hold back outputs of up to 64 rows and append the
	// thread's next outputs to them, which can come from its next morsel, so one chunk can hold the end of one run and
	// the start of the next. The row group is looked up again whenever a row id leaves the current one, and a run's
	// search starts when the run ends.
	const idx_t input_chunk_size = input_chunk.size();
	// Locals keep the loop in registers: the rows are written into room made at the end of the row ids, which are
	// trimmed to the rows written when the run ends and after the loop.
	auto &passing_rowids = l_sink.current_row_group_passing_rowids;
	idx_t num_passing_rowids = passing_rowids.size();
	passing_rowids.resize(num_passing_rowids + input_chunk_size);
	size_t *passing_rowids_data = passing_rowids.data();
	VSSRowRange row_group_range = l_sink.current_row_group_range;
	for (idx_t i = 0; i < input_chunk_size; i++) {
		const row_t row_id = input_chunk_row_ids[i];
		if (row_id < row_group_range.start || row_id >= row_group_range.end) {
			if (row_id >= MAX_ROW_ID) {
				// The transaction's uncommitted rows are not in the index.
				l_sink.passing_row_ids_outside_index.push_back(row_id);
				continue;
			}
			const auto row_group_idx = index.LookupRowGroup(row_id);
			if (!row_group_idx.IsValid()) {
				// Rows without an embedding are not in the index.
				continue;
			}
			// Runs arrive in increasing row group order, except the rows a hash join below this search spills to disk:
			// the join replays them after the scan, one hash partition at a time, so rows of a row group whose search
			// already started can arrive again. Those are buffered and searched together at Finalize.
			// The run of the current row group ended: start its filtered search, or buffer its row ids.
			if (num_passing_rowids > 0) {
				passing_rowids.resize(num_passing_rowids);
				BeginSearchForRowGroupOrBufferRowIds(index, g_sink, l_sink);
				num_passing_rowids = 0;
			}
			passing_rowids.resize(input_chunk_size - i);
			passing_rowids_data = passing_rowids.data();
			l_sink.current_row_group_id = row_group_idx.GetIndex();
			row_group_range = index.GetRowGroupRange(l_sink.current_row_group_id);
			l_sink.current_row_group_range = row_group_range;
		}
		passing_rowids_data[num_passing_rowids++] = static_cast<size_t>(row_id);
	}
	passing_rowids.resize(num_passing_rowids);
	D_ASSERT(num_passing_rowids <= static_cast<idx_t>(row_group_range.end - row_group_range.start));

	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType PhysicalVSSIndexFilteredScan::Combine(ExecutionContext &context,
                                                            OperatorSinkCombineInput &input) const {
	auto &g_sink = input.global_state.Cast<PhysicalFilteredScanGlobalSinkState>();
	auto &l_sink = input.local_state.Cast<PhysicalFilteredScanLocalSinkState>();

	// The run of this thread's last row group ended: start its filtered search, or buffer its row ids.
	if (!l_sink.current_row_group_passing_rowids.empty()) {
		BeginSearchForRowGroupOrBufferRowIds(g_sink.scan_state.guard->index, g_sink, l_sink);
	}

	// Merge this thread's search cursors into the global sink state.
	const annotated_lock_guard<annotated_mutex> guard(g_sink.lock);
	for (auto &search_cursor : l_sink.search_cursors) {
		g_sink.scan_state.query_state.cursors.push_back(std::move(search_cursor));
	}
	l_sink.search_cursors.clear();

	auto &passing_row_ids = l_sink.passing_row_ids_outside_index;
	auto &row_ids = g_sink.scan_state.rows_outside_index.row_ids;
	row_ids.insert(row_ids.end(), passing_row_ids.begin(), passing_row_ids.end());

	return SinkCombineResultType::FINISHED;
}

// ------------------------------
// Sink: Finalize and search iteration mechanism.
// ------------------------------

// A task that performs one iteration of the filtered search for a single row group. An iteration means that the next X
// clusters with passing tuples of this row group are probed.
class PhysicalFilteredScanSearchIterationTask : public ExecutorTask {
public:
	PhysicalFilteredScanSearchIterationTask(shared_ptr<Event> event_p, ClientContext &context,
	                                        PDX::IIterativeSearch &search_cursor_p, const PhysicalOperator &op_p)
	    : ExecutorTask(context, std::move(event_p), op_p), search_cursor(search_cursor_p) {
	}

	TaskExecutionResult ExecuteTask(TaskExecutionMode mode) override {
		search_cursor.Next(VSSQueryState::CLUSTERS_TO_PROBE_PER_FOLLOW_UP_ITERATION);
		event->FinishTask();
		return TaskExecutionResult::TASK_FINISHED;
	}

	string TaskType() const override {
		return "PhysicalFilteredScanSearchIterationTask";
	}

private:
	PDX::IIterativeSearch &search_cursor;
};

// An event that executes one search iteration in all row groups that still have clusters to probe. This means that
// the next X clusters of each of those row groups are probed.
class PhysicalFilteredScanSearchIterationEvent : public BasePipelineEvent {
public:
	PhysicalFilteredScanSearchIterationEvent(Pipeline &pipeline_p, PhysicalFilteredScanGlobalSinkState &g_sink_p)
	    : BasePipelineEvent(pipeline_p), g_sink(g_sink_p) {
	}

	PhysicalFilteredScanGlobalSinkState &g_sink;

public:
	void Schedule() override {
		auto &context = pipeline->GetClientContext();

		vector<shared_ptr<Task>> tasks;
		for (auto &search_cursor : g_sink.scan_state.query_state.cursors) {
			if (search_cursor->Done()) {
				continue;
			}
			tasks.push_back(make_uniq<PhysicalFilteredScanSearchIterationTask>(shared_from_this(), context,
			                                                                   *search_cursor, g_sink.op));
		}
		SetTasks(std::move(tasks));
	}

	void FinishEvent() override {
		g_sink.TryFinalizeSinkPhase(*pipeline, *this);
	}
};

// A task that starts the late search of a row group,
// over the row ids of its runs that arrived after its first search started.
class PhysicalFilteredScanLateSearchTask : public ExecutorTask {
public:
	PhysicalFilteredScanLateSearchTask(shared_ptr<Event> event_p, ClientContext &context,
	                                   PhysicalFilteredScanGlobalSinkState &g_sink_p, const idx_t row_group_idx_p,
	                                   const PhysicalOperator &op_p)
	    : ExecutorTask(context, std::move(event_p), op_p), g_sink(g_sink_p), row_group_idx(row_group_idx_p) {
	}

	TaskExecutionResult ExecuteTask(TaskExecutionMode mode) override {
		auto &late_passing_rowids = g_sink.late_passing_rowids[row_group_idx];
		auto search_cursor =
		    BeginSearchForStagedRowGroup(g_sink.scan_state.guard->index, g_sink, row_group_idx, late_passing_rowids);
		// The search keeps its own copy of the filter.
		std::vector<size_t>().swap(late_passing_rowids);
		{
			const annotated_lock_guard<annotated_mutex> guard(g_sink.lock);
			g_sink.scan_state.query_state.cursors.push_back(std::move(search_cursor));
		}
		event->FinishTask();
		return TaskExecutionResult::TASK_FINISHED;
	}

	string TaskType() const override {
		return "PhysicalFilteredScanLateSearchTask";
	}

private:
	PhysicalFilteredScanGlobalSinkState &g_sink;
	const idx_t row_group_idx;
};

// An event that starts, in parallel, the additional search of every row group with buffered row ids.
class PhysicalFilteredScanLateSearchEvent : public BasePipelineEvent {
public:
	PhysicalFilteredScanLateSearchEvent(Pipeline &pipeline_p, PhysicalFilteredScanGlobalSinkState &g_sink_p)
	    : BasePipelineEvent(pipeline_p), g_sink(g_sink_p) {
	}

	PhysicalFilteredScanGlobalSinkState &g_sink;

public:
	void Schedule() override {
		auto &context = pipeline->GetClientContext();

		vector<shared_ptr<Task>> tasks;
		for (idx_t row_group_idx = 0; row_group_idx < g_sink.late_passing_rowids.size(); row_group_idx++) {
			if (g_sink.late_passing_rowids[row_group_idx].empty()) {
				continue;
			}
			tasks.push_back(make_uniq<PhysicalFilteredScanLateSearchTask>(shared_from_this(), context, g_sink,
			                                                              row_group_idx, g_sink.op));
		}
		SetTasks(std::move(tasks));
	}

	void FinishEvent() override {
		g_sink.TryFinalizeSinkPhase(*pipeline, *this);
	}
};

SinkFinalizeType PhysicalVSSIndexFilteredScan::Finalize(Pipeline &pipeline, Event &event, ClientContext &context,
                                                        OperatorSinkFinalizeInput &input) const {
	auto &g_sink = input.global_state.Cast<PhysicalFilteredScanGlobalSinkState>();

	g_sink.scan_state.SearchRowsOutsideIndex(context);

	// Row groups with buffered row ids get their one more search first.
	const bool has_late_passing_rowids =
	    std::any_of(g_sink.late_passing_rowids.begin(), g_sink.late_passing_rowids.end(),
	                [](const std::vector<size_t> &late_passing_rowids) { return !late_passing_rowids.empty(); });
	if (has_late_passing_rowids) {
		event.InsertEvent(make_shared_ptr<PhysicalFilteredScanLateSearchEvent>(pipeline, g_sink));
	} else {
		g_sink.TryFinalizeSinkPhase(pipeline, event);
	}

	return SinkFinalizeType::READY;
}

// Move from the Sink phase to the Source phase if the operator is ready to begin emitting results, that is, there are K
// results in the heap or every row group has probed all of its clusters with passing tuples. Else, stay in the Sink
// phase and run another search iteration, which will probe the next X clusters of each row group that has some left.
void PhysicalFilteredScanGlobalSinkState::TryFinalizeSinkPhase(Pipeline &pipeline, Event &event) {
	// All search tasks of the previous iteration have finished, so nothing else touches the heap or the cursors here.
	const auto &query_state = scan_state.query_state;
	const auto &heap = query_state.heap.heap;
	D_ASSERT(heap.size() <= query_state.limit);

	const bool is_heap_filled_with_k_results = heap.size() == query_state.limit;
	const bool are_all_partitions_probed =
	    std::all_of(query_state.cursors.begin(), query_state.cursors.end(),
	                [](const std::unique_ptr<PDX::IIterativeSearch> &search_cursor) { return search_cursor->Done(); });

	if (is_heap_filled_with_k_results || are_all_partitions_probed) {
		scan_state.EndSearch();
		// We return such that the Sink phase completes, allowing the Source phase to start.
		return;
	}

	// Else, run another iteration of filtered search on the row groups that still have clusters to probe.
	auto new_search_iteration_event = make_shared_ptr<PhysicalFilteredScanSearchIterationEvent>(pipeline, *this);
	event.InsertEvent(new_search_iteration_event);
}

// ------------------------------
// Source interface
// ------------------------------

unique_ptr<GlobalSourceState> PhysicalVSSIndexFilteredScan::GetGlobalSourceState(ClientContext &context) const {
	return make_uniq<GlobalSourceState>();
}

SourceResultType PhysicalVSSIndexFilteredScan::GetDataInternal(ExecutionContext &context, DataChunk &output_chunk,
                                                               OperatorSourceInput &input) const {
	auto &g_sink = sink_state->Cast<PhysicalFilteredScanGlobalSinkState>();
	return EmitResults(context.client, g_sink.scan_state, output_chunk);
}

} // namespace duckdb
