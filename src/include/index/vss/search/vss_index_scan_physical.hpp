#pragma once

#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/storage/table/scan_state.hpp"

#include "index/vss/search/vss_query_state.hpp"
#include "index/vss/search/vss_rows_outside_index.hpp"
#include "index/vss/search/vss_search_guard.hpp"

namespace duckdb {

class DuckTableEntry;

struct VSSIndexScanBindData {
	VSSIndexScanBindData(DuckTableEntry &table, VSSIndexPlanInfo index_info, idx_t limit,
	                     unsafe_unique_array<float> query_embedding)
	    : table(table), index_info(std::move(index_info)), limit(limit), query_embedding(std::move(query_embedding)) {
	}

	DuckTableEntry &table;
	VSSIndexPlanInfo index_info;
	// The limit (the K in KNN search).
	const idx_t limit;
	unsafe_unique_array<float> query_embedding;
};

// The execution of an index scan, plain or filtered: its search, and the result rows until they are emitted.
struct VSSIndexScanState {
	explicit VSSIndexScanState(const VSSIndexScanBindData &bind_data)
	    : bind_data(bind_data),
	      query_state(bind_data.index_info.num_dimensions, bind_data.limit, /*is_parallel=*/true) {
	}

	// Takes the guard when the index search starts.
	void StartSearch(ClientContext &context);
	// Searches rows_outside_index into the same heap as the row groups.
	void SearchRowsOutsideIndex(ClientContext &context);
	// Keeps the result row ids and drops the guard.
	void EndSearch();

	// The query's pin and shared search lock on the index, shared with its other operators on the index. Declared first
	// so it is destroyed last, after the members that reference index state.
	shared_ptr<VSSSearchGuard> guard;
	const VSSIndexScanBindData &bind_data;
	// Shared by the searches of all row groups (and threads).
	VSSQueryState query_state;
	// All of the guard's rows outside the index, or only the ones that pass the filter.
	VSSRowsOutsideIndex rows_outside_index;
	// The clusters to probe per row group at first.
	idx_t n_probe {0};
	vector<row_t> result_row_ids;
	idx_t num_emitted {0};
	ColumnFetchState fetch_state;
};

class PhysicalVSSIndexScan : public PhysicalOperator {
public:
	static constexpr const PhysicalOperatorType TYPE = PhysicalOperatorType::EXTENSION;

public:
	PhysicalVSSIndexScan(PhysicalPlan &physical_plan, vector<LogicalType> types,
	                     unique_ptr<VSSIndexScanBindData> bind_data, vector<ColumnIndex> column_ids,
	                     idx_t estimated_cardinality);

	string GetName() const override {
		return "DUCKIR_VSS_INDEX_SCAN";
	};

	InsertionOrderPreservingMap<string> ParamsToString() const override;

	// Runs before the query does: records the rows that the transaction inserted so far.
	void BuildPipelines(Pipeline &current, MetaPipeline &meta_pipeline) override;

	// Source interface
	unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
	SourceResultType GetDataInternal(ExecutionContext &context, DataChunk &chunk,
	                                 OperatorSourceInput &input) const override;
	bool IsSource() const override {
		return true;
	}
	bool ParallelSource() const override {
		return false;
	}
	OrderPreservationType SourceOrder() const override {
		return OrderPreservationType::FIXED_ORDER;
	}

protected:
	// Fetches the next result rows (visible to the transaction) from storage.
	SourceResultType EmitResults(ClientContext &context, VSSIndexScanState &state, DataChunk &chunk) const;

	unique_ptr<VSSIndexScanBindData> bind_data;

	// IDs of the columns to fetch from local storage for the (at most) top K
	// results. This depends on the column IDs of the original table scan.
	vector<ColumnIndex> column_ids;
	vector<StorageIndex> fetch_column_ids;
};

} // namespace duckdb
