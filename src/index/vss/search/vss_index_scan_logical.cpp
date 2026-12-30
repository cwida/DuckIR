#include "index/vss/search/vss_index_scan_logical.hpp"
#include "index/vss/search/vss_index_scan_physical.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "index/vss/vss_index.hpp"

namespace duckdb {

PhysicalOperator &LogicalVSSIndexScan::CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) {
	auto bind_data = make_uniq<VSSIndexScanBindData>(table, index_info, limit, std::move(query_embedding));
	auto &physical_op = planner.Make<PhysicalVSSIndexScan>(types, std::move(bind_data), column_ids, limit);

	// This is a Source-only operator.
	D_ASSERT(children.empty());

	return physical_op;
}

vector<ColumnBinding> LogicalVSSIndexScan::GetColumnBindings() {
	return column_bindings;
}

void LogicalVSSIndexScan::ResolveTypes() {
	types.clear();
	AppendColumnTypes(table, column_ids, types);
}

} // namespace duckdb
