#include "index/vss/search/vss_index_filtered_scan_logical.hpp"
#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"

#include "index/vss/search/vss_index_filtered_scan_physical.hpp"

namespace duckdb {

PhysicalOperator &LogicalVSSIndexFilteredScan::CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) {
	auto bind_data = make_uniq<VSSIndexScanBindData>(table, index_info, limit, std::move(query_embedding));
	auto &physical_op = planner.Make<PhysicalVSSIndexFilteredScan>(types, std::move(bind_data), column_ids, limit);

	// The child operator should output row_ids (from a modified Get)
	if (!children.empty()) {
		auto &child = planner.CreatePlan(*children[0]);
		physical_op.children.push_back(child);
	}

	return physical_op;
}

} // namespace duckdb
