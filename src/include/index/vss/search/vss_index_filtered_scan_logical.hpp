#pragma once

#include "index/vss/search/vss_index_scan_logical.hpp"

namespace duckdb {

// The index scan with a child that emits the row ids that pass the filter
class LogicalVSSIndexFilteredScan : public LogicalVSSIndexScan {
public:
	using LogicalVSSIndexScan::LogicalVSSIndexScan;

	string GetName() const override {
		return "DUCKIR_VSS_INDEX_FILT_SCAN";
	}

	PhysicalOperator &CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) override;
};

} // namespace duckdb
