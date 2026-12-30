#pragma once

#include "index/vss/search/vss_index_scan_physical.hpp"

namespace duckdb {

// The index scan with a sink for the row ids that pass the filter
class PhysicalVSSIndexFilteredScan : public PhysicalVSSIndexScan {
public:
	using PhysicalVSSIndexScan::PhysicalVSSIndexScan;

	string GetName() const override {
		return "DUCKIR_VSS_INDEX_FILT_SCAN";
	};

	// Sink interface
	unique_ptr<GlobalSinkState> GetGlobalSinkState(ClientContext &context) const override;
	unique_ptr<LocalSinkState> GetLocalSinkState(ExecutionContext &context) const override;
	SinkResultType Sink(ExecutionContext &context, DataChunk &chunk, OperatorSinkInput &input) const override;
	SinkCombineResultType Combine(ExecutionContext &context, OperatorSinkCombineInput &input) const override;
	// Note: PrepareFinalize is not in use.
	SinkFinalizeType Finalize(Pipeline &pipeline, Event &event, ClientContext &context,
	                          OperatorSinkFinalizeInput &input) const override;
	bool IsSink() const override {
		return true;
	}
	bool ParallelSink() const override {
		return true;
	}

	// Source interface
	unique_ptr<GlobalSourceState> GetGlobalSourceState(ClientContext &context) const override;
	SourceResultType GetDataInternal(ExecutionContext &context, DataChunk &chunk,
	                                 OperatorSourceInput &input) const override;
};

} // namespace duckdb
