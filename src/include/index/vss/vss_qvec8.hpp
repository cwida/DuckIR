#pragma once

#include "duckdb/common/types.hpp"
#include "pdx/quantizers/lvq.hpp"

namespace duckdb {

// Each QVEC8(N) BLOB stores LVQParams (base, step, squared norm) followed by N one-byte codes.
struct QVec8Type {
	static constexpr const char *NAME = "QVEC8";

	static LogicalType Get(idx_t num_dimensions);
	static bool Is(const LogicalType &type);
	//! The N of a QVEC8(N) type
	static idx_t GetNumDimensions(const LogicalType &type);
	static PDX::LVQRecord GetRecord(const string_t &value, idx_t num_dimensions);
};

// The N of an indexable column: FLOAT[N] or QVEC8(N)
inline idx_t GetEmbeddingDimensions(const LogicalType &type) {
	return QVec8Type::Is(type) ? QVec8Type::GetNumDimensions(type) : ArrayType::GetSize(type);
}

} // namespace duckdb
