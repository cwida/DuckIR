#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <cmath>

namespace duckdb {

// QVEC8(N): an embedding of N dimensions, linearly quantized to one byte per dimension. Its storage type is
// STRUCT(base FLOAT, step FLOAT, codes UTINYINT[N]); dimension i holds base + step * codes[i]. Ingest shares base and
// step over long runs of rows, so their columns compress to (almost) nothing with RLE or CONSTANT.
struct QVec8Type {
	static constexpr const char *NAME = "QVEC8";
	static constexpr idx_t BASE_INDEX = 0;
	static constexpr idx_t STEP_INDEX = 1;
	static constexpr idx_t CODES_INDEX = 2;
	static constexpr uint8_t MAX_CODE = 255;

	static LogicalType Get(idx_t num_dimensions);
	static bool Is(const LogicalType &type);
	//! The N of a QVEC8(N) type
	static idx_t GetNumDimensions(const LogicalType &type);

	static void Register(ExtensionLoader &loader);
};

inline uint8_t QuantizeToCode(const float value, const float base, const float inverse_step) {
	const float code = std::nearbyint((value - base) * inverse_step);
	if (!(code > 0)) {
		return 0;
	}
	return code >= QVec8Type::MAX_CODE ? QVec8Type::MAX_CODE : static_cast<uint8_t>(code);
}

// inverse_step is 0 for step 0: every value then gets code 0, and decodes to base.
inline float InverseStep(const float step) {
	return step > 0 ? 1 / step : 0;
}

inline void DequantizeCodes(const float base, const float step, const uint8_t *codes, const idx_t num_dimensions,
                            float *output) {
	for (idx_t i = 0; i < num_dimensions; i++) {
		output[i] = base + step * static_cast<float>(codes[i]);
	}
}

// The N of an indexable column: FLOAT[N] or QVEC8(N)
inline idx_t GetEmbeddingDimensions(const LogicalType &type) {
	return QVec8Type::Is(type) ? QVec8Type::GetNumDimensions(type) : ArrayType::GetSize(type);
}

// One QVEC8 row: dimension i is base + step * codes[i]
struct QVec8Row {
	float base;
	float step;
	const uint8_t *codes;
};

// Reads the rows of a QVEC8(N) vector as floats. Flattens the vector unless it is constant, but not its children (RLE
// scans may emit their base and step as CONSTANT vectors).
class QVec8VectorReader {
public:
	explicit QVec8VectorReader(Vector &vector);

	//! Writes row `row`'s N floats to `output`. False if the row, its base, step or codes, or one of its codes is NULL.
	bool Dequantize(idx_t row, float *output) const;
	//! Points `output` at row `row`'s base, step and codes. False if the row, its base, step or codes, or one of its
	//! codes is NULL.
	bool GetRow(idx_t row, QVec8Row &output) const;

	const idx_t num_dimensions;

private:
	const ValidityMask &validity;
	const bool is_constant;
	UnifiedVectorFormat base_format;
	UnifiedVectorFormat step_format;
	UnifiedVectorFormat codes_format;
	const float *bases;
	const float *steps;
	const uint8_t *codes;
	const ValidityMask &code_validity;
};

} // namespace duckdb
