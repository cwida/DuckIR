#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "pdx/quantizers/lvq.hpp"

#include <memory>

namespace skmeans {
class FhtBlockRotator;
}

namespace duckdb {

// QVEC8(N): an embedding of N dimensions, linearly quantized to one byte per dimension: a BLOB that holds PDX's LVQ8
// record of it (PDX::LVQ8RecordHeader, then the N codes), so that DuckIR and PDX share one layout. A cast gives every
// row its own base and step (the minimum and the range / 255 of its values), so a vector always gets the same codes.
// When N is a multiple of 32 in [64, 65536], the cast first rotates the vector with a fixed random rotation (see
// QVec8Codec), which spreads outlier dimensions over all of them; a cast back un-rotates. Distances do not change under
// the rotation, so they rotate the query instead. DuckIR stores QVEC8 columns uncompressed (see QVec8Type::Register),
// so that a fetched row is a copy of its record.
struct QVec8Type {
	static constexpr const char *NAME = "QVEC8";
	//! PDX's int8 kernels sum products of codes into int32 lanes: they cannot overflow up to this many dimensions
	static constexpr int64_t MAX_DIMENSIONS = 65536;

	static LogicalType Get(idx_t num_dimensions);
	static bool Is(const LogicalType &type);
	//! The N of a QVEC8(N) type
	static idx_t GetNumDimensions(const LogicalType &type);
	//! The record a QVEC8(num_dimensions) value holds; throws if it does not have the size of one
	static const uint8_t *GetRecord(const string_t &value, idx_t num_dimensions);

	static void Register(ExtensionLoader &loader);
};

// The N of an indexable column: FLOAT[N] or QVEC8(N)
inline idx_t GetEmbeddingDimensions(const LogicalType &type) {
	return QVec8Type::Is(type) ? QVec8Type::GetNumDimensions(type) : ArrayType::GetSize(type);
}

// Turns FLOAT[N] vectors into QVEC8(N) records and back. For N a multiple of 32 in [64, 65536] it rotates them with a
// fast Walsh-Hadamard block rotation (SuperKMeans' FhtBlockRotator), O(N log N) per vector. Stored codes depend on it,
// so its signs come from a fixed generator, the same on every platform, and must never change.
class QVec8Codec {
public:
	explicit QVec8Codec(idx_t num_dimensions);
	~QVec8Codec();

	//! Writes the record of `vector`
	void Encode(const float *vector, uint8_t *record);
	//! Writes the N floats of `record`, un-rotated
	void Decode(const uint8_t *record, float *output) const;
	//! Writes `vector` in the codes' rotation; input and output are the same buffer or do not overlap
	void Rotate(const float *vector, float *output) const;

	const idx_t num_dimensions;

private:
	const PDX::LVQQuantizer<8> quantizer;
	//! Null when N is not rotated
	std::unique_ptr<skmeans::FhtBlockRotator> rotator;
	unsafe_unique_array<float> rotated;
};

// Reads the rows of a QVEC8(N) vector
class QVec8VectorReader {
public:
	explicit QVec8VectorReader(Vector &vector);

	//! Row `row`'s record, or null if the row is NULL
	const uint8_t *GetRecord(idx_t row) const;
	//! Writes row `row`'s N floats to `output`, un-rotated. False if the row is NULL.
	bool Dequantize(idx_t row, float *output) const;

	const QVec8Codec codec;

private:
	UnifiedVectorFormat format;
	const string_t *records;
};

} // namespace duckdb
