#include "index/vss/vss_blob_functions.hpp"
#include "index/vss/vss_blob_codec.hpp"
#include "index/vss/vss_module.hpp"
#include "index/vss/vss_qvec8.hpp"

#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "pdx/quantizers/lvq.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace duckdb {

//------------------------------------------------------------------------------
// Distance Kernels (mirroring core_functions/array_kernels.hpp as of DuckDB 0c4a816c75b)
//------------------------------------------------------------------------------

struct BlobDistanceOp {
	template <class TYPE>
	static TYPE Operation(const TYPE *lhs, const TYPE *rhs, idx_t count) {
		TYPE dist = 0;
		for (idx_t i = 0; i < count; i++) {
			auto diff = lhs[i] - rhs[i];
			dist += diff * diff;
		}
		return std::sqrt(dist);
	}
};

struct BlobCosineDistanceOp {
	template <class TYPE>
	static TYPE Operation(const TYPE *lhs, const TYPE *rhs, idx_t count) {
		TYPE dot = 0, norm_l = 0, norm_r = 0;
		for (idx_t i = 0; i < count; i++) {
			dot += lhs[i] * rhs[i];
			norm_l += lhs[i] * lhs[i];
			norm_r += rhs[i] * rhs[i];
		}
		const auto norm_product = norm_l * norm_r;
		if (!std::isfinite(dot) || !std::isfinite(norm_product) || norm_product < std::numeric_limits<TYPE>::min()) {
			// the computation overflowed or underflowed (or there are NaN / infinite values)
			return static_cast<TYPE>(1.0) - ScaledSimilarity(lhs, rhs, count);
		}
		return static_cast<TYPE>(1.0) - Clamp(dot / std::sqrt(norm_product));
	}

private:
	template <class TYPE>
	static TYPE Clamp(TYPE similarity) {
		if (std::isnan(similarity)) {
			return similarity;
		}
		return std::max(static_cast<TYPE>(-1.0), std::min(similarity, static_cast<TYPE>(1.0)));
	}

	// The similarity with both vectors scaled by their largest absolute value, which does not change the similarity,
	// but avoids overflow and underflow
	template <class TYPE>
	static TYPE ScaledSimilarity(const TYPE *lhs, const TYPE *rhs, idx_t count) {
		TYPE max_l = 0, max_r = 0;
		for (idx_t i = 0; i < count; i++) {
			max_l = std::max(max_l, std::abs(lhs[i]));
			max_r = std::max(max_r, std::abs(rhs[i]));
		}
		if (max_l == 0 || max_r == 0 || !std::isfinite(max_l) || !std::isfinite(max_r)) {
			// the similarity is undefined for zero and infinite vectors
			return std::numeric_limits<TYPE>::quiet_NaN();
		}
		TYPE dot = 0, norm_l = 0, norm_r = 0;
		for (idx_t i = 0; i < count; i++) {
			const auto x = lhs[i] / max_l;
			const auto y = rhs[i] / max_r;
			dot += x * y;
			norm_l += x * x;
			norm_r += y * y;
		}
		return Clamp(dot / std::sqrt(norm_l * norm_r));
	}
};

//------------------------------------------------------------------------------
// Utility Functions
//------------------------------------------------------------------------------

// Reads the text of a query vector as '[…]'::FLOAT[] does, and returns its float32 values as a BLOB.
static void EncodeQueryFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	auto count = args.size();
	Vector input(LogicalType::LIST(LogicalType::FLOAT), count);
	VectorOperations::Cast(state.GetContext(), args.data[0], input, count);

	UnifiedVectorFormat input_format;
	input.ToUnifiedFormat(input_format);

	auto &child_vec = ListVector::GetChild(input);
	auto child_data = FlatVector::GetData<float>(child_vec);
	auto &child_validity = FlatVector::Validity(child_vec);
	auto list_entries = UnifiedVectorFormat::GetData<list_entry_t>(input_format);

	for (idx_t i = 0; i < count; i++) {
		auto idx = input_format.sel->get_index(i);
		if (!input_format.validity.RowIsValid(idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		auto &entry = list_entries[idx];
		for (idx_t j = entry.offset; j < entry.offset + entry.length; j++) {
			if (!child_validity.RowIsValid(j)) {
				throw InvalidInputException("duckir_vss_encode_query: the query vector can not contain NULL values");
			}
		}
		auto blob_size = entry.length * sizeof(float);
		auto blob = StringVector::EmptyString(result, blob_size);
		EncodeFloatArrayToBlob(child_data + entry.offset, entry.length, data_ptr_cast(blob.GetDataWriteable()));
		blob.Finalize();
		FlatVector::GetDataMutable<string_t>(result)[i] = blob;
	}

	if (count == 1) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

//------------------------------------------------------------------------------
// Distance Function Overloads (BLOB, ARRAY)
//------------------------------------------------------------------------------

struct BlobDistanceBindData : public FunctionData {
	idx_t array_size;

	explicit BlobDistanceBindData(idx_t array_size) : array_size(array_size) {
	}

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<BlobDistanceBindData>(array_size);
	}

	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<BlobDistanceBindData>();
		return array_size == other.array_size;
	}
};

// Resolve types for (BLOB, ARRAY) - blob is arg 0, array is arg 1
static void BlobArrayDistanceResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &array_type = input.GetArgumentType(1);
	if (array_type.id() != LogicalTypeId::ARRAY) {
		throw BinderException("%s: second argument must be an ARRAY type",
		                      bound_function.GetName().GetIdentifierName());
	}
	auto array_size = ArrayType::GetSize(array_type);
	bound_function.GetArguments()[1] = LogicalType::ARRAY(LogicalType::FLOAT, array_size);
}

// Bind for (BLOB, ARRAY) - blob is arg 0, array is arg 1
static unique_ptr<FunctionData> BlobArrayDistanceBind(BindScalarFunctionInput &input) {
	return make_uniq<BlobDistanceBindData>(ArrayType::GetSize(input.GetBoundFunction().GetArguments()[1]));
}

// Resolve types for (ARRAY, BLOB) - array is arg 0, blob is arg 1
static void ArrayBlobDistanceResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &array_type = input.GetArgumentType(0);
	if (array_type.id() != LogicalTypeId::ARRAY) {
		throw BinderException("%s: first argument must be an ARRAY type", bound_function.GetName().GetIdentifierName());
	}
	auto array_size = ArrayType::GetSize(array_type);
	bound_function.GetArguments()[0] = LogicalType::ARRAY(LogicalType::FLOAT, array_size);
}

// Bind for (ARRAY, BLOB) - array is arg 0, blob is arg 1
static unique_ptr<FunctionData> ArrayBlobDistanceBind(BindScalarFunctionInput &input) {
	return make_uniq<BlobDistanceBindData>(ArrayType::GetSize(input.GetBoundFunction().GetArguments()[0]));
}

// Execute: (BLOB, ARRAY<FLOAT>[N]) → FLOAT
template <class OP>
static void BlobArrayDistanceExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &func_state = state.Cast<ExecuteFunctionState>();
	auto &bind_data = func_state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<BlobDistanceBindData>();
	auto array_size = bind_data.array_size;

	auto count = args.size();
	auto &blob_vec = args.data[0];
	auto &array_vec = args.data[1];

	UnifiedVectorFormat blob_format;
	blob_vec.ToUnifiedFormat(blob_format);
	auto blob_data = UnifiedVectorFormat::GetData<string_t>(blob_format);

	UnifiedVectorFormat array_format;
	array_vec.ToUnifiedFormat(array_format);

	auto &array_child = ArrayVector::GetChild(array_vec);
	auto array_child_data = FlatVector::GetData<float>(array_child);

	auto res_data = FlatVector::GetDataMutable<float>(result);

	auto decoded = make_unsafe_uniq_array<float>(array_size);
	optional_idx decoded_blob_idx;

	for (idx_t i = 0; i < count; i++) {
		auto blob_idx = blob_format.sel->get_index(i);
		auto array_idx = array_format.sel->get_index(i);

		if (!blob_format.validity.RowIsValid(blob_idx) || !array_format.validity.RowIsValid(array_idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}

		// A constant query vector is copied once per chunk.
		if (!decoded_blob_idx.IsValid() || decoded_blob_idx.GetIndex() != blob_idx) {
			auto &blob = blob_data[blob_idx];
			if (blob.GetSize() != array_size * sizeof(float)) {
				throw InvalidInputException("BLOB of %llu bytes does not hold the %llu float32 values of the array",
				                            blob.GetSize(), array_size);
			}
			DecodeBlobToFloatArray(const_data_ptr_cast(blob.GetData()), blob.GetSize(), decoded.get());
			decoded_blob_idx = blob_idx;
		}
		res_data[i] =
		    OP::template Operation<float>(decoded.get(), array_child_data + array_idx * array_size, array_size);
	}

	if (count == 1) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

// Execute: (ARRAY<FLOAT>[N], BLOB) → FLOAT
template <class OP>
static void ArrayBlobDistanceExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &func_state = state.Cast<ExecuteFunctionState>();
	auto &bind_data = func_state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<BlobDistanceBindData>();
	auto array_size = bind_data.array_size;

	auto count = args.size();
	auto &array_vec = args.data[0];
	auto &blob_vec = args.data[1];

	UnifiedVectorFormat array_format;
	array_vec.ToUnifiedFormat(array_format);
	auto &array_child = ArrayVector::GetChild(array_vec);
	auto array_child_data = FlatVector::GetData<float>(array_child);

	UnifiedVectorFormat blob_format;
	blob_vec.ToUnifiedFormat(blob_format);
	auto blob_data = UnifiedVectorFormat::GetData<string_t>(blob_format);

	auto res_data = FlatVector::GetDataMutable<float>(result);

	auto decoded = make_unsafe_uniq_array<float>(array_size);
	optional_idx decoded_blob_idx;

	for (idx_t i = 0; i < count; i++) {
		auto array_idx = array_format.sel->get_index(i);
		auto blob_idx = blob_format.sel->get_index(i);

		if (!array_format.validity.RowIsValid(array_idx) || !blob_format.validity.RowIsValid(blob_idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}

		// A constant query vector is copied once per chunk.
		if (!decoded_blob_idx.IsValid() || decoded_blob_idx.GetIndex() != blob_idx) {
			auto &blob = blob_data[blob_idx];
			if (blob.GetSize() != array_size * sizeof(float)) {
				throw InvalidInputException("BLOB of %llu bytes does not hold the %llu float32 values of the array",
				                            blob.GetSize(), array_size);
			}
			DecodeBlobToFloatArray(const_data_ptr_cast(blob.GetData()), blob.GetSize(), decoded.get());
			decoded_blob_idx = blob_idx;
		}
		res_data[i] =
		    OP::template Operation<float>(array_child_data + array_idx * array_size, decoded.get(), array_size);
	}

	if (count == 1) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

template <class OP>
static void RegisterDistanceOverloads(ExtensionLoader &loader, const Identifier &func_name, const string &description,
                                      const string &example) {
	auto array_type = LogicalType::ARRAY(LogicalType::FLOAT, optional_idx());

	// (BLOB, ARRAY<FLOAT>[N]) → FLOAT
	ScalarFunction blob_array(func_name, {LogicalType::BLOB, array_type}, LogicalType::FLOAT,
	                          BlobArrayDistanceExecute<OP>, BlobArrayDistanceBind);
	blob_array.GetSignature().GetParameter(0).SetName("encoded_vector");
	blob_array.GetSignature().GetParameter(1).SetName("vector");
	blob_array.SetResolveTypesCallback(BlobArrayDistanceResolveTypes);
	blob_array.SetFallible();
	loader.AddFunctionOverload(blob_array);

	// (ARRAY<FLOAT>[N], BLOB) → FLOAT
	ScalarFunction array_blob(func_name, {array_type, LogicalType::BLOB}, LogicalType::FLOAT,
	                          ArrayBlobDistanceExecute<OP>, ArrayBlobDistanceBind);
	array_blob.GetSignature().GetParameter(0).SetName("vector");
	array_blob.GetSignature().GetParameter(1).SetName("encoded_vector");
	array_blob.SetResolveTypesCallback(ArrayBlobDistanceResolveTypes);
	array_blob.SetFallible();
	loader.AddFunctionOverload(array_blob);

	// AddFunctionOverload does not take descriptions, so we append them to the existing catalog entry directly.
	// Using RegisterFunction with ALTER_ON_CONFLICT instead would replace the entry and wipe its alias_of and
	// extension_name (e.g. <-> would lose alias_of = 'list_distance' and extension_name = 'core_functions').
	auto &entry = loader.GetFunction(func_name);
	FunctionDescription blob_array_desc;
	blob_array_desc.parameter_types = {LogicalType::BLOB, array_type};
	blob_array_desc.description = description;
	blob_array_desc.examples = {example};
	blob_array_desc.categories = {"array"};
	entry.descriptions.push_back(std::move(blob_array_desc));

	FunctionDescription array_blob_desc;
	array_blob_desc.parameter_types = {array_type, LogicalType::BLOB};
	array_blob_desc.description = description;
	array_blob_desc.examples = {example};
	array_blob_desc.categories = {"array"};
	entry.descriptions.push_back(std::move(array_blob_desc));
}

//------------------------------------------------------------------------------
// Distance Function Overloads (QVEC8, ARRAY|QVEC8)
//------------------------------------------------------------------------------

// A signature cannot name "QVEC8(N) for any N", so a QVEC8 argument is an ANY. Its cast score keeps these overloads
// behind every other one: they bind only when no other overload does. A QVEC8 second scores one higher, so that the
// overloads are not ambiguous.
static constexpr idx_t QVEC8_FIRST_CAST_SCORE = 1000;

// The rows are the QVEC8(N) at ROWS_POSITION; the other argument is a FLOAT[N], or a QVEC8(N) if QVEC8_QUERY
template <idx_t ROWS_POSITION, bool QVEC8_QUERY>
static void QVec8DistanceResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	const auto name = bound_function.GetName().GetIdentifierName();
	auto &rows_type = input.GetArgumentType(ROWS_POSITION);
	auto &query_type = input.GetArgumentType(1 - ROWS_POSITION);
	if (!QVec8Type::Is(rows_type) || (QVEC8_QUERY && !QVec8Type::Is(query_type))) {
		throw BinderException("No function matches the given name and argument types '%s(%s, %s)'", name,
		                      input.GetArgumentType(0).ToString(), input.GetArgumentType(1).ToString());
	}
	const auto num_dimensions = QVec8Type::GetNumDimensions(rows_type);
	const auto query_dimensions = QVEC8_QUERY                               ? QVec8Type::GetNumDimensions(query_type)
	                              : query_type.id() == LogicalTypeId::ARRAY ? ArrayType::GetSize(query_type)
	                                                                        : num_dimensions;
	if (query_dimensions != num_dimensions) {
		throw BinderException("%s: %s and %s have different dimensions", name, input.GetArgumentType(0).ToString(),
		                      input.GetArgumentType(1).ToString());
	}
	bound_function.GetArguments()[ROWS_POSITION] = rows_type;
	bound_function.GetArguments()[1 - ROWS_POSITION] =
	    QVEC8_QUERY ? query_type : LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions);
}

// A query against QVEC8 rows, scored on the rows' codes with PDX's LVQ8 kernel: ‖q - x‖² = ‖q‖² + ‖x‖² - 2·q·x, with
// ‖x‖² stored, so only q·x runs over the dimensions. A float query is rotated like the rows. A QVEC8 query
// (q_i = b_q + s_q·d_i) is scored on its own codes: q·x = N·b·b_q + b·s_q·Σd + b_q·s·Σc + s·s_q·Σ d_i·c_i, exact on the
// two dequantized vectors, where Σ d_i·c_i is PDX's int8 × u8 kernel on the query's codes shifted to d_i - 128, plus
// 128·Σc.
template <class OP>
class QVec8Query {
public:
	explicit QVec8Query(const idx_t n)
	    : codec(n), lvq(n), values(make_unsafe_uniq_array<float>(n)),
	      shifted_codes(make_unsafe_uniq_array<int8_t>(AlignValue<idx_t, CHUNK_SIZE>(n))),
	      padded_codes(make_unsafe_uniq_array<uint8_t>(AlignValue<idx_t, CHUNK_SIZE>(n))) {
		memset(shifted_codes.get(), 0, AlignValue<idx_t, CHUNK_SIZE>(n));
		memset(padded_codes.get(), 0, AlignValue<idx_t, CHUNK_SIZE>(n));
	}

	void SetFloats(const float *query) {
		codec.Rotate(query, values.get());
		has_codes = false;
		sum = squared_norm = 0;
		for (idx_t i = 0; i < codec.num_dimensions; i++) {
			sum += values[i];
			squared_norm += values[i] * values[i];
		}
	}

	void SetRecord(const uint8_t *record) {
		header = PDX::LVQ8RecordHeader::Read(record);
		const auto codes = PDX::LVQ8RecordHeader::GetCodes(record);
		// The values of the codes, in the rows' rotation, for the cosine fallback
		lvq.DequantizeEmbedding(codes, header.params, values.get());
		squared_norm = header.params.dequantized_squared_norm;
		has_codes = true;
		shifted_code_sum = 0;
		for (idx_t i = 0; i < codec.num_dimensions; i++) {
			shifted_codes[i] = static_cast<int8_t>(static_cast<int32_t>(codes[i]) - CODE_SHIFT);
			shifted_code_sum += shifted_codes[i];
		}
	}

	float Distance(const uint8_t *record) {
		const auto row = PDX::LVQ8RecordHeader::Read(record);
		const auto codes = PDX::LVQ8RecordHeader::GetCodes(record);
		const double dot = has_codes ? CodesDot(row, codes)
		                             : static_cast<double>(row.params.quantization_base) * sum +
		                                   static_cast<double>(row.params.quantization_step) *
		                                       COMPUTER::HorizontalDotWithU8(values.get(), codes, codec.num_dimensions);
		const double row_squared_norm = row.params.dequantized_squared_norm;
		if (!COSINE) {
			return static_cast<float>(std::sqrt(std::max(0.0, squared_norm + row_squared_norm - 2 * dot)));
		}
		const auto norm_product = row_squared_norm * squared_norm;
		if (!std::isfinite(dot) || !std::isfinite(norm_product) || norm_product < std::numeric_limits<float>::min()) {
			// Overflow, underflow, zero vectors or NaN: the float function on the row's values
			auto row_values = make_unsafe_uniq_array<float>(codec.num_dimensions);
			lvq.DequantizeEmbedding(codes, row.params, row_values.get());
			return OP::template Operation<float>(row_values.get(), values.get(), codec.num_dimensions);
		}
		return static_cast<float>(1.0 - std::max(-1.0, std::min(dot / std::sqrt(norm_product), 1.0)));
	}

private:
	using COMPUTER = PDX::DistanceComputer<PDX::DistanceMetric::L2SQ, PDX::F32>;
	static constexpr bool COSINE = std::is_same<OP, BlobCosineDistanceOp>::value;
	static constexpr idx_t CHUNK_SIZE = PDX::LVQ_INT8_QUERY_CHUNK_SIZE_IN_BYTES;
	static constexpr int32_t CODE_SHIFT = 128;

	double CodesDot(const PDX::LVQ8RecordHeader &row, const uint8_t *codes) {
		const auto n = codec.num_dimensions;
		const auto padded_size = AlignValue<idx_t, CHUNK_SIZE>(n);
		// The int8 kernel reads whole chunks of codes
		if (padded_size != n) {
			memcpy(padded_codes.get(), codes, n);
			codes = padded_codes.get();
		}
		const auto code_dot = static_cast<double>(COMPUTER::HorizontalDotInt8WithU8(shifted_codes.get(), codes,
		                                                                            padded_size, shifted_code_sum)) +
		                      CODE_SHIFT * static_cast<double>(row.codes_sum);
		const double b = row.params.quantization_base, s = row.params.quantization_step;
		const double bq = header.params.quantization_base, sq = header.params.quantization_step;
		return static_cast<double>(n) * b * bq + b * sq * header.codes_sum + bq * s * row.codes_sum + s * sq * code_dot;
	}

	QVec8Codec codec;
	const PDX::LVQQuantizer<8> lvq;
	//! The query's values in the rows' rotation
	unsafe_unique_array<float> values;
	float sum = 0;
	float squared_norm = 0;
	bool has_codes = false;
	PDX::LVQ8RecordHeader header {};
	//! A QVEC8 query's codes shifted to d_i - 128, zero-padded to whole chunks
	unsafe_unique_array<int8_t> shifted_codes;
	int32_t shifted_code_sum = 0;
	unsafe_unique_array<uint8_t> padded_codes;
};

// Execute: (QVEC8(N), FLOAT[N] | QVEC8(N)) and its mirror -> FLOAT, a vector at a time. The query is prepared once per
// distinct query row (once per chunk for a constant query).
template <class OP, idx_t ROWS_POSITION, bool QVEC8_QUERY>
static void QVec8DistanceExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	const auto count = args.size();
	// With two QVEC8 arguments, a constant one is the query, so it is prepared once (the distances are symmetric)
	idx_t rows_position = ROWS_POSITION;
	if (QVEC8_QUERY && args.data[0].GetVectorType() == VectorType::CONSTANT_VECTOR &&
	    args.data[1].GetVectorType() != VectorType::CONSTANT_VECTOR) {
		rows_position = 1;
	}
	auto &query_vector = args.data[1 - rows_position];
	const QVec8VectorReader rows(args.data[rows_position]);
	const auto num_dimensions = rows.codec.num_dimensions;
	unique_ptr<QVec8VectorReader> query_records;
	UnifiedVectorFormat query_format;
	const float *query_floats = nullptr;
	if (QVEC8_QUERY) {
		query_records = make_uniq<QVec8VectorReader>(query_vector);
	} else {
		query_vector.ToUnifiedFormat(query_format);
		query_floats = FlatVector::GetData<float>(ArrayVector::GetChild(query_vector));
	}

	auto res_data = FlatVector::GetDataMutable<float>(result);
	QVec8Query<OP> query(num_dimensions);
	// The query row prepared last: its record or its floats
	const void *prepared = nullptr;
	for (idx_t i = 0; i < count; i++) {
		const auto record = rows.GetRecord(i);
		const void *query_row;
		if (QVEC8_QUERY) {
			query_row = query_records->GetRecord(i);
		} else {
			const auto query_idx = query_format.sel->get_index(i);
			query_row =
			    query_format.validity.RowIsValid(query_idx) ? query_floats + query_idx * num_dimensions : nullptr;
		}
		if (!record || !query_row) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		if (query_row != prepared) {
			if (QVEC8_QUERY) {
				query.SetRecord(static_cast<const uint8_t *>(query_row));
			} else {
				query.SetFloats(static_cast<const float *>(query_row));
			}
			prepared = query_row;
		}
		res_data[i] = query.Distance(record);
	}

	if (count == 1) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

template <class OP>
static void RegisterQVec8DistanceOverloads(ExtensionLoader &loader, const char *func_name,
                                           const string &distance_name) {
	const auto array_type = LogicalType::ARRAY(LogicalType::FLOAT, optional_idx());
	const auto qvec8_first = LogicalType::ANY_PARAMS(LogicalType::ANY, QVEC8_FIRST_CAST_SCORE);
	const auto qvec8_second = LogicalType::ANY_PARAMS(LogicalType::ANY, QVEC8_FIRST_CAST_SCORE + 1);
	auto &entry = loader.GetFunction(func_name);

	// Adds one overload, and its description to the catalog entry (see RegisterDistanceOverloads)
	const auto add_overload = [&](const LogicalType &first, const LogicalType &second, scalar_function_t execute,
	                              resolve_scalar_types_t resolve, const char *first_name, const char *second_name,
	                              const string &query) {
		ScalarFunction function(func_name, {first, second}, LogicalType::FLOAT, std::move(execute));
		function.SetResolveTypesCallback(resolve);
		function.GetSignature().GetParameter(0).SetName(first_name);
		function.GetSignature().GetParameter(1).SetName(second_name);
		FunctionDescription description;
		description.parameter_types = {first, second};
		description.description = "Calculates the " + distance_name +
		                          " between a QVEC8(d) vector and a FLOAT[d] or another QVEC8(d) vector, on the codes "
		                          "and the stored squared norm, without dequantizing.";
		description.examples = {"SELECT id FROM t ORDER BY " + string(func_name) + "(quantized_embedding, " + query +
		                        ") LIMIT 10;"};
		description.categories = {"array"};
		loader.AddFunctionOverload(std::move(function));
		entry.descriptions.push_back(std::move(description));
	};
	const string float_query = "[0.25, 0.79, -0.50]::FLOAT[3]";
	add_overload(qvec8_first, array_type, QVec8DistanceExecute<OP, 0, false>, QVec8DistanceResolveTypes<0, false>,
	             "quantized_vector", "vector", float_query);
	add_overload(array_type, qvec8_second, QVec8DistanceExecute<OP, 1, false>, QVec8DistanceResolveTypes<1, false>,
	             "vector", "quantized_vector", float_query);
	add_overload(qvec8_first, qvec8_second, QVec8DistanceExecute<OP, 0, true>, QVec8DistanceResolveTypes<0, true>,
	             "quantized_vector", "quantized_query", float_query + "::QVEC8(3)");
}

void VSSBlobFunctions::Register(ExtensionLoader &loader) {
	// Utility functions
	ScalarFunction encode_query("duckir_vss_encode_query", {}, LogicalType::BLOB, EncodeQueryFunction);
	encode_query.GetSignature().AddParameter("query_vector_literal", LogicalType::VARCHAR);
	encode_query.SetFallible();
	CreateScalarFunctionInfo encode_query_info(std::move(encode_query));
	FunctionDescription encode_query_desc;
	encode_query_desc.parameter_types = {LogicalType::VARCHAR};
	encode_query_desc.description =
	    "Encodes a list of float32 values written as a string literal (i.e., a query vector) as a BLOB. This is meant "
	    "to be used with the BLOB distance function overloads to reduce DuckDB's parsing overhead; see the "
	    "documentation (https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md).";
	encode_query_desc.examples = {"SELECT id FROM t ORDER BY array_distance(embedding, duckir_vss_encode_query('[0.25, "
	                              "0.79, -0.50]')) LIMIT 10;"};
	encode_query_info.descriptions.push_back(std::move(encode_query_desc));
	loader.RegisterFunction(std::move(encode_query_info));

	// Distance function overloads
	RegisterDistanceOverloads<BlobDistanceOp>(
	    loader, /*func_name=*/"array_distance",
	    /*description=*/
	    "Calculates the Euclidean distance between a FLOAT[d] vector and a d-dimensional (query) vector encoded as a "
	    "little-endian float32 BLOB. Intended to be used with the duckir_vss_encode_query function (or a bound BLOB "
	    "parameter) to reduce DuckDB's parsing overhead (see "
	    "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md).",
	    /*example=*/
	    "SELECT id FROM t ORDER BY array_distance(embedding, duckir_vss_encode_query('[0.25, 0.79, -0.50]')) LIMIT "
	    "10;");
	RegisterDistanceOverloads<BlobDistanceOp>(
	    loader, /*func_name=*/"<->",
	    /*description=*/
	    "Calculates the Euclidean distance between a FLOAT[d] vector and a d-dimensional (query) vector encoded as a "
	    "little-endian float32 BLOB. Operator form of array_distance. Intended to be used with the "
	    "duckir_vss_encode_query function (or a bound BLOB parameter) to reduce DuckDB's parsing overhead (see "
	    "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md).",
	    /*example=*/
	    "SELECT id FROM t ORDER BY embedding <-> duckir_vss_encode_query('[0.25, 0.79, -0.50]') LIMIT 10;");
	RegisterDistanceOverloads<BlobCosineDistanceOp>(
	    loader, /*func_name=*/"array_cosine_distance",
	    /*description=*/
	    "Calculates the cosine distance between a FLOAT[d] vector and a d-dimensional (query) vector encoded as a "
	    "little-endian float32 BLOB. Intended to be used with the duckir_vss_encode_query function (or a bound BLOB "
	    "parameter) to reduce DuckDB's parsing overhead (see "
	    "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md).",
	    /*example=*/
	    "SELECT id FROM t ORDER BY array_cosine_distance(embedding, duckir_vss_encode_query('[0.25, 0.79, -0.50]')) "
	    "LIMIT 10;");
	RegisterDistanceOverloads<BlobCosineDistanceOp>(
	    loader, /*func_name=*/"<=>",
	    /*description=*/
	    "Calculates the cosine distance between a FLOAT[d] vector and a d-dimensional (query) vector encoded as a "
	    "little-endian float32 BLOB. Operator form of array_cosine_distance. Intended to be used with the "
	    "duckir_vss_encode_query function (or a bound BLOB parameter) to reduce DuckDB's parsing overhead (see "
	    "https://github.com/cwida/DuckIR/blob/main/docs/OPTIMIZATION_GUIDE.md).",
	    /*example=*/
	    "SELECT id FROM t ORDER BY embedding <=> duckir_vss_encode_query('[0.25, 0.79, -0.50]') LIMIT 10;");
	RegisterQVec8DistanceOverloads<BlobDistanceOp>(loader, "array_distance", "Euclidean distance");
	RegisterQVec8DistanceOverloads<BlobDistanceOp>(loader, "<->", "Euclidean distance");
	RegisterQVec8DistanceOverloads<BlobCosineDistanceOp>(loader, "array_cosine_distance", "cosine distance");
	RegisterQVec8DistanceOverloads<BlobCosineDistanceOp>(loader, "<=>", "cosine distance");
}

void VSSModule::RegisterBlobFunctions(ExtensionLoader &loader) {
	VSSBlobFunctions::Register(loader);
}

} // namespace duckdb
