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

#include <algorithm>
#include <cmath>
#include <limits>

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
// Distance Function Overloads (QVEC8, ARRAY|BLOB)
//------------------------------------------------------------------------------

// A signature cannot name "QVEC8(N) for any N", so the QVEC8 argument is an ANY. Its cast score keeps these overloads
// behind every other one: they bind only when no other overload does. The QVEC8-second overloads score one higher, so
// that two BLOBs fail in a QVEC8-first overload instead of being ambiguous.
static constexpr idx_t QVEC8_FIRST_CAST_SCORE = 1000;

// The QVEC8 argument is at QVEC8_POSITION; the other one is a FLOAT[N] or, if OTHER_IS_BLOB, a BLOB query.
template <idx_t QVEC8_POSITION, bool OTHER_IS_BLOB>
static void QVec8DistanceResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	const auto name = bound_function.GetName().GetIdentifierName();
	auto &qvec8_type = input.GetArgumentType(QVEC8_POSITION);
	auto &other_type = input.GetArgumentType(1 - QVEC8_POSITION);
	if (!QVec8Type::Is(qvec8_type)) {
		throw BinderException("%s: no overload takes (%s, %s)", name, input.GetArgumentType(0).ToString(),
		                      input.GetArgumentType(1).ToString());
	}
	const auto num_dimensions = QVec8Type::GetNumDimensions(qvec8_type);
	bound_function.GetArguments()[QVEC8_POSITION] = qvec8_type;
	if (OTHER_IS_BLOB) {
		return;
	}
	if (other_type.id() == LogicalTypeId::ARRAY && ArrayType::GetSize(other_type) != num_dimensions) {
		throw BinderException("%s: %s and %s have different dimensions", name, input.GetArgumentType(0).ToString(),
		                      input.GetArgumentType(1).ToString());
	}
	bound_function.GetArguments()[1 - QVEC8_POSITION] = LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions);
}

// Execute: (QVEC8(N), FLOAT[N] or BLOB) and its mirror -> FLOAT, on the dequantized row
template <class OP, idx_t QVEC8_POSITION, bool OTHER_IS_BLOB>
static void QVec8DistanceExecute(DataChunk &args, ExpressionState &state, Vector &result) {
	const auto count = args.size();
	auto &other_vec = args.data[1 - QVEC8_POSITION];
	const QVec8VectorReader reader(args.data[QVEC8_POSITION]);
	const auto num_dimensions = reader.num_dimensions;

	UnifiedVectorFormat other_format;
	other_vec.ToUnifiedFormat(other_format);
	const float *other_array_data = nullptr;
	if (!OTHER_IS_BLOB) {
		other_array_data = FlatVector::GetData<float>(ArrayVector::GetChild(other_vec));
	}
	const string_t *other_blob_data = nullptr;
	if (OTHER_IS_BLOB) {
		other_blob_data = UnifiedVectorFormat::GetData<string_t>(other_format);
	}

	auto res_data = FlatVector::GetDataMutable<float>(result);
	auto row = make_unsafe_uniq_array<float>(num_dimensions);
	auto decoded = make_unsafe_uniq_array<float>(num_dimensions);
	optional_idx decoded_blob_idx;

	for (idx_t i = 0; i < count; i++) {
		const auto other_idx = other_format.sel->get_index(i);
		if (!other_format.validity.RowIsValid(other_idx) || !reader.Dequantize(i, row.get())) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		const float *other = nullptr;
		if (OTHER_IS_BLOB) {
			// A constant query vector is copied once per chunk.
			if (!decoded_blob_idx.IsValid() || decoded_blob_idx.GetIndex() != other_idx) {
				auto &blob = other_blob_data[other_idx];
				if (blob.GetSize() != num_dimensions * sizeof(float)) {
					throw InvalidInputException("BLOB of %llu bytes does not hold the %llu float32 values of the array",
					                            blob.GetSize(), num_dimensions);
				}
				DecodeBlobToFloatArray(const_data_ptr_cast(blob.GetData()), blob.GetSize(), decoded.get());
				decoded_blob_idx = other_idx;
			}
			other = decoded.get();
		} else {
			other = other_array_data + other_idx * num_dimensions;
		}
		res_data[i] = QVEC8_POSITION == 0 ? OP::template Operation<float>(row.get(), other, num_dimensions)
		                                  : OP::template Operation<float>(other, row.get(), num_dimensions);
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
	const auto add_overload = [&](ScalarFunction function, vector<LogicalType> parameter_types, const char *first_name,
	                              const char *second_name, const string &example) {
		function.GetSignature().GetParameter(0).SetName(first_name);
		function.GetSignature().GetParameter(1).SetName(second_name);
		FunctionDescription description;
		description.parameter_types = std::move(parameter_types);
		description.description = "Calculates the " + distance_name +
		                          " between a QVEC8(d) vector, dequantized to float32, and a FLOAT[d] vector or a "
		                          "d-dimensional vector encoded as a little-endian float32 BLOB.";
		description.examples = {example};
		description.categories = {"array"};
		loader.AddFunctionOverload(std::move(function));
		entry.descriptions.push_back(std::move(description));
	};
	const string example_array = "SELECT id FROM t ORDER BY " + string(func_name) +
	                             "(quantized_embedding, [0.25, 0.79, -0.50]::FLOAT[3]) LIMIT 10;";
	const string example_blob = "SELECT id FROM t ORDER BY " + string(func_name) +
	                            "(quantized_embedding, duckir_vss_encode_query('[0.25, 0.79, -0.50]')) LIMIT 10;";

	ScalarFunction qvec8_array(func_name, {qvec8_first, array_type}, LogicalType::FLOAT,
	                           QVec8DistanceExecute<OP, 0, false>);
	qvec8_array.SetResolveTypesCallback(QVec8DistanceResolveTypes<0, false>);
	add_overload(std::move(qvec8_array), {qvec8_first, array_type}, "quantized_vector", "vector", example_array);

	ScalarFunction array_qvec8(func_name, {array_type, qvec8_second}, LogicalType::FLOAT,
	                           QVec8DistanceExecute<OP, 1, false>);
	array_qvec8.SetResolveTypesCallback(QVec8DistanceResolveTypes<1, false>);
	add_overload(std::move(array_qvec8), {array_type, qvec8_second}, "vector", "quantized_vector", example_array);

	ScalarFunction qvec8_blob(func_name, {qvec8_first, LogicalType::BLOB}, LogicalType::FLOAT,
	                          QVec8DistanceExecute<OP, 0, true>);
	qvec8_blob.SetResolveTypesCallback(QVec8DistanceResolveTypes<0, true>);
	qvec8_blob.SetFallible();
	add_overload(std::move(qvec8_blob), {qvec8_first, LogicalType::BLOB}, "quantized_vector", "encoded_vector",
	             example_blob);

	ScalarFunction blob_qvec8(func_name, {LogicalType::BLOB, qvec8_second}, LogicalType::FLOAT,
	                          QVec8DistanceExecute<OP, 1, true>);
	blob_qvec8.SetResolveTypesCallback(QVec8DistanceResolveTypes<1, true>);
	blob_qvec8.SetFallible();
	add_overload(std::move(blob_qvec8), {LogicalType::BLOB, qvec8_second}, "encoded_vector", "quantized_vector",
	             example_blob);
}

//------------------------------------------------------------------------------
// Registration
//------------------------------------------------------------------------------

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
