#include "index/vss/vss_qvec8.hpp"
#include "index/vss/vss_module.hpp"

#include "duckdb/common/extension_type_info.hpp"
#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/type_constructor.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"

#include <limits>

namespace duckdb {

//------------------------------------------------------------------------------
// Type
//------------------------------------------------------------------------------

LogicalType QVec8Type::Get(const idx_t num_dimensions) {
	child_list_t<LogicalType> children;
	children.emplace_back("base", LogicalType::FLOAT);
	children.emplace_back("step", LogicalType::FLOAT);
	children.emplace_back("codes", LogicalType::ARRAY(LogicalType::UTINYINT, num_dimensions));
	auto extension_info = make_uniq<ExtensionTypeInfo>();
	extension_info->modifiers.emplace_back(Value::BIGINT(NumericCast<int64_t>(num_dimensions)));
	return LogicalType::STRUCT(std::move(children)).WithAlias(NAME).WithExtensionInfo(std::move(extension_info));
}

bool QVec8Type::Is(const LogicalType &type) {
	return type.id() == LogicalTypeId::STRUCT && type.GetAlias() == NAME;
}

idx_t QVec8Type::GetNumDimensions(const LogicalType &type) {
	D_ASSERT(Is(type));
	return ArrayType::GetSize(StructType::GetChildType(type, CODES_INDEX));
}

// A constant vector (a query) stays constant: flattening would copy its codes to every row
static const ValidityMask &QVec8Validity(Vector &vector) {
	D_ASSERT(QVec8Type::Is(vector.GetType()));
	if (vector.GetVectorType() == VectorType::CONSTANT_VECTOR) {
		return ConstantVector::Validity(vector);
	}
	vector.Flatten();
	return FlatVector::Validity(vector);
}

QVec8VectorReader::QVec8VectorReader(Vector &vector)
    : num_dimensions(QVec8Type::GetNumDimensions(vector.GetType())), validity(QVec8Validity(vector)),
      is_constant(vector.GetVectorType() == VectorType::CONSTANT_VECTOR),
      code_validity(
          FlatVector::Validity(ArrayVector::GetChild(StructVector::GetEntries(vector)[QVec8Type::CODES_INDEX]))) {
	auto &entries = StructVector::GetEntries(vector);
	entries[QVec8Type::BASE_INDEX].ToUnifiedFormat(base_format);
	entries[QVec8Type::STEP_INDEX].ToUnifiedFormat(step_format);
	entries[QVec8Type::CODES_INDEX].ToUnifiedFormat(codes_format);
	bases = UnifiedVectorFormat::GetData<float>(base_format);
	steps = UnifiedVectorFormat::GetData<float>(step_format);
	codes = FlatVector::GetData<uint8_t>(ArrayVector::GetChild(entries[QVec8Type::CODES_INDEX]));
}

bool QVec8VectorReader::Dequantize(const idx_t row, float *output) const {
	QVec8Row qvec8_row;
	if (!GetRow(row, qvec8_row)) {
		return false;
	}
	DequantizeCodes(qvec8_row.base, qvec8_row.step, qvec8_row.codes, num_dimensions, output);
	return true;
}

bool QVec8VectorReader::GetRow(const idx_t input_row, QVec8Row &output) const {
	const auto row = is_constant ? 0 : input_row;
	const auto base_idx = base_format.sel->get_index(row);
	const auto step_idx = step_format.sel->get_index(row);
	const auto codes_idx = codes_format.sel->get_index(row);
	if (!validity.RowIsValid(row) || !base_format.validity.RowIsValid(base_idx) ||
	    !step_format.validity.RowIsValid(step_idx) || !codes_format.validity.RowIsValid(codes_idx)) {
		return false;
	}
	const auto first_code = codes_idx * num_dimensions;
	if (!code_validity.CannotHaveNull()) {
		for (idx_t d = 0; d < num_dimensions; d++) {
			if (!code_validity.RowIsValid(first_code + d)) {
				return false;
			}
		}
	}
	output.base = bases[base_idx];
	output.step = steps[step_idx];
	output.codes = codes + first_code;
	return true;
}

static LogicalType BindQVec8Type(BindLogicalTypeInput &input) {
	const auto num_dimensions = input.modifiers[0].GetValue().GetValue<int64_t>();
	if (num_dimensions < 1 || static_cast<idx_t>(num_dimensions) > ArrayType::MAX_ARRAY_SIZE) {
		throw BinderException(input.GetLocation(0), "%s dimensions must be between 1 and %llu", QVec8Type::NAME,
		                      ArrayType::MAX_ARRAY_SIZE);
	}
	return QVec8Type::Get(static_cast<idx_t>(num_dimensions));
}

//------------------------------------------------------------------------------
// Quantization
//------------------------------------------------------------------------------

// The step a chunk may reuse, relative to its own best step: a larger tolerance gives longer runs of equal parameters,
// with an error of at most (1 + tolerance) times the chunk's own.
static constexpr double STEP_TOLERANCE = 0.1;

// Keeps the struct_extract overload behind DuckDB's own: it binds only when no other overload does
static constexpr idx_t QVEC8_EXTRACT_CAST_SCORE = 1000;

struct QuantizationParameters {
	float base = 0;
	float step = 0;
};

// The parameters of the previous chunk this thread quantized, so the next one can keep them.
struct QuantizeLocalState : public FunctionLocalState {
	unique_ptr<FunctionLocalState> child_state;
	bool has_parameters = false;
	QuantizationParameters parameters;
};

// Picks the parameters for values in [min, max]: the previous ones if they cover the range with a step at most
// (1 + STEP_TOLERANCE) times the best one, else new ones, centered on the range with half that slack so that later
// chunks with a similar range keep them.
static bool ChooseParameters(QuantizeLocalState &state, const double min, const double max) {
	const double best_step = (max - min) / QVec8Type::MAX_CODE;
	if (state.has_parameters) {
		const auto &previous = state.parameters;
		const double previous_max = previous.base + static_cast<double>(previous.step) * QVec8Type::MAX_CODE;
		if (previous.base <= min && previous_max >= max && previous.step <= best_step * (1 + STEP_TOLERANCE)) {
			return true;
		}
	}
	const double step = best_step * (1 + STEP_TOLERANCE / 2);
	const double base = min - (step * QVec8Type::MAX_CODE - (max - min)) / 2;
	if (!std::isfinite(static_cast<float>(step)) || !std::isfinite(static_cast<float>(base))) {
		return false;
	}
	state.parameters.base = static_cast<float>(base);
	state.parameters.step = static_cast<float>(step);
	state.has_parameters = true;
	return true;
}

// Writes `codes` for the rows of a FLOAT[N] vector, with the given parameters
static void QuantizeRow(const float *values, const idx_t num_dimensions, const QuantizationParameters &parameters,
                        uint8_t *codes) {
	const float inverse_step = InverseStep(parameters.step);
	for (idx_t i = 0; i < num_dimensions; i++) {
		codes[i] = QuantizeToCode(values[i], parameters.base, inverse_step);
	}
}

// Checks one row of a FLOAT[N] vector: no NULL and no non-finite element. Widens [min, max] by its values.
static bool CheckRow(const float *values, const ValidityMask &child_validity, const idx_t offset,
                     const idx_t num_dimensions, double &min, double &max, string &error) {
	for (idx_t i = 0; i < num_dimensions; i++) {
		if (!child_validity.RowIsValid(offset + i)) {
			error = StringUtil::Format("Cannot cast to %s: the array has a NULL element", QVec8Type::NAME);
			return false;
		}
		const auto value = values[i];
		if (!std::isfinite(value)) {
			error = StringUtil::Format("Cannot cast to %s: the array has a NaN or infinite element", QVec8Type::NAME);
			return false;
		}
		min = MinValue<double>(min, value);
		max = MaxValue<double>(max, value);
	}
	return true;
}

//------------------------------------------------------------------------------
// Casts: FLOAT[N] (or any array or list castable to it) -> QVEC8(N)
//------------------------------------------------------------------------------

struct QVec8CastData : public BoundCastData {
	//! The cast between the other type and FLOAT[N], if the other type is not FLOAT[N]
	unique_ptr<BoundCastInfo> child_cast;

	explicit QVec8CastData(unique_ptr<BoundCastInfo> child_cast_p) : child_cast(std::move(child_cast_p)) {
	}

	unique_ptr<BoundCastData> Copy() const override {
		return make_uniq<QVec8CastData>(child_cast ? make_uniq<BoundCastInfo>(child_cast->Copy()) : nullptr);
	}
};

static unique_ptr<FunctionLocalState> InitChildCastState(CastLocalStateParameters &parameters) {
	auto &cast_data = parameters.cast_data->Cast<QVec8CastData>();
	if (!cast_data.child_cast || !cast_data.child_cast->HasInitLocalState()) {
		return nullptr;
	}
	CastLocalStateParameters child_parameters(parameters, cast_data.child_cast->GetCastData());
	return cast_data.child_cast->InitLocalState(child_parameters);
}

static unique_ptr<FunctionLocalState> InitQuantizeLocalState(CastLocalStateParameters &parameters) {
	auto state = make_uniq<QuantizeLocalState>();
	state->child_state = InitChildCastState(parameters);
	return std::move(state);
}

static bool QuantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &cast_data = parameters.cast_data->Cast<QVec8CastData>();
	auto &state = parameters.local_state->Cast<QuantizeLocalState>();
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());

	bool all_ok = true;
	unique_ptr<Vector> float_arrays;
	Vector *input = &source;
	if (cast_data.child_cast) {
		float_arrays = make_uniq<Vector>(LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions), count);
		CastParameters child_parameters(parameters, cast_data.child_cast->GetCastData(), state.child_state.get());
		all_ok = cast_data.child_cast->Cast(source, *float_arrays, count, child_parameters);
		input = float_arrays.get();
	}

	UnifiedVectorFormat input_format;
	input->ToUnifiedFormat(input_format);
	auto &child = ArrayVector::GetChild(*input);
	const auto values = FlatVector::GetData<float>(child);
	const auto &child_validity = FlatVector::Validity(child);

	auto &entries = StructVector::GetEntries(result);
	auto bases = FlatVector::GetDataMutable<float>(entries[QVec8Type::BASE_INDEX]);
	auto steps = FlatVector::GetDataMutable<float>(entries[QVec8Type::STEP_INDEX]);
	auto codes = FlatVector::GetDataMutable<uint8_t>(ArrayVector::GetChildMutable(entries[QVec8Type::CODES_INDEX]));

	// First pass: the rows to quantize, and the range of their values. One set of parameters serves the chunk.
	auto valid_rows = make_unsafe_uniq_array_uninitialized<bool>(MaxValue<idx_t>(count, 1));
	double min = std::numeric_limits<double>::infinity();
	double max = -std::numeric_limits<double>::infinity();
	idx_t valid_count = 0;
	for (idx_t i = 0; i < count; i++) {
		const auto idx = input_format.sel->get_index(i);
		valid_rows[i] = false;
		if (!input_format.validity.RowIsValid(idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		string error;
		if (!CheckRow(values + idx * num_dimensions, child_validity, idx * num_dimensions, num_dimensions, min, max,
		              error)) {
			HandleCastError::AssignError(error, parameters);
			FlatVector::SetNull(result, i, true);
			all_ok = false;
			continue;
		}
		valid_rows[i] = true;
		valid_count++;
	}
	if (valid_count > 0 && !ChooseParameters(state, min, max)) {
		HandleCastError::AssignError(
		    StringUtil::Format("Cannot cast to %s: the range of the values is too large for FLOAT", QVec8Type::NAME),
		    parameters);
		for (idx_t i = 0; i < count; i++) {
			FlatVector::SetNull(result, i, true);
		}
		return false;
	}

	for (idx_t i = 0; i < count; i++) {
		if (!valid_rows[i]) {
			continue;
		}
		const auto idx = input_format.sel->get_index(i);
		bases[i] = state.parameters.base;
		steps[i] = state.parameters.step;
		QuantizeRow(values + idx * num_dimensions, num_dimensions, state.parameters, codes + i * num_dimensions);
	}
	return all_ok;
}

static BoundCastInfo BindToQVec8Cast(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	if (!QVec8Type::Is(target)) {
		return BoundCastInfo(nullptr);
	}
	const auto num_dimensions = QVec8Type::GetNumDimensions(target);
	const auto float_arrays = LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions);
	if (source.id() == LogicalTypeId::ARRAY && ArrayType::GetSize(source) != num_dimensions) {
		throw BinderException(input.query_location, "Cannot cast %s to %s: their dimensions differ", source.ToString(),
		                      target.ToString());
	}
	unique_ptr<BoundCastInfo> child_cast;
	if (source != float_arrays) {
		child_cast = make_uniq<BoundCastInfo>(input.GetCastFunction(source, float_arrays));
	}
	BoundCastInfo result(QuantizeCast, make_uniq<QVec8CastData>(std::move(child_cast)), InitQuantizeLocalState);
	// A chunk's parameters depend on its other rows and on the chunks before it
	result.SetStability(FunctionStability::VOLATILE);
	return result;
}

//------------------------------------------------------------------------------
// Casts: QVEC8(N) -> FLOAT[N] (or any array or list FLOAT[N] casts to)
//------------------------------------------------------------------------------

static void DequantizeVector(Vector &source, Vector &result, const idx_t count) {
	const QVec8VectorReader reader(source);
	auto output = FlatVector::GetDataMutable<float>(ArrayVector::GetChildMutable(result));
	for (idx_t i = 0; i < count; i++) {
		if (!reader.Dequantize(i, output + i * reader.num_dimensions)) {
			FlatVector::SetNull(result, i, true);
		}
	}
}

static unique_ptr<FunctionLocalState> InitDequantizeLocalState(CastLocalStateParameters &parameters) {
	return InitChildCastState(parameters);
}

static bool DequantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &cast_data = parameters.cast_data->Cast<QVec8CastData>();
	if (!cast_data.child_cast) {
		DequantizeVector(source, result, count);
		return true;
	}
	const auto num_dimensions = QVec8Type::GetNumDimensions(source.GetType());
	Vector float_arrays(LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions), count);
	DequantizeVector(source, float_arrays, count);
	FlatVector::SetSize(float_arrays, count);
	CastParameters child_parameters(parameters, cast_data.child_cast->GetCastData(), parameters.local_state);
	return cast_data.child_cast->Cast(float_arrays, result, count, child_parameters);
}

static BoundCastInfo BindFromQVec8Cast(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	if (!QVec8Type::Is(source)) {
		return BoundCastInfo(nullptr);
	}
	const auto num_dimensions = QVec8Type::GetNumDimensions(source);
	const auto float_arrays = LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions);
	if (target.id() == LogicalTypeId::ARRAY && ArrayType::GetSize(target) != num_dimensions) {
		throw BinderException(input.query_location, "Cannot cast %s to %s: their dimensions differ", source.ToString(),
		                      target.ToString());
	}
	unique_ptr<BoundCastInfo> child_cast;
	if (target != float_arrays) {
		child_cast = make_uniq<BoundCastInfo>(input.GetCastFunction(float_arrays, target));
	}
	return BoundCastInfo(DequantizeCast, make_uniq<QVec8CastData>(std::move(child_cast)), InitDequantizeLocalState);
}

//------------------------------------------------------------------------------
// duckir_quantize(FLOAT[N], base, step) -> QVEC8(N)
//------------------------------------------------------------------------------

static void QuantizeFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	const auto count = args.size();
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());
	UnifiedVectorFormat array_format;
	args.data[0].ToUnifiedFormat(array_format);
	auto &child = ArrayVector::GetChild(args.data[0]);
	const auto values = FlatVector::GetData<float>(child);
	const auto &child_validity = FlatVector::Validity(child);
	UnifiedVectorFormat base_format;
	args.data[1].ToUnifiedFormat(base_format);
	UnifiedVectorFormat step_format;
	args.data[2].ToUnifiedFormat(step_format);
	const auto input_bases = UnifiedVectorFormat::GetData<float>(base_format);
	const auto input_steps = UnifiedVectorFormat::GetData<float>(step_format);

	auto &entries = StructVector::GetEntries(result);
	auto bases = FlatVector::GetDataMutable<float>(entries[QVec8Type::BASE_INDEX]);
	auto steps = FlatVector::GetDataMutable<float>(entries[QVec8Type::STEP_INDEX]);
	auto codes = FlatVector::GetDataMutable<uint8_t>(ArrayVector::GetChildMutable(entries[QVec8Type::CODES_INDEX]));

	for (idx_t i = 0; i < count; i++) {
		const auto idx = array_format.sel->get_index(i);
		const auto base_idx = base_format.sel->get_index(i);
		const auto step_idx = step_format.sel->get_index(i);
		if (!array_format.validity.RowIsValid(idx) || !base_format.validity.RowIsValid(base_idx) ||
		    !step_format.validity.RowIsValid(step_idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		QuantizationParameters parameters;
		parameters.base = input_bases[base_idx];
		parameters.step = input_steps[step_idx];
		if (!std::isfinite(parameters.base) || !std::isfinite(parameters.step) || parameters.step < 0) {
			throw InvalidInputException("duckir_quantize: base must be finite, and step finite and not negative");
		}
		double min = std::numeric_limits<double>::infinity();
		double max = -std::numeric_limits<double>::infinity();
		string error;
		if (!CheckRow(values + idx * num_dimensions, child_validity, idx * num_dimensions, num_dimensions, min, max,
		              error)) {
			throw InvalidInputException(error);
		}
		bases[i] = parameters.base;
		steps[i] = parameters.step;
		QuantizeRow(values + idx * num_dimensions, num_dimensions, parameters, codes + i * num_dimensions);
	}
}

static void QuantizeResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &array_type = input.GetArgumentType(0);
	if (array_type.id() != LogicalTypeId::ARRAY) {
		throw BinderException("duckir_quantize: the first argument must be an array, such as FLOAT[N]");
	}
	const auto num_dimensions = ArrayType::GetSize(array_type);
	bound_function.GetArguments()[0] = LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions);
	bound_function.SetReturnType(QVec8Type::Get(num_dimensions));
}

//------------------------------------------------------------------------------
// struct_extract(QVEC8(N), 'base' | 'step' | 'codes'), so that qv.base works
//------------------------------------------------------------------------------

// DuckDB's struct_extract takes a STRUCT, and a QVEC8 (an aliased STRUCT) does not cast to one implicitly
struct QVec8ExtractBindData : public FunctionData {
	explicit QVec8ExtractBindData(idx_t index) : index(index) {
	}
	idx_t index;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<QVec8ExtractBindData>(index);
	}
	bool Equals(const FunctionData &other) const override {
		return index == other.Cast<QVec8ExtractBindData>().index;
	}
};

static idx_t ResolveQVec8Field(const LogicalType &type, const string &name) {
	for (idx_t i = 0; i < StructType::GetChildCount(type); i++) {
		if (StringUtil::CIEquals(StructType::GetChildName(type, i).GetIdentifierName(), name)) {
			return i;
		}
	}
	throw BinderException("%s has no field \"%s\": its fields are base, step and codes", type.ToString(), name);
}

static void QVec8ExtractResolveTypes(ResolveScalarFunctionTypesInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &type = input.GetArgumentType(0);
	if (!QVec8Type::Is(type)) {
		throw BinderException("struct_extract can only be used on a STRUCT, not on %s", type.ToString());
	}
	bound_function.GetArguments()[0] = type;
	auto key = input.TryGetConstant(1);
	if (!key || key->IsNull()) {
		return;
	}
	bound_function.SetReturnType(StructType::GetChildType(type, ResolveQVec8Field(type, key->GetValue<string>())));
}

static unique_ptr<FunctionData> QVec8ExtractBind(BindScalarFunctionInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &type = bound_function.GetArguments()[0];
	const auto index = ResolveQVec8Field(type, StringValue::Get(input.GetNonNullConstant(1)));
	bound_function.SetReturnType(StructType::GetChildType(type, index));
	return make_uniq<QVec8ExtractBindData>(index);
}

static void QVec8ExtractFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &bind_data = state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<QVec8ExtractBindData>();
	result.Reference(StructVector::GetEntries(args.data[0])[bind_data.index]);
}

//------------------------------------------------------------------------------
// Registration
//------------------------------------------------------------------------------

void QVec8Type::Register(ExtensionLoader &loader) {
	TypeConstructorSet constructors {Identifier(NAME)};
	auto signature = TypeConstructor::Signature();
	signature.AddParameter("dimensions", LogicalType::BIGINT);
	constructors.AddFunction(TypeConstructor(Identifier(NAME), std::move(signature), BindQVec8Type));
	loader.RegisterType(NAME, QVec8Type::Get(1), std::move(constructors));

	// Each QVEC8(N) is its own type, so its casts sit in the buckets shared by all structs, arrays and lists. Their
	// binds return no cast for other structs, which then get DuckDB's own casts. Explicit casts only (cost -1), like
	// DuckDB's rules for these type pairs.
	const auto any_struct = LogicalType::STRUCT({{"any", LogicalType::ANY}});
	const auto any_array = LogicalType::ARRAY(LogicalType::ANY, optional_idx());
	const auto any_list = LogicalType::LIST(LogicalType::ANY);
	loader.RegisterCastFunction(any_array, any_struct, BindToQVec8Cast, -1);
	loader.RegisterCastFunction(any_list, any_struct, BindToQVec8Cast, -1);
	loader.RegisterCastFunction(any_struct, any_array, BindFromQVec8Cast, -1);
	loader.RegisterCastFunction(any_struct, any_list, BindFromQVec8Cast, -1);

	auto array_type = LogicalType::ARRAY(LogicalType::FLOAT, optional_idx());
	ScalarFunction quantize("duckir_quantize", {array_type, LogicalType::FLOAT, LogicalType::FLOAT}, LogicalType::ANY,
	                        QuantizeFunction);
	quantize.GetSignature().GetParameter(0).SetName("vector");
	quantize.GetSignature().GetParameter(1).SetName("base");
	quantize.GetSignature().GetParameter(2).SetName("step");
	quantize.SetResolveTypesCallback(QuantizeResolveTypes);
	quantize.SetFallible();
	CreateScalarFunctionInfo quantize_info(std::move(quantize));
	FunctionDescription quantize_desc;
	quantize_desc.parameter_types = {array_type, LogicalType::FLOAT, LogicalType::FLOAT};
	quantize_desc.description =
	    "Quantizes a FLOAT[d] vector to a QVEC8(d) with the given base and step: each code is round((value - base) / "
	    "step), clamped to [0, 255]. A cast to QVEC8(d) picks base and step itself.";
	quantize_desc.examples = {"SELECT duckir_quantize([0.0, 1.0, 2.5]::FLOAT[3], 0.0, 0.01);"};
	quantize_desc.categories = {"array"};
	quantize_info.descriptions.push_back(std::move(quantize_desc));
	loader.RegisterFunction(std::move(quantize_info));

	ScalarFunction extract("struct_extract",
	                       {LogicalType::ANY_PARAMS(LogicalType::ANY, QVEC8_EXTRACT_CAST_SCORE), LogicalType::VARCHAR},
	                       LogicalType::ANY, QVec8ExtractFunction, QVec8ExtractBind);
	extract.SetResolveTypesCallback(QVec8ExtractResolveTypes);
	loader.AddFunctionOverload(extract);
}

void VSSModule::RegisterQVec8(ExtensionLoader &loader) {
	QVec8Type::Register(loader);
}

} // namespace duckdb
