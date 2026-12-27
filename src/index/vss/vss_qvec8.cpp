#include "index/vss/vss_qvec8.hpp"
#include "index/vss/vss_module.hpp"

#include "duckdb/common/extension_type_info.hpp"
#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/function/type_constructor.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parser/parsed_data/alter_table_info.hpp"
#include "duckdb/parser/parsed_data/create_scalar_function_info.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/operator/logical_alter.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/parsed_data/bound_create_table_info.hpp"
#include "pdx/quantizers/lvq.hpp"
#include "superkmeans/pdx/fht_block_rotator.h"

#include <limits>

namespace duckdb {

//------------------------------------------------------------------------------
// Type
//------------------------------------------------------------------------------

LogicalType QVec8Type::Get(const idx_t num_dimensions) {
	auto extension_info = make_uniq<ExtensionTypeInfo>();
	extension_info->modifiers.emplace_back(Value::BIGINT(NumericCast<int64_t>(num_dimensions)));
	return LogicalType(LogicalTypeId::BLOB).WithAlias(NAME).WithExtensionInfo(std::move(extension_info));
}

bool QVec8Type::Is(const LogicalType &type) {
	return type.id() == LogicalTypeId::BLOB && type.GetAlias() == NAME;
}

idx_t QVec8Type::GetNumDimensions(const LogicalType &type) {
	D_ASSERT(Is(type) && type.HasExtensionInfo());
	return type.GetExtensionInfo()->modifiers[0].value.GetValue<idx_t>();
}

idx_t QVec8Type::GetRecordSize(const idx_t num_dimensions) {
	return PDX::LVQ8RecordHeader::GetRecordSizeInBytes(num_dimensions);
}

// Matches every QVEC8(N) in the cast map: a type without extension info equals one with any
static LogicalType AnyQVec8() {
	return LogicalType(LogicalTypeId::BLOB).WithAlias(QVec8Type::NAME);
}

//------------------------------------------------------------------------------
// Rotation
//------------------------------------------------------------------------------

struct QVec8Rotation::Rotator {
	skmeans::FhtBlockRotator fht;
};

bool QVec8Rotation::IsRotated(const idx_t num_dimensions) {
	return num_dimensions >= skmeans::FHT_BLOCK_MIN_DIMS && num_dimensions <= skmeans::FHT_BLOCK_MAX_DIMS &&
	       num_dimensions % skmeans::FHT_BLOCK_DIM_MULTIPLE == 0;
}

// The rotation's signs: splitmix64 from a fixed seed. Stored codes depend on them, so this must never change.
static std::vector<uint8_t> QVec8RotationSigns(const idx_t num_dimensions) {
	std::vector<uint8_t> signs(skmeans::FhtBlockRotator::PackedSignsSize(static_cast<uint32_t>(num_dimensions)));
	uint64_t state = 0x5145564338ULL; // "QVEC8"
	for (auto &byte : signs) {
		state += 0x9E3779B97F4A7C15ULL;
		uint64_t z = state;
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
		z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
		byte = static_cast<uint8_t>(z ^ (z >> 31));
	}
	return signs;
}

QVec8Rotation::QVec8Rotation(const idx_t num_dimensions)
    : rotator(new Rotator {
          skmeans::FhtBlockRotator(static_cast<uint32_t>(num_dimensions), QVec8RotationSigns(num_dimensions))}) {
}

QVec8Rotation::~QVec8Rotation() = default;

unique_ptr<QVec8Rotation> QVec8Rotation::Create(const idx_t num_dimensions) {
	if (!IsRotated(num_dimensions)) {
		return nullptr;
	}
	return unique_ptr<QVec8Rotation>(new QVec8Rotation(num_dimensions));
}

void QVec8Rotation::Rotate(const float *input, float *output) const {
	rotator->fht.Rotate(input, output, 1);
}

void QVec8Rotation::Unrotate(const float *input, float *output) const {
	rotator->fht.Unrotate(input, output, 1);
}

//------------------------------------------------------------------------------
// Reader
//------------------------------------------------------------------------------

QVec8Row QVec8Row::Read(const string_t &record, const idx_t num_dimensions) {
	if (record.GetSize() != QVec8Type::GetRecordSize(num_dimensions)) {
		throw InvalidInputException("A %s(%llu) holds %llu bytes, not %llu", QVec8Type::NAME, num_dimensions,
		                            QVec8Type::GetRecordSize(num_dimensions), record.GetSize());
	}
	const auto data = const_data_ptr_cast(record.GetData());
	const auto header = PDX::LVQ8RecordHeader::Read(data);
	return {header.params.quantization_base, header.params.quantization_step, header.params.dequantized_squared_norm,
	        header.codes_sum, PDX::LVQ8RecordHeader::GetCodes(data)};
}

QVec8VectorReader::QVec8VectorReader(Vector &vector) : num_dimensions(QVec8Type::GetNumDimensions(vector.GetType())) {
	vector.ToUnifiedFormat(format);
	records = UnifiedVectorFormat::GetData<string_t>(format);
	rotation = QVec8Rotation::Create(num_dimensions);
}

bool QVec8VectorReader::Dequantize(const idx_t row, float *output) const {
	QVec8Row qvec8_row;
	if (!GetRow(row, qvec8_row)) {
		return false;
	}
	DequantizeCodes(qvec8_row.base, qvec8_row.step, qvec8_row.codes, num_dimensions, output);
	if (rotation) {
		rotation->Unrotate(output, output);
	}
	return true;
}

bool QVec8VectorReader::GetRow(const idx_t row, QVec8Row &output) const {
	const auto idx = format.sel->get_index(row);
	if (!format.validity.RowIsValid(idx)) {
		return false;
	}
	output = QVec8Row::Read(records[idx], num_dimensions);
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

// Keeps the struct_extract overload behind DuckDB's own: it binds only when no other overload does
static constexpr idx_t QVEC8_EXTRACT_CAST_SCORE = 1000;

// Checks one row of a FLOAT[N] vector: no NULL and no non-finite element
static bool CheckRow(const float *values, const ValidityMask &child_validity, const idx_t offset,
                     const idx_t num_dimensions, string &error) {
	for (idx_t i = 0; i < num_dimensions; i++) {
		if (!child_validity.RowIsValid(offset + i)) {
			error = StringUtil::Format("Cannot cast to %s: the array has a NULL element", QVec8Type::NAME);
			return false;
		}
		if (!std::isfinite(values[i])) {
			error = StringUtil::Format("Cannot cast to %s: the array has a NaN or infinite element", QVec8Type::NAME);
			return false;
		}
	}
	return true;
}

// The sum of a row's codes. At most 255 * ArrayType::MAX_ARRAY_SIZE, so it fits an INTEGER.
static int32_t CodeSum(const uint8_t *codes, const idx_t num_dimensions) {
	int32_t sum = 0;
	for (idx_t i = 0; i < num_dimensions; i++) {
		sum += codes[i];
	}
	return sum;
}

// The squared norm of the values a row's codes decode to
static float DequantizedSquaredNorm(const float base, const float step, const uint8_t *codes,
                                    const idx_t num_dimensions) {
	float squared_norm = 0;
	for (idx_t i = 0; i < num_dimensions; i++) {
		const float value = base + step * static_cast<float>(codes[i]);
		squared_norm += value * value;
	}
	return squared_norm;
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

static bool QuantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	auto &cast_data = parameters.cast_data->Cast<QVec8CastData>();
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());

	bool all_ok = true;
	unique_ptr<Vector> float_arrays;
	Vector *input = &source;
	if (cast_data.child_cast) {
		float_arrays = make_uniq<Vector>(LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions), count);
		CastParameters child_parameters(parameters, cast_data.child_cast->GetCastData(), parameters.local_state);
		all_ok = cast_data.child_cast->Cast(source, *float_arrays, count, child_parameters);
		input = float_arrays.get();
	}

	UnifiedVectorFormat input_format;
	input->ToUnifiedFormat(input_format);
	auto &child = ArrayVector::GetChild(*input);
	const auto values = FlatVector::GetData<float>(child);
	const auto &child_validity = FlatVector::Validity(child);

	const auto record_size = QVec8Type::GetRecordSize(num_dimensions);
	auto records = FlatVector::GetDataMutable<string_t>(result);

	// Every row gets its own parameters, as in PDX's LVQ8: base the minimum, step the range / 255
	const PDX::LVQQuantizer<8> quantizer(num_dimensions);
	const auto rotation = QVec8Rotation::Create(num_dimensions);
	auto rotated = make_unsafe_uniq_array<float>(rotation ? num_dimensions : 1);
	for (idx_t i = 0; i < count; i++) {
		const auto idx = input_format.sel->get_index(i);
		if (!input_format.validity.RowIsValid(idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		const auto row_values = values + idx * num_dimensions;
		string error;
		if (!CheckRow(row_values, child_validity, idx * num_dimensions, num_dimensions, error)) {
			HandleCastError::AssignError(error, parameters);
			FlatVector::SetNull(result, i, true);
			all_ok = false;
			continue;
		}
		const float *quantized_values = row_values;
		if (rotation) {
			rotation->Rotate(row_values, rotated.get());
			quantized_values = rotated.get();
		}
		auto record = StringVector::EmptyString(result, record_size);
		const auto record_data = data_ptr_cast(record.GetDataWriteable());
		quantizer.QuantizeEmbeddingToRecord(quantized_values, record_data);
		if (!std::isfinite(PDX::LVQ8RecordHeader::Read(record_data).params.quantization_step)) {
			HandleCastError::AssignError(
			    StringUtil::Format("Cannot cast to %s: the range of the values is too large for FLOAT",
			                       QVec8Type::NAME),
			    parameters);
			FlatVector::SetNull(result, i, true);
			all_ok = false;
			continue;
		}
		record.Finalize();
		records[i] = record;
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
	return BoundCastInfo(QuantizeCast, make_uniq<QVec8CastData>(std::move(child_cast)), InitChildCastState);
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

	const auto record_size = QVec8Type::GetRecordSize(num_dimensions);
	auto records = FlatVector::GetDataMutable<string_t>(result);

	const auto rotation = QVec8Rotation::Create(num_dimensions);
	auto rotated = make_unsafe_uniq_array<float>(rotation ? num_dimensions : 1);
	for (idx_t i = 0; i < count; i++) {
		const auto idx = array_format.sel->get_index(i);
		const auto base_idx = base_format.sel->get_index(i);
		const auto step_idx = step_format.sel->get_index(i);
		if (!array_format.validity.RowIsValid(idx) || !base_format.validity.RowIsValid(base_idx) ||
		    !step_format.validity.RowIsValid(step_idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		const float base = input_bases[base_idx];
		const float step = input_steps[step_idx];
		if (!std::isfinite(base) || !std::isfinite(step) || step < 0) {
			throw InvalidInputException("duckir_quantize: base must be finite, and step finite and not negative");
		}
		const auto row_values = values + idx * num_dimensions;
		string error;
		if (!CheckRow(row_values, child_validity, idx * num_dimensions, num_dimensions, error)) {
			throw InvalidInputException(error);
		}
		const float *quantized_values = row_values;
		if (rotation) {
			rotation->Rotate(row_values, rotated.get());
			quantized_values = rotated.get();
		}
		const float inverse_step = InverseStep(step);
		auto record = StringVector::EmptyString(result, record_size);
		const auto record_data = data_ptr_cast(record.GetDataWriteable());
		const auto row_codes = PDX::LVQ8RecordHeader::GetCodes(record_data);
		for (idx_t d = 0; d < num_dimensions; d++) {
			row_codes[d] = QuantizeToCode(quantized_values[d], base, inverse_step);
		}
		const PDX::LVQ8RecordHeader header {{base, step, DequantizedSquaredNorm(base, step, row_codes, num_dimensions)},
		                                    CodeSum(row_codes, num_dimensions)};
		header.Write(record_data);
		record.Finalize();
		records[i] = record;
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
// Casts: BLOB -> QVEC8(N), and QVEC8(M) -> QVEC8(N)
//------------------------------------------------------------------------------

// A BLOB becomes a QVEC8(N) as is, if it has the size of one
static bool CheckRecordCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());
	const auto record_size = QVec8Type::GetRecordSize(num_dimensions);
	UnifiedVectorFormat format;
	source.ToUnifiedFormat(format);
	const auto blobs = UnifiedVectorFormat::GetData<string_t>(format);
	auto records = FlatVector::GetDataMutable<string_t>(result);
	bool all_ok = true;
	for (idx_t i = 0; i < count; i++) {
		const auto idx = format.sel->get_index(i);
		if (!format.validity.RowIsValid(idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		if (blobs[idx].GetSize() != record_size) {
			HandleCastError::AssignError(StringUtil::Format("Cannot cast a BLOB of %llu bytes to %s, which holds %llu",
			                                                blobs[idx].GetSize(), result.GetType().ToString(),
			                                                record_size),
			                             parameters);
			FlatVector::SetNull(result, i, true);
			all_ok = false;
			continue;
		}
		records[i] = blobs[idx];
	}
	StringVector::AddHeapReference(result, source);
	return all_ok;
}

static BoundCastInfo BindToQVec8FromBlobCast(BindCastInput &input, const LogicalType &source,
                                             const LogicalType &target) {
	if (!QVec8Type::Is(target)) {
		return BoundCastInfo(nullptr);
	}
	if (QVec8Type::Is(source) && QVec8Type::GetNumDimensions(source) != QVec8Type::GetNumDimensions(target)) {
		throw BinderException(input.query_location, "Cannot cast %s to %s: their dimensions differ", source.ToString(),
		                      target.ToString());
	}
	return BoundCastInfo(CheckRecordCast);
}

//------------------------------------------------------------------------------
// struct_extract(QVEC8(N), 'base' | 'step' | 'squared_norm' | 'code_sum' | 'codes'), so that qv.base works
//------------------------------------------------------------------------------

enum class QVec8Field : uint8_t { BASE, STEP, SQUARED_NORM, CODE_SUM, CODES };
static constexpr const char *QVEC8_FIELD_NAMES[] = {"base", "step", "squared_norm", "code_sum", "codes"};

struct QVec8ExtractBindData : public FunctionData {
	explicit QVec8ExtractBindData(QVec8Field field) : field(field) {
	}
	QVec8Field field;

	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<QVec8ExtractBindData>(field);
	}
	bool Equals(const FunctionData &other) const override {
		return field == other.Cast<QVec8ExtractBindData>().field;
	}
};

static QVec8Field ResolveQVec8Field(const LogicalType &type, const string &name) {
	for (idx_t i = 0; i <= static_cast<idx_t>(QVec8Field::CODES); i++) {
		if (StringUtil::CIEquals(QVEC8_FIELD_NAMES[i], name)) {
			return static_cast<QVec8Field>(i);
		}
	}
	throw BinderException("%s has no field \"%s\": its fields are base, step, squared_norm, code_sum and codes",
	                      type.ToString(), name);
}

static LogicalType QVec8FieldType(const LogicalType &type, const QVec8Field field) {
	switch (field) {
	case QVec8Field::BASE:
	case QVec8Field::STEP:
	case QVec8Field::SQUARED_NORM:
		return LogicalType::FLOAT;
	case QVec8Field::CODE_SUM:
		return LogicalType::INTEGER;
	case QVec8Field::CODES:
		return LogicalType::ARRAY(LogicalType::UTINYINT, QVec8Type::GetNumDimensions(type));
	}
	throw InternalException("Unknown QVEC8 field");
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
	bound_function.SetReturnType(QVec8FieldType(type, ResolveQVec8Field(type, key->GetValue<string>())));
}

static unique_ptr<FunctionData> QVec8ExtractBind(BindScalarFunctionInput &input) {
	auto &bound_function = input.GetBoundFunction();
	auto &type = bound_function.GetArguments()[0];
	const auto field = ResolveQVec8Field(type, StringValue::Get(input.GetNonNullConstant(1)));
	bound_function.SetReturnType(QVec8FieldType(type, field));
	return make_uniq<QVec8ExtractBindData>(field);
}

// Writes GET(row) for each row, NULL for a NULL row
template <class T, class GET>
static void ExtractField(const QVec8VectorReader &reader, const idx_t count, Vector &result, GET get) {
	auto output = FlatVector::GetDataMutable<T>(result);
	QVec8Row row;
	for (idx_t i = 0; i < count; i++) {
		if (!reader.GetRow(i, row)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		get(row, output[i], i);
	}
}

static void QVec8ExtractFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	const auto field = state.expr.Cast<BoundFunctionExpression>().BindInfo()->Cast<QVec8ExtractBindData>().field;
	const QVec8VectorReader reader(args.data[0]);
	const auto count = args.size();
	switch (field) {
	case QVec8Field::BASE:
		ExtractField<float>(reader, count, result, [](const QVec8Row &row, float &out, idx_t) { out = row.base; });
		break;
	case QVec8Field::STEP:
		ExtractField<float>(reader, count, result, [](const QVec8Row &row, float &out, idx_t) { out = row.step; });
		break;
	case QVec8Field::SQUARED_NORM:
		ExtractField<float>(reader, count, result,
		                    [](const QVec8Row &row, float &out, idx_t) { out = row.squared_norm; });
		break;
	case QVec8Field::CODE_SUM:
		ExtractField<int32_t>(reader, count, result,
		                      [](const QVec8Row &row, int32_t &out, idx_t) { out = row.code_sum; });
		break;
	case QVec8Field::CODES: {
		const auto n = reader.num_dimensions;
		auto codes = FlatVector::GetDataMutable<uint8_t>(ArrayVector::GetChildMutable(result));
		QVec8Row row;
		for (idx_t i = 0; i < count; i++) {
			if (!reader.GetRow(i, row)) {
				FlatVector::SetNull(result, i, true);
				continue;
			}
			memcpy(codes + i * n, row.codes, n);
		}
		break;
	}
	}
	if (args.AllConstant()) {
		result.SetVectorType(VectorType::CONSTANT_VECTOR);
	}
}

//------------------------------------------------------------------------------
// Storage: QVEC8 columns are stored uncompressed
//------------------------------------------------------------------------------

// DuckDB's string compressions (dictionary, FSST, ZSTD) find nothing to share between rows of codes, and a compressed
// row is decompressed on every fetch. So a stored column declared QVEC8 gets `USING COMPRESSION uncompressed`, which
// the table's definition keeps, unless its statement names a compression. A column that ALTER COLUMN ... TYPE turns
// into a QVEC8 keeps its compression: that statement holds no column definition.
static void StoreUncompressed(ColumnDefinition &column) {
	if (QVec8Type::Is(column.Type()) && !column.Generated() &&
	    column.CompressionType() == CompressionType::COMPRESSION_AUTO) {
		column.SetCompressionType(CompressionType::COMPRESSION_UNCOMPRESSED);
	}
}

static void StoreQVec8ColumnsUncompressed(OptimizerExtensionInput &input, unique_ptr<LogicalOperator> &plan) {
	if (plan->type == LogicalOperatorType::LOGICAL_CREATE_TABLE) {
		auto &columns = plan->Cast<LogicalCreateTable>().info->Base().columns;
		for (idx_t i = 0; i < columns.LogicalColumnCount(); i++) {
			StoreUncompressed(columns.GetColumnMutable(LogicalIndex(i)));
		}
		return;
	}
	if (plan->type != LogicalOperatorType::LOGICAL_ALTER) {
		return;
	}
	auto &alter = *plan->Cast<LogicalAlter>().info;
	if (alter.type == AlterType::ALTER_TABLE &&
	    alter.Cast<AlterTableInfo>().alter_table_type == AlterTableType::ADD_COLUMN) {
		StoreUncompressed(alter.Cast<AddColumnInfo>().new_column);
	}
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

	// Explicit casts only (cost -1), like DuckDB's rules for these type pairs: an implicit cast to BLOB would let a
	// QVEC8 into the overloads that read a BLOB as float32 values. A QVEC8 casts to a BLOB as is.
	const auto any_qvec8 = AnyQVec8();
	const auto any_array = LogicalType::ARRAY(LogicalType::ANY, optional_idx());
	const auto any_list = LogicalType::LIST(LogicalType::ANY);
	loader.RegisterCastFunction(any_array, any_qvec8, BindToQVec8Cast, -1);
	loader.RegisterCastFunction(any_list, any_qvec8, BindToQVec8Cast, -1);
	loader.RegisterCastFunction(any_qvec8, any_array, BindFromQVec8Cast, -1);
	loader.RegisterCastFunction(any_qvec8, any_list, BindFromQVec8Cast, -1);
	loader.RegisterCastFunction(LogicalType::BLOB, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, LogicalType(LogicalTypeId::BLOB),
	                            BoundCastInfo(DefaultCasts::ReinterpretCast), -1);

	OptimizerExtension storage;
	storage.pre_optimize_function = StoreQVec8ColumnsUncompressed;
	OptimizerExtension::Register(loader.GetDatabaseInstance().config, std::move(storage));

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
	    "step), clamped to [0, 255], squared_norm the squared norm of the values they decode to, and code_sum the sum "
	    "of the codes. A cast to "
	    "QVEC8(d) picks base and step for each row: its minimum, and its range / 255.";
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
