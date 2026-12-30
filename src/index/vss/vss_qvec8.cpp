#include "index/vss/vss_qvec8.hpp"
#include "index/vss/vss_module.hpp"

#include "duckdb/common/extension_type_info.hpp"
#include "duckdb/common/operator/cast_operators.hpp"
#include "duckdb/common/vector/array_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "duckdb/common/vector/unified_vector_format.hpp"
#include "duckdb/common/vector_operations/unary_executor.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/function/cast/cast_function_set.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/function/type_constructor.hpp"
#include "duckdb/optimizer/optimizer_extension.hpp"
#include "duckdb/parser/parsed_data/alter_table_info.hpp"
#include "duckdb/planner/operator/logical_alter.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/parsed_data/bound_create_table_info.hpp"

namespace duckdb {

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

PDX::LVQRecord QVec8Type::GetRecord(const string_t &value, const idx_t num_dimensions) {
	const auto record_size = PDX::LVQRecord::GetRecordSize(num_dimensions);
	if (value.GetSize() != record_size) {
		throw InvalidInputException("A %s(%llu) holds %llu bytes, not %llu", NAME, num_dimensions, record_size,
		                            value.GetSize());
	}
	return PDX::LVQRecord(const_data_ptr_cast(value.GetData()));
}

static LogicalType BindQVec8Type(BindLogicalTypeInput &input) {
	const auto num_dimensions = input.modifiers[0].GetValue().GetValue<int64_t>();
	if (num_dimensions < 1 || static_cast<idx_t>(num_dimensions) > ArrayType::MAX_ARRAY_SIZE) {
		throw BinderException(input.GetLocation(0), "%s dimensions must be between 1 and %llu", QVec8Type::NAME,
		                      ArrayType::MAX_ARRAY_SIZE);
	}
	return QVec8Type::Get(static_cast<idx_t>(num_dimensions));
}

static bool QuantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());
	UnifiedVectorFormat input_format;
	source.ToUnifiedFormat(input_format);
	auto &child = ArrayVector::GetChild(source);
	const auto values = FlatVector::GetData<float>(child);
	const auto &child_validity = FlatVector::Validity(child);
	auto records = FlatVector::GetDataMutable<string_t>(result);
	PDX::LVQ8Codec codec(num_dimensions);
	bool all_ok = true;
	for (idx_t i = 0; i < count; i++) {
		const auto idx = input_format.sel->get_index(i);
		if (!input_format.validity.RowIsValid(idx)) {
			FlatVector::SetNull(result, i, true);
			continue;
		}
		const auto row_values = values + idx * num_dimensions;
		const char *error = nullptr;
		for (idx_t d = 0; d < num_dimensions && !error; d++) {
			if (!child_validity.RowIsValid(idx * num_dimensions + d)) {
				error = "the array has a NULL element";
			} else if (!std::isfinite(row_values[d])) {
				error = "the array has a NaN or infinite element";
			}
		}
		auto record = StringVector::EmptyString(result, PDX::LVQRecord::GetRecordSize(num_dimensions));
		const auto record_data = data_ptr_cast(record.GetDataWriteable());
		if (!error) {
			const auto params = codec.Encode(row_values, record_data);
			if (!std::isfinite(params.quantization_step)) {
				error = "the range of the values is too large for FLOAT";
			}
		}
		if (error) {
			HandleCastError::AssignError(StringUtil::Format("Cannot cast to %s: %s", QVec8Type::NAME, error),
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

static bool DequantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const PDX::LVQ8Codec codec(QVec8Type::GetNumDimensions(source.GetType()));
	UnifiedVectorFormat format;
	source.ToUnifiedFormat(format);
	const auto records = format.GetData<string_t>();
	auto output = FlatVector::GetDataMutable<float>(ArrayVector::GetChildMutable(result));
	for (idx_t i = 0; i < count; i++) {
		const auto idx = format.sel->get_index(i);
		if (format.validity.RowIsValid(idx)) {
			codec.Decode(QVec8Type::GetRecord(records[idx], codec.num_dimensions), output + i * codec.num_dimensions);
		} else {
			FlatVector::SetNull(result, i, true);
		}
	}
	return true;
}

static bool StringToQVec8Cast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());
	Vector values(LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions), count);
	const auto parsed =
	    VectorOperations::DefaultTryCast(source, values, count, parameters.error_message, parameters.strict);
	return QuantizeCast(values, result, count, parameters) && parsed;
}

static bool QVec8ToStringCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto num_dimensions = QVec8Type::GetNumDimensions(source.GetType());
	Vector values(LogicalType::ARRAY(LogicalType::FLOAT, num_dimensions), count);
	DequantizeCast(source, values, count, parameters);
	return VectorOperations::DefaultTryCast(values, result, count, parameters.error_message, parameters.strict);
}

static BoundCastInfo CheckFloatArray(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	const bool encode = source.id() == LogicalTypeId::ARRAY;
	const auto &qvec8 = encode ? target : source;
	if (!QVec8Type::Is(qvec8)) {
		return BoundCastInfo(nullptr);
	}
	const auto expected = LogicalType::ARRAY(LogicalType::FLOAT, QVec8Type::GetNumDimensions(qvec8));
	if ((encode ? source : target) != expected) {
		throw BinderException(input.query_location, "Cannot cast %s to %s: a %s casts only to and from %s",
		                      source.ToString(), target.ToString(), qvec8.ToString(), expected.ToString());
	}
	return BoundCastInfo(encode ? QuantizeCast : DequantizeCast);
}

// A BLOB becomes a QVEC8(N) as is, if it has the size of one
static bool CheckRecordCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto record_size = PDX::LVQRecord::GetRecordSize(QVec8Type::GetNumDimensions(result.GetType()));
	bool all_ok = true;
	UnaryExecutor::Execute<string_t, string_t>(source, result, count, [&](string_t blob) -> optional<string_t> {
		if (blob.GetSize() == record_size) {
			return blob;
		}
		HandleCastError::AssignError(StringUtil::Format("Cannot cast a BLOB of %llu bytes to %s, which holds %llu",
		                                                blob.GetSize(), result.GetType().ToString(), record_size),
		                             parameters);
		all_ok = false;
		return nullopt;
	});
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

// QVEC8 codes compress poorly. Avoid decompression at each random fetch unless the user chose a compression.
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

void VSSModule::RegisterQVec8(ExtensionLoader &loader) {
	const auto name = QVec8Type::NAME;
	TypeConstructorSet constructors {Identifier(name)};
	auto signature = TypeConstructor::Signature();
	signature.AddParameter("dimensions", LogicalType::BIGINT);
	constructors.AddFunction(TypeConstructor(Identifier(name), std::move(signature), BindQVec8Type));
	loader.RegisterType(name, QVec8Type::Get(1), std::move(constructors));

	// Match any dimension in the cast map. Keep casts explicit so QVEC8 cannot bind as a float32 BLOB.
	const auto any_qvec8 = LogicalType(LogicalTypeId::BLOB).WithAlias(name);
	const auto any_array = LogicalType::ARRAY(LogicalType::ANY, optional_idx());
	loader.RegisterCastFunction(LogicalType::VARCHAR, any_qvec8, BoundCastInfo(StringToQVec8Cast), -1);
	loader.RegisterCastFunction(any_qvec8, LogicalType::VARCHAR, BoundCastInfo(QVec8ToStringCast), -1);
	loader.RegisterCastFunction(any_array, any_qvec8, CheckFloatArray, -1);
	loader.RegisterCastFunction(any_qvec8, any_array, CheckFloatArray, -1);
	loader.RegisterCastFunction(LogicalType::BLOB, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, LogicalType(LogicalTypeId::BLOB),
	                            BoundCastInfo(DefaultCasts::ReinterpretCast), -1);

	OptimizerExtension storage;
	storage.pre_optimize_function = StoreQVec8ColumnsUncompressed;
	OptimizerExtension::Register(loader.GetDatabaseInstance().config, std::move(storage));
}

} // namespace duckdb
