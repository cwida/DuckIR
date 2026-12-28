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
#include "duckdb/planner/operator/logical_alter.hpp"
#include "duckdb/planner/operator/logical_create_table.hpp"
#include "duckdb/planner/parsed_data/bound_create_table_info.hpp"
#include "pdx/quantizers/lvq.hpp"
#include "superkmeans/pdx/fht_block_rotator.h"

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

const uint8_t *QVec8Type::GetRecord(const string_t &value, const idx_t num_dimensions) {
	const auto record_size = PDX::LVQ8RecordHeader::GetRecordSizeInBytes(num_dimensions);
	if (value.GetSize() != record_size) {
		throw InvalidInputException("A %s(%llu) holds %llu bytes, not %llu", NAME, num_dimensions, record_size,
		                            value.GetSize());
	}
	return const_data_ptr_cast(value.GetData());
}

// Matches every QVEC8(N) in the cast map: a type without extension info equals one with any
static LogicalType AnyQVec8() {
	return LogicalType(LogicalTypeId::BLOB).WithAlias(QVec8Type::NAME);
}

//------------------------------------------------------------------------------
// Codec
//------------------------------------------------------------------------------

static bool IsRotated(const idx_t num_dimensions) {
	return num_dimensions >= skmeans::FHT_BLOCK_MIN_DIMS && num_dimensions <= skmeans::FHT_BLOCK_MAX_DIMS &&
	       num_dimensions % skmeans::FHT_BLOCK_DIM_MULTIPLE == 0;
}

// The rotation's signs: splitmix64 from a fixed seed. Stored codes depend on them, so this must never change.
static std::vector<uint8_t> RotationSigns(const idx_t num_dimensions) {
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

QVec8Codec::QVec8Codec(const idx_t num_dimensions_p) : num_dimensions(num_dimensions_p), quantizer(num_dimensions_p) {
	if (IsRotated(num_dimensions)) {
		rotator =
		    make_uniq<skmeans::FhtBlockRotator>(static_cast<uint32_t>(num_dimensions), RotationSigns(num_dimensions));
		rotated = make_unsafe_uniq_array<float>(num_dimensions);
	}
}

QVec8Codec::~QVec8Codec() = default;

void QVec8Codec::Encode(const float *vector, uint8_t *record) {
	if (rotator) {
		rotator->Rotate(vector, rotated.get(), 1);
		vector = rotated.get();
	}
	quantizer.QuantizeEmbeddingToRecord(vector, record);
}

void QVec8Codec::Decode(const uint8_t *record, float *output) const {
	quantizer.DequantizeEmbedding(PDX::LVQ8RecordHeader::GetCodes(record), PDX::LVQ8RecordHeader::Read(record).params,
	                              output);
	if (rotator) {
		rotator->Unrotate(output, output, 1);
	}
}

void QVec8Codec::Rotate(const float *vector, float *output) const {
	if (rotator) {
		rotator->Rotate(vector, output, 1);
	} else if (output != vector) {
		memcpy(output, vector, num_dimensions * sizeof(float));
	}
}

//------------------------------------------------------------------------------
// Reader
//------------------------------------------------------------------------------

QVec8VectorReader::QVec8VectorReader(Vector &vector) : codec(QVec8Type::GetNumDimensions(vector.GetType())) {
	vector.ToUnifiedFormat(format);
	records = UnifiedVectorFormat::GetData<string_t>(format);
}

const uint8_t *QVec8VectorReader::GetRecord(const idx_t row) const {
	const auto idx = format.sel->get_index(row);
	if (!format.validity.RowIsValid(idx)) {
		return nullptr;
	}
	return QVec8Type::GetRecord(records[idx], codec.num_dimensions);
}

bool QVec8VectorReader::Dequantize(const idx_t row, float *output) const {
	const auto record = GetRecord(row);
	if (!record) {
		return false;
	}
	codec.Decode(record, output);
	return true;
}

static LogicalType BindQVec8Type(BindLogicalTypeInput &input) {
	const auto num_dimensions = input.modifiers[0].GetValue().GetValue<int64_t>();
	if (num_dimensions < 1 || num_dimensions > QVec8Type::MAX_DIMENSIONS) {
		throw BinderException(input.GetLocation(0), "%s dimensions must be between 1 and %lld", QVec8Type::NAME,
		                      QVec8Type::MAX_DIMENSIONS);
	}
	return QVec8Type::Get(static_cast<idx_t>(num_dimensions));
}

//------------------------------------------------------------------------------
// Casts: FLOAT[N] <-> QVEC8(N)
//------------------------------------------------------------------------------

// Every row gets its own parameters, as in PDX's LVQ8: base the minimum, step the range / 255
static bool QuantizeCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto num_dimensions = QVec8Type::GetNumDimensions(result.GetType());
	UnifiedVectorFormat input_format;
	source.ToUnifiedFormat(input_format);
	auto &child = ArrayVector::GetChild(source);
	const auto values = FlatVector::GetData<float>(child);
	const auto &child_validity = FlatVector::Validity(child);
	auto records = FlatVector::GetDataMutable<string_t>(result);
	QVec8Codec codec(num_dimensions);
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
		auto record = StringVector::EmptyString(result, PDX::LVQ8RecordHeader::GetRecordSizeInBytes(num_dimensions));
		const auto record_data = data_ptr_cast(record.GetDataWriteable());
		if (!error) {
			codec.Encode(row_values, record_data);
			if (!std::isfinite(PDX::LVQ8RecordHeader::Read(record_data).params.quantization_step)) {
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
	const QVec8VectorReader reader(source);
	auto output = FlatVector::GetDataMutable<float>(ArrayVector::GetChildMutable(result));
	for (idx_t i = 0; i < count; i++) {
		if (!reader.Dequantize(i, output + i * reader.codec.num_dimensions)) {
			FlatVector::SetNull(result, i, true);
		}
	}
	return true;
}

// The other side of the cast must be FLOAT[N]
static void CheckFloatArray(BindCastInput &input, const LogicalType &source, const LogicalType &target,
                            const LogicalType &array, const LogicalType &qvec8) {
	if (array != LogicalType::ARRAY(LogicalType::FLOAT, QVec8Type::GetNumDimensions(qvec8))) {
		throw BinderException(input.query_location, "Cannot cast %s to %s: a %s casts only to and from %s",
		                      source.ToString(), target.ToString(), qvec8.ToString(),
		                      LogicalType::ARRAY(LogicalType::FLOAT, QVec8Type::GetNumDimensions(qvec8)).ToString());
	}
}

static BoundCastInfo BindToQVec8Cast(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	if (!QVec8Type::Is(target)) {
		return BoundCastInfo(nullptr);
	}
	CheckFloatArray(input, source, target, source, target);
	return BoundCastInfo(QuantizeCast);
}

static BoundCastInfo BindFromQVec8Cast(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	if (!QVec8Type::Is(source)) {
		return BoundCastInfo(nullptr);
	}
	CheckFloatArray(input, source, target, target, source);
	return BoundCastInfo(DequantizeCast);
}

//------------------------------------------------------------------------------
// Casts: BLOB -> QVEC8(N), and QVEC8(M) -> QVEC8(N)
//------------------------------------------------------------------------------

// A BLOB becomes a QVEC8(N) as is, if it has the size of one
static bool CheckRecordCast(Vector &source, Vector &result, idx_t count, CastParameters &parameters) {
	const auto record_size = PDX::LVQ8RecordHeader::GetRecordSizeInBytes(QVec8Type::GetNumDimensions(result.GetType()));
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
	// QVEC8 into the overloads that read a BLOB as float32 values. A QVEC8 casts to a BLOB as is; a BLOB, or a QVEC8 of
	// other dimensions, casts to one only if it has the size of one.
	const auto any_qvec8 = AnyQVec8();
	const auto any_array = LogicalType::ARRAY(LogicalType::ANY, optional_idx());
	loader.RegisterCastFunction(any_array, any_qvec8, BindToQVec8Cast, -1);
	loader.RegisterCastFunction(any_qvec8, any_array, BindFromQVec8Cast, -1);
	loader.RegisterCastFunction(LogicalType::BLOB, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, any_qvec8, BindToQVec8FromBlobCast, -1);
	loader.RegisterCastFunction(any_qvec8, LogicalType(LogicalTypeId::BLOB),
	                            BoundCastInfo(DefaultCasts::ReinterpretCast), -1);

	OptimizerExtension storage;
	storage.pre_optimize_function = StoreQVec8ColumnsUncompressed;
	OptimizerExtension::Register(loader.GetDatabaseInstance().config, std::move(storage));
}

void VSSModule::RegisterQVec8(ExtensionLoader &loader) {
	QVec8Type::Register(loader);
}

} // namespace duckdb
