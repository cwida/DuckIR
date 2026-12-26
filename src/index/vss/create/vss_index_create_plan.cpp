#include "duckdb/planner/operator/logical_create_index.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

#include "duckdb/parser/parsed_data/create_index_info.hpp"

#include "duckdb/execution/operator/projection/physical_projection.hpp"
#include "duckdb/execution/operator/filter/physical_filter.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_index_options.hpp"
#include "index/vss/create/vss_index_create.hpp"
#include "index/vss/vss_qvec8.hpp"

namespace duckdb {

PhysicalOperator &VSSIndex::CreatePlan(PlanIndexInput &input) {
	auto &create_index = input.op;
	auto &planner = input.planner;

	if (create_index.expressions.size() != 1) {
		throw BinderException("DuckIR VSS indexes can only be created over a single column of keys.");
	}
	// Syncs read the column itself, not the expression: an expression key would mix the values of both.
	if (create_index.unbound_expressions[0]->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) {
		throw BinderException("DuckIR VSS index keys must be a FLOAT[N] or QVEC8(N) column, not an expression: store "
		                      "the expression's result in a FLOAT[N] or QVEC8(N) column and index that column");
	}
	const auto &arr_type = create_index.expressions[0]->GetReturnType();
	if (!QVec8Type::Is(arr_type)) {
		if (arr_type.id() != LogicalTypeId::ARRAY) {
			throw BinderException("DuckIR VSS index keys must be of type FLOAT[N] or QVEC8(N)");
		}
		const auto &child_type = ArrayType::GetChildType(arr_type);
		if (child_type.id() != LogicalTypeId::FLOAT) {
			throw BinderException("DuckIR VSS index key type must be FLOAT");
		}
	}

	const auto arr_dims = GetEmbeddingDimensions(arr_type);
	if (arr_dims > PDX::PDX_MAX_DIMS) {
		throw BinderException(
		    "DuckIR VSS index FLOAT array length (i.e., dimensions) must be less than or equal to %d, got %d",
		    PDX::PDX_MAX_DIMS, arr_dims);
	}

	VSSIndexOptions::Validate(create_index.info->options, arr_dims);
	const auto lean = create_index.info->options.find(VSSIndexOptions::LEAN);
	if (lean != create_index.info->options.end() && lean->second.GetValue<bool>()) {
		const auto quantization = create_index.info->options.find(VSSIndexOptions::QUANTIZATION);
		if (!QVec8Type::Is(arr_type) || arr_dims < PDX::SAQ_MIN_DIMENSIONS ||
		    (quantization != create_index.info->options.end() &&
		     !StringUtil::CIEquals(quantization->second.ToString(), "u4"))) {
			throw BinderException("DuckIR VSS index option 'lean' needs quantization 'u4' on a QVEC8(N) column with "
			                      "N at least %d",
			                      PDX::SAQ_MIN_DIMENSIONS);
		}
	}

	// Projection to execute expressions on the key columns
	vector<LogicalType> new_column_types;
	vector<unique_ptr<Expression>> select_list;
	for (auto &expression : create_index.expressions) {
		new_column_types.push_back(expression->GetReturnType());
		select_list.push_back(std::move(expression));
	}
	new_column_types.emplace_back(LogicalType::ROW_TYPE);
	select_list.push_back(
	    make_uniq<BoundReferenceExpression>(LogicalType::ROW_TYPE, create_index.info->scan_types.size() - 1));

	const auto table_scan_cardinality = input.table_scan.estimated_cardinality;

	auto &projection =
	    planner.Make<PhysicalProjection>(new_column_types, std::move(select_list), table_scan_cardinality);
	projection.children.push_back(input.table_scan);

	// Filter operator for IS_NOT_NULL on each key column
	vector<LogicalType> filter_types;
	vector<unique_ptr<Expression>> filter_select_list;

	for (idx_t i = 0; i < new_column_types.size() - 1; i++) {
		filter_types.push_back(new_column_types[i]);
		auto is_not_null_expr =
		    make_uniq<BoundOperatorExpression>(ExpressionType::OPERATOR_IS_NOT_NULL, LogicalType::BOOLEAN);
		auto bound_ref = make_uniq<BoundReferenceExpression>(new_column_types[i], i);
		is_not_null_expr->GetChildrenMutable().push_back(std::move(bound_ref));
		filter_select_list.push_back(std::move(is_not_null_expr));
	}

	auto &null_filter =
	    planner.Make<PhysicalFilter>(std::move(filter_types), std::move(filter_select_list), table_scan_cardinality);
	null_filter.types.emplace_back(LogicalType::ROW_TYPE);
	null_filter.children.push_back(projection);

	// CREATE INDEX emits no rows. The cardinality of its source pipeline is that pipeline's weight in the query's
	// progress, and the plan's root takes the cardinality of the logical operator.
	create_index.estimated_cardinality = 0;
	auto &physical_create_index = planner.Make<PhysicalCreateVSSIndex>(
	    create_index.types, create_index.table, create_index.info->column_ids, std::move(create_index.info),
	    std::move(create_index.unbound_expressions), create_index.estimated_cardinality);
	physical_create_index.children.push_back(null_filter);
	return physical_create_index;
}

} // namespace duckdb
