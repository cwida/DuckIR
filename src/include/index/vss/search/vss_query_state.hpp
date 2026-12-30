#pragma once

#include "index/vss/vss_index.hpp"

#include "pdx/ivf_searcher.hpp"

namespace duckdb {

// The search for the K nearest rows of one query vector.
struct VSSQueryState {
	VSSQueryState(const idx_t limit, const bool is_parallel) : limit(limit), heap(is_parallel) {
	}

	// The scan or join owns both query buffers until ClearQuery.
	void SetQuery(const VSSIndex &index, const float *preprocessed_query_embedding, const float *normalized_query,
	              const bool use_sketches = true) {
		query = preprocessed_query_embedding;
		ranking_query = index.EncodeQueryForRanking(query, normalized_query);
		sketch_query_table = use_sketches ? index.CreateSketchQueryTable(query) : nullptr;
		saq_query = index.CreateSAQQuery(query, normalized_query);
		heap.Clear();
	}

	// Drops what refers to the index, before the search guard goes.
	void ClearQuery() {
		cursors.clear();
		saq_query.reset();
		sketch_query_table.reset();
		ranking_query.reset();
		query = nullptr;
	}

	// Filtered by passing_row_ids or by a shared evaluator, if any.
	std::unique_ptr<PDX::IIterativeSearch> BeginSearch(const PDX::IPDXIndex &mirror,
	                                                   const std::vector<size_t> *const passing_row_ids,
	                                                   const PDX::ClustersAccessOrder *const order = nullptr,
	                                                   const PDX::PredicateEvaluator *const evaluator = nullptr) {
		const auto k = static_cast<uint32_t>(limit);
		if (evaluator) {
			return mirror.BeginIterativeSearchWithSharedEvaluator(
			    query, k, heap, *evaluator, /*is_query_transformed=*/true, order, ranking_query.get(),
			    sketch_query_table.get(), saq_query.get());
		}
		return mirror.BeginIterativeSearch(query, k, heap, passing_row_ids, /*is_query_transformed=*/true, order,
		                                   ranking_query.get(), sketch_query_table.get(), saq_query.get());
	}

	const idx_t limit;
	// The preprocessed query, and its encodings shared by the searches of all mirrors.
	const float *query = nullptr;
	unique_ptr<PDX::CentroidRankingQuery> ranking_query;
	unique_ptr<PDX::ClusterSketchQueryTable> sketch_query_table;
	unique_ptr<PDX::SAQQuery> saq_query;
	PDX::TopKHeap heap;
	std::vector<std::unique_ptr<PDX::IIterativeSearch>> cursors;
};

} // namespace duckdb
