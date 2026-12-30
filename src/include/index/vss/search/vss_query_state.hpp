#pragma once

#include "index/vss/vss_index.hpp"

#include "pdx/ivf_searcher.hpp"

namespace duckdb {

// The search for the K nearest rows of one query vector.
struct VSSQueryState {
	VSSQueryState(const idx_t num_dimensions, const idx_t limit, const bool is_parallel)
	    : limit(limit), query(make_uniq_array<float>(num_dimensions)), heap(is_parallel) {
	}

	// Normalizes raw_query in place for the cosine distance.
	void SetQuery(const VSSIndex &index, float *const raw_query, const bool use_sketches = true) {
		index.PreprocessEmbeddings(raw_query, query.get(), 1);
		ranking_query = index.EncodeQueryForRanking(query.get());
		sketch_query_table = use_sketches ? index.CreateSketchQueryTable(query.get()) : nullptr;
		saq_query = index.CreateSAQQuery(query.get());
		heap.Clear();
	}

	// Drops what refers to the index, before the search guard goes.
	void ClearQuery() {
		cursors.clear();
		saq_query.reset();
		sketch_query_table.reset();
		ranking_query.reset();
	}

	// Filtered by passing_row_ids or by a shared evaluator, if any.
	std::unique_ptr<PDX::IIterativeSearch> BeginSearch(const PDX::IPDXIndex &mirror,
	                                                   const std::vector<size_t> *const passing_row_ids,
	                                                   const PDX::ClustersAccessOrder *const order = nullptr,
	                                                   const PDX::PredicateEvaluator *const evaluator = nullptr) {
		const auto k = static_cast<uint32_t>(limit);
		if (evaluator) {
			return mirror.BeginIterativeSearchWithSharedEvaluator(
			    query.get(), k, heap, *evaluator, /*is_query_transformed=*/true, order, ranking_query.get(),
			    sketch_query_table.get(), saq_query.get());
		}
		return mirror.BeginIterativeSearch(query.get(), k, heap, passing_row_ids, /*is_query_transformed=*/true, order,
		                                   ranking_query.get(), sketch_query_table.get(), saq_query.get());
	}

	// Probes more clusters until the heap holds K rows or no clusters are left.
	void ProbeUntilFull() {
		bool exhausted_clusters = false;
		while (!exhausted_clusters && heap.heap.size() < limit) {
			exhausted_clusters = true;
			for (auto &cursor : cursors) {
				if (!cursor->Done()) {
					cursor->Next(CLUSTERS_TO_PROBE_PER_FOLLOW_UP_ITERATION);
					exhausted_clusters = false;
				}
			}
		}
	}

	static constexpr idx_t CLUSTERS_TO_PROBE_PER_FOLLOW_UP_ITERATION = 5;
	const idx_t limit;
	// The preprocessed query, and its encodings shared by the searches of all mirrors.
	const unique_ptr<float[]> query;
	unique_ptr<PDX::CentroidRankingQuery> ranking_query;
	unique_ptr<PDX::ClusterSketchQueryTable> sketch_query_table;
	unique_ptr<PDX::SAQQuery> saq_query;
	PDX::TopKHeap heap;
	std::vector<std::unique_ptr<PDX::IIterativeSearch>> cursors;
};

} // namespace duckdb
