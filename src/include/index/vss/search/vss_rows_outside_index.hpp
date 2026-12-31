#pragma once

#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/storage/temporary_memory_manager.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_parallel_executor.hpp"

#include <algorithm>
#include <functional>

namespace duckdb {

// The rows that a search reads from the table because the index does not hold them.
struct VSSRowsOutsideIndex {
	static idx_t EstimateBuildBytesPerThread(const idx_t num_dimensions) {
		const idx_t chunk_bytes = STANDARD_VECTOR_SIZE * num_dimensions * sizeof(float);
		const idx_t preprocessed_embeddings_bytes = chunk_bytes;
		const idx_t flat_index_bytes = chunk_bytes;
		return chunk_bytes + preprocessed_embeddings_bytes + flat_index_bytes;
	}

	// Builds a Flat index per STANDARD_VECTOR_SIZE rows, in parallel: several threads can call on_index_built at once.
	void BuildFlatIndexes(ClientContext &context, VSSIndex &index, DataTable &table,
	                      const std::function<void(std::unique_ptr<PDX::IPDXIndex>)> &on_index_built) {
		std::sort(row_ids.begin(), row_ids.end());
		const idx_t num_indexes = (row_ids.size() + STANDARD_VECTOR_SIZE - 1) / STANDARD_VECTOR_SIZE;

		// As many threads as memory_limit allows.
		const idx_t bytes_per_thread = EstimateBuildBytesPerThread(index.GetNumDimensions());
		const auto num_threads = NumericCast<idx_t>(TaskScheduler::GetScheduler(context).NumberOfThreads());
		const auto memory = TemporaryMemoryManager::Get(context).Register(context);
		memory->SetMinimumReservation(bytes_per_thread);
		memory->SetRemainingSizeAndUpdateReservation(context, MinValue(num_threads, num_indexes) * bytes_per_thread);

		DuckDBParallelExecutor executor(context, memory->GetReservation() / bytes_per_thread);
		executor.ParallelFor(num_indexes, [&](const size_t begin, const size_t end, size_t) {
			for (idx_t i = begin; i < end; i++) {
				const idx_t first = i * STANDARD_VECTOR_SIZE;
				const auto count = MinValue<idx_t>(STANDARD_VECTOR_SIZE, row_ids.size() - first);
				on_index_built(index.BuildFlatIndex(context, table, &row_ids[first], count, GetFirstHeapId() + first));
			}
		});
	}

	// The top-k heap has 32-bit ids: these rows get the last ones, by position in row_ids.
	idx_t GetFirstHeapId() const {
		return NumericLimits<uint32_t>::Maximum() - row_ids.size();
	}

	bool HasHeapId(const uint32_t heap_id) const {
		return heap_id >= GetFirstHeapId();
	}

	row_t GetRowId(const uint32_t heap_id) const {
		return row_ids[heap_id - GetFirstHeapId()];
	}

	vector<row_t> row_ids;
};

} // namespace duckdb
