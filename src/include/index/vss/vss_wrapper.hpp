#pragma once

#include "duckdb/common/error_data.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/helper.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/common/optional_idx.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <vector>

#include "pdx/common.hpp"
#include "pdx/indexes/flat.hpp"
#include "pdx/indexes/ivf_tree.hpp"
#include "pdx/indexes/ivf_vanilla.hpp"
#include "pdx/ivf_searcher.hpp"
#include "pdx/pruners/adsampling.hpp"
#include "pdx/quantizers/saq.hpp"
#include "index/vss/vss_index_options.hpp"
#include "index/vss/vss_index_utils.hpp"
#include "index/vss/vss_lean.hpp"
#include "index/vss/vss_storage.hpp"

namespace duckdb {

struct VSSSortFit;

class VSSWrapper {
public:
	static constexpr PDX::CentroidQuantization CENTROID_QUANTIZATION = PDX::CentroidQuantization::LVQ8;
	static constexpr PDX::CentroidQuantization SAQ_CENTROID_QUANTIZATION = PDX::CentroidQuantization::PCA_LVQ8;
	static constexpr uint32_t SAQ_BITS_PER_DIMENSION = 4;
	static constexpr uint32_t LEAN_SAQ_BITS_PER_DIMENSION = 2;
	static constexpr float SAQ_PRUNING_SIGNIFICANCE = 0.01f;

	const VSSIndexOptions options;

private:
	const uint32_t num_dimensions;
	// Whether the embeddings (both the query embeddings and those stored in the
	// index) are normalized. The PDXearch kernel only implements Euclidean
	// distance (L2SQ). To compute the cosine and inner product distances we
	// normalize and then use L2SQ.
	const bool is_normalized;

	// The clusters of a row group that still receives rows split at this size: the
	// duckir_vss_max_cluster_size setting when the index was created or loaded.
	const uint32_t max_cluster_size;
	// The duckir_vss_cluster_sketch_check_mode setting when the index was created or loaded: when searches check
	// cluster sketches.
	const PDX::ClusterSketchCheck cluster_sketch_check_mode;

protected:
	PDX::MemoryAllocator &memory_allocator;
	unique_ptr<PDX::ADSamplingPruner> pruner;
	std::optional<PDX::SAQModel> saq_model;

public:
	unique_ptr<VSSLeanSource> lean_source;

	VSSWrapper(const VSSIndexOptions &options, uint32_t num_dimensions, uint32_t max_cluster_size,
	           PDX::ClusterSketchCheck cluster_sketch_check_mode, unique_ptr<PDX::ADSamplingPruner> pruner_p,
	           std::optional<PDX::SAQModel> saq_model_p, PDX::MemoryAllocator &memory_allocator)
	    : options(options), num_dimensions(num_dimensions),
	      is_normalized(PDX::DistanceMetricRequiresNormalization(options.metric)), max_cluster_size(max_cluster_size),
	      cluster_sketch_check_mode(cluster_sketch_check_mode), memory_allocator(memory_allocator),
	      pruner(std::move(pruner_p)), saq_model(std::move(saq_model_p)) {
		if (options.sort_rows) {
			sorted_batches = make_shared_ptr<shared_ptr<VSSSortFit>>();
		}
	}
	virtual ~VSSWrapper() = default;

	void CreatePruner() {
		if (pruner) {
			return;
		}
		if (options.quantization == PDX::Quantization::SAQ) {
			const auto identity = GenerateIdentityRotationMatrix(num_dimensions);
			pruner =
			    make_uniq<PDX::ADSamplingPruner>(num_dimensions, identity.get(), num_dimensions, &memory_allocator);
		} else {
			pruner = make_uniq<PDX::ADSamplingPruner>(num_dimensions, options.seed, &memory_allocator);
		}
	}

	// In place, when the distance metric needs it.
	void NormalizeEmbeddings(float *const embeddings, const size_t num_embeddings) const {
		if (is_normalized) {
			const PDX::Quantizer quantizer(num_dimensions);
			for (size_t i = 0; i < num_embeddings; i++) {
				quantizer.NormalizeQuery(embeddings + i * num_dimensions, embeddings + i * num_dimensions);
			}
		}
	}

	// Warning: modifies the input_embeddings.
	void PreprocessEmbeddings(float *const input_embeddings, float *const output_embeddings,
	                          const size_t num_embeddings, PDX::ParallelExecutor *const executor) const {
		NormalizeEmbeddings(input_embeddings, num_embeddings);
		if (NeedsSAQFit()) {
			std::copy_n(input_embeddings, num_embeddings * num_dimensions, output_embeddings);
		} else {
			pruner->PreprocessEmbeddings(input_embeddings, output_embeddings, num_embeddings, executor);
		}
	}

	uint32_t GetNumDimensions() const {
		return num_dimensions;
	}
	bool IsNormalized() const {
		return is_normalized;
	}
	uint32_t GetMaxClusterSize() const {
		return max_cluster_size;
	}
	PDX::ClusterSketchCheck GetClusterSketchCheckMode() const {
		return cluster_sketch_check_mode;
	}
	PDX::ADSamplingPruner &GetPruner() {
		return *pruner;
	}
	const PDX::SAQModel *GetSAQModel() const {
		return saq_model ? &saq_model.value() : nullptr;
	}
	bool NeedsSAQFit() const {
		return options.quantization == PDX::Quantization::SAQ && !saq_model;
	}
	PDX::CentroidQuantization GetCentroidQuantization() const {
		return options.quantization == PDX::Quantization::SAQ ? SAQ_CENTROID_QUANTIZATION : CENTROID_QUANTIZATION;
	}

	// The config of every PDX index over this index's rows (the row groups' and the join's on-the-fly ones), which all
	// take transformed embeddings. num_clusters 0 is PDX's default for the number of rows. A null executor is serial.
	PDX::PDXIndexConfig MakePDXIndexConfig(const idx_t num_clusters, PDX::ParallelExecutor *const executor,
	                                       const idx_t base_row_id) const {
		PDX::PDXIndexConfig config;
		config.num_dimensions = num_dimensions;
		config.distance_metric = options.metric;
		config.seed = static_cast<uint32_t>(options.seed);
		config.num_clusters = static_cast<uint32_t>(num_clusters);
		config.kmeans_iters = 8;
		config.hierarchical_indexing = true;
		config.executor = executor;
		config.allocator = &memory_allocator;
		config.is_data_transformed = true;
		config.base_row_id = static_cast<size_t>(base_row_id);
		config.centroid_quantization = GetCentroidQuantization();
		config.saq_pruning_significance = SAQ_PRUNING_SIGNIFICANCE;
		return config;
	}

	// INSERT can observe the shared fit once installed. Its rotation never changes afterwards.
	mutex fit_lock;
	shared_ptr<shared_ptr<VSSSortFit>> sorted_batches;

	PDX::SAQFit TrainSAQ(const float *rows, idx_t count, PDX::ParallelExecutor *executor) const {
		skmeans::SerialExecutor serial;
		return PDX::SAQQuantizer::Fit(
		    rows, count, GetNumDimensions(), options.lean ? LEAN_SAQ_BITS_PER_DIMENSION : SAQ_BITS_PER_DIMENSION,
		    static_cast<uint32_t>(options.seed), executor ? *executor : serial, memory_allocator,
		    /*project_prefix=*/options.lean);
	}

	void InstallSAQFit(PDX::SAQFit fit) {
		const lock_guard<mutex> guard(fit_lock);
		pruner->SetRotation(std::move(fit.rotation));
		saq_model = std::move(fit.model);
	}

	void Rotate(const PDX::ADSamplingPruner &rotation, float *rows, idx_t count,
	            PDX::ParallelExecutor *executor) const {
		const auto d = GetNumDimensions();
		auto block = skmeans::AllocateBuffer<float>(memory_allocator, MinValue<idx_t>(count, STANDARD_VECTOR_SIZE) * d);
		for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
			const auto n = MinValue<idx_t>(count - start, STANDARD_VECTOR_SIZE);
			std::copy_n(rows + start * d, n * d, block.get());
			rotation.PreprocessEmbeddings(block.get(), rows + start * rotation.GetOutputDimensions(), n, executor);
		}
	}

	shared_ptr<PDX::SortedClusters> FindSortedBatch(const float *rows, const row_t *ids, row_t start, idx_t count);

	// An approximate lower bound of the index's size in memory.
	virtual uint64_t GetInMemorySizeInBytes() const = 0;
	// The part of it outside the memory allocator, which the index reserves.
	virtual uint64_t GetSelfManagedMemorySizeInBytes() const = 0;
};

struct VSSRowGroupBounds {
	row_t row_start;
	idx_t count;
};

struct PDXRowGroup {
	row_t row_start;
	row_t row_end;
	// Upper bound on the commit ids of this mirror's inserts. A new or reloaded mirror needs a sync first.
	transaction_t max_insert_commit = MAX_TRANSACTION_ID;
	// Null when the index holds its clusters: paging is off, the index is Flat, or the row group is being built or
	// changed. Declared before the index, which points to it, to outlive it.
	unique_ptr<VSSClusterCache> cluster_cache;
	std::unique_ptr<PDX::IPDXIndex> index;
	// Held while the index is built, so that rows of this row group arriving in a later batch wait for it.
	std::mutex mutex;
	// Where the index was last persisted. A checkpoint rewrites only the row groups that changed since.
	VSSBlockChain persisted_chain;
	// The bytes of persisted_chain before its cluster data (0 if unknown): known once the row group is paged from it.
	idx_t persisted_resident_bytes = 0;
	// Where a paged index changed since the checkpoint lives until the next one. When not empty, it is the current
	// home, and stays it in an in-memory database, where no checkpoint runs.
	VSSTemporaryChain temporary_chain;
	// Deletes since the row group's chain was written. The index bytes still hold these rows.
	idx_t num_unwritten_deletes = 0;
	bool is_dirty = true;
	// DuckDB appends no more rows to the row group (VSSIndex::IsClosedRowGroup).
	bool is_closed = false;
	bool needs_reencoding = false;

	uint64_t GetInMemorySizeInBytes() const {
		return sizeof(*this) + (cluster_cache ? cluster_cache->GetInMemorySizeInBytes() : 0) +
		       (index ? index->GetInMemorySizeInBytes() : 0);
	}

	uint64_t GetSelfManagedMemorySizeInBytes() const {
		return sizeof(*this) + (cluster_cache ? cluster_cache->GetInMemorySizeInBytes() : 0) +
		       (index ? index->GetSelfManagedMemorySizeInBytes() : 0);
	}
};

// The VSSWrapper for the parallel implementation. The parallel implementation uses a separate index for each row
// group. This allows the creation of the index and searching in it to be parallelized at the row group level.
template <PDX::Quantization Q>
class VSSWrapperParallel : public VSSWrapper {
private:
	const idx_t row_group_size;
	// Sorted by row_start. Structural changes only happen during the index build and under the index's exclusive lock,
	// so scans read it without locking.
	std::vector<unique_ptr<PDXRowGroup>> row_groups;
	// Lock for the above vector structure.
	std::mutex row_groups_mutex;
	// The persisted chains of removed row groups, freed at the next checkpoint.
	std::vector<VSSBlockChain> orphaned_chains;

public:
	// Below this many embeddings a row group is not worth clustering and gets an exact Flat index.
	static constexpr size_t MIN_EMBEDDINGS_FOR_CLUSTERING = 2048;

	// The number of clusters depends on the number of embeddings in the row group. We have three levels.
	// In general we aim for a 1:256 ratio of clusters to embeddings.
	static constexpr size_t ComputeNumClustersForRowGroup(const size_t num_embeddings) {
		if (num_embeddings < MIN_EMBEDDINGS_FOR_CLUSTERING) {
			// 1. No clustering: not worth indexing. One cluster minimizes overhead.
			return 1;
		} else if (num_embeddings < static_cast<size_t>(DEFAULT_ROW_GROUP_SIZE * 0.25)) {
			// 2. Small row group: It has less than 30720 embeddings (25% of a full rowgroup).
			return 120;
		} else {
			// 3. Default: As the DuckDB row group size is usually 122880, we set 480 clusters per row group. While some
			//    row groups might be smaller, 480 is still a good number, even if the row group falls down to 40k
			//    embeddings.
			return 480;
		}
	}

	// Headroom for unaccounted scratches (we are being conservative here).
	static constexpr double BUILD_PEAK_FACTOR = 1.1;
	// Up to 10% of a row group's rows can be deleted since its chain was written without triggering a rewrite.
	static constexpr double MAX_UNWRITTEN_DELETES_RATIO = 0.1;

	uint64_t EstimateBuildPeakBytes(const idx_t num_embeddings) const {
		idx_t bytes_per_embedding = GetNumDimensions() * sizeof(PDX::pdx_data_t<Q>) + sizeof(uint32_t);
		if (options.enable_cluster_sketches) {
			bytes_per_embedding += PDX::ClusterSketchQuantizer(GetNumDimensions()).row_size_in_bytes;
		}
		return static_cast<uint64_t>(BUILD_PEAK_FACTOR * static_cast<double>(num_embeddings * bytes_per_embedding));
	}

	VSSWrapperParallel(const VSSIndexOptions &options, uint32_t num_dimensions, uint32_t max_cluster_size,
	                   PDX::ClusterSketchCheck cluster_sketch_check_mode, idx_t row_group_size,
	                   unique_ptr<PDX::ADSamplingPruner> pruner, std::optional<PDX::SAQModel> saq_model,
	                   PDX::MemoryAllocator &memory_allocator)
	    : VSSWrapper(options, num_dimensions, max_cluster_size, cluster_sketch_check_mode, std::move(pruner),
	                 std::move(saq_model), memory_allocator),
	      row_group_size(row_group_size) {
		D_ASSERT(options.quantization == Q);
	}

	idx_t GetRowGroupSize() const {
		return row_group_size;
	}

	void FitSAQIfNeeded(const float *rows, idx_t count, PDX::ParallelExecutor *executor) {
		if (NeedsSAQFit()) {
			InstallSAQFit(TrainSAQ(rows, count, executor));
		}
	}

	// Builds the index of the row group [row_start, row_start + count) from its (non-NULL) rows. Rows of this row
	// group that arrive in a later batch are appended to the index that was already built. The build runs on executor
	// (null: serial). With a reader (duckir_vss_enable_cluster_paging), the index then moves to a temporary chain.
	// Returns how
	// many bytes the row group's self-managed memory grew by.
	int64_t SetUpIndexForRowGroup(const row_t *const row_ids, float *const embeddings, const idx_t num_embeddings,
	                              const row_t row_start, const idx_t count, const bool is_closed,
	                              PDX::ParallelExecutor *const executor, optional_ptr<VSSBlockChainReader> reader,
	                              BufferManager &buffer_manager) {
		D_ASSERT(num_embeddings > 0 && num_embeddings <= count);
		PDXRowGroup *row_group = nullptr;
		std::unique_lock<std::mutex> build_lock;
		{
			const std::lock_guard<std::mutex> lock(row_groups_mutex);
			auto it =
			    std::lower_bound(row_groups.begin(), row_groups.end(), row_start,
			                     [](const unique_ptr<PDXRowGroup> &rg, row_t start) { return rg->row_start < start; });
			// Rare case: If the row group already exists, we will append to it
			// This happens when parallel scan hands rows of the same rowgroup to more than one task
			if (it != row_groups.end() && (*it)->row_start == row_start) {
				row_group = it->get();
			} else {
				// Common path:
				// No rowgroup index exists yet: create one and build the index under its mutex.
				auto new_row_group = make_uniq<PDXRowGroup>();
				new_row_group->row_start = row_start;
				new_row_group->row_end = row_start + static_cast<row_t>(count);
				new_row_group->is_closed = is_closed;
				row_group = new_row_group.get();
				build_lock = std::unique_lock<std::mutex>(row_group->mutex);
				row_groups.insert(it, std::move(new_row_group));
			}
		}

		if (build_lock.owns_lock()) {
			const std::vector<size_t> ids(row_ids, row_ids + num_embeddings);
			shared_ptr<PDX::SortedClusters> sorted;
			if (sorted_batches && num_embeddings == row_group_size && num_embeddings == count) {
				sorted = FindSortedBatch(embeddings, row_ids, row_start, count);
			}
			row_group->index = BuildRowGroupIndex(*row_group, ids, embeddings, executor, sorted.get());
			if (reader && row_group->is_closed) {
				WriteTemporaryChain(*row_group, *reader, buffer_manager);
			}
			return static_cast<int64_t>(row_group->GetSelfManagedMemorySizeInBytes());
		}
		// Rare path
		// Only reached when DuckDB splits a row group over several scan tasks, which it does only under PRAGMA
		// verify_parallelism (one vector per task): the first batch built the index above, the later ones are
		// appended to it.
		const std::lock_guard<std::mutex> lock(row_group->mutex);
		// The first batch's build failed: its error ends CREATE INDEX.
		if (!row_group->index) {
			throw Exception(ExceptionType::INDEX, "DuckIR VSS: the index build of a row group failed");
		}
		const auto size_before = static_cast<int64_t>(row_group->GetSelfManagedMemorySizeInBytes());
		if (row_group->cluster_cache) {
			MaterializeRowGroup(*row_group, *reader, buffer_manager);
		}
		Rotate(*row_group->index, embeddings, num_embeddings, executor);
		for (idx_t i = 0; i < num_embeddings; i++) {
			row_group->index->Append(static_cast<size_t>(row_ids[i]),
			                         embeddings + i * row_group->index->GetNumDimensions());
		}
		row_group->is_dirty = true;
		if (reader && row_group->is_closed) {
			WriteTemporaryChain(*row_group, *reader, buffer_manager);
		}
		return static_cast<int64_t>(row_group->GetSelfManagedMemorySizeInBytes()) - size_before;
	}

	unique_ptr<PDX::IIterativeSearch>
	BeginSearchForRowGroup(const idx_t row_group_idx, const float *const preprocessed_query_embedding,
	                       const idx_t limit, PDX::TopKHeap &top_k_heap,
	                       const std::vector<size_t> *const passing_row_ids,
	                       const PDX::ClustersAccessOrder *const clusters_access_order = nullptr,
	                       const PDX::CentroidRankingQuery *const ranking_query = nullptr,
	                       const PDX::ClusterSketchQueryTable *const sketch_query_table = nullptr,
	                       const PDX::SAQQuery *const saq_query = nullptr) {
		auto search_cursor = row_groups[row_group_idx]->index->BeginIterativeSearch(
		    preprocessed_query_embedding, static_cast<uint32_t>(limit), top_k_heap, passing_row_ids,
		    /*is_query_transformed=*/true, clusters_access_order, ranking_query, sketch_query_table, saq_query);
		return unique_ptr<PDX::IIterativeSearch>(search_cursor.release());
	}

	// The row group's clusters, nearest to the query first (searches of one query share it).
	PDX::ClustersAccessOrder GetClustersAccessOrderForRowGroup(const idx_t row_group_idx,
	                                                           const float *const preprocessed_query_embedding,
	                                                           const PDX::CentroidRankingQuery *const ranking_query) {
		return row_groups[row_group_idx]->index->GetClustersAccessOrder(preprocessed_query_embedding,
		                                                                /*is_query_transformed=*/true, ranking_query);
	}

	unique_ptr<PDX::ClusterSketchQueryTable>
	CreateSketchQueryTable(const float *const preprocessed_query_embedding) const {
		// One table per query, from the first row group whose index has sketches (Flat ones and IVF ones built without
		// sketches return nullptr before touching the query). Every row group shares the rotation (u4: also the sketch
		// rotation, drawn from the seed), so the table serves all of them.
		for (const auto &row_group : row_groups) {
			auto table = row_group->index->CreateClusterSketchQueryTable(preprocessed_query_embedding,
			                                                             /*is_query_transformed=*/true);
			if (table) {
				return unique_ptr<PDX::ClusterSketchQueryTable>(table.release());
			}
		}
		return nullptr;
	}

	const PDX::IPDXIndex &GetRowGroupIndex(const idx_t row_group_idx) const {
		return *row_groups[row_group_idx]->index;
	}

	// Maintenance, one writer at a time (the index's exclusive lock). The rows belong to the DuckDB row group that
	// `row_groups[row_group_idx]` mirrors; the row group's end grows with them. They are appended in bulk,
	// after moving the ones to append to the front of row_ids' embeddings.
	// If the rowgroup is a Flat index and it has enough embeddings, it is promoted to an IVF index.
	void AppendRows(const idx_t row_group_idx, const row_t *const row_ids, float *const transformed_embeddings,
	                const idx_t count, optional_ptr<VSSBlockChainReader> reader, BufferManager &buffer_manager,
	                PDX::ParallelExecutor *const executor) {
		auto &row_group = *row_groups[row_group_idx];
		const idx_t num_dimensions = GetNumDimensions();
		std::vector<size_t> ids;
		ids.reserve(count);
		row_t max_row_id = row_group.row_start;
		for (idx_t i = 0; i < count; i++) {
			D_ASSERT(row_ids[i] >= row_group.row_start);
			// Rare: a rebuild of this row group (e.g., a checkpoint merge) ran earlier in the same
			// sync and fetched all its committed rows, including (some) staged ones. The staged range now
			// brings them here a second time.
			if (row_group.index->Contains(static_cast<size_t>(row_ids[i]))) {
				continue;
			}
			if (ids.size() != i) {
				memcpy(transformed_embeddings + ids.size() * num_dimensions,
				       transformed_embeddings + i * num_dimensions, num_dimensions * sizeof(float));
			}
			ids.push_back(static_cast<size_t>(row_ids[i]));
			max_row_id = MaxValue<row_t>(max_row_id, row_ids[i]);
		}
		if (ids.empty()) {
			return;
		}
		// DuckDB can append to a row group it had closed: it is open again, with an open row group's limit
		row_group.is_closed = false;
		if (row_group.cluster_cache) {
			MaterializeRowGroup(row_group, *reader, buffer_manager);
		}
		row_group.index->SetMaxClusterSize(GetMaxClusterSize());
		// Before the append: a BulkAppend that throws may have appended part of the rows.
		row_group.row_end = MaxValue<row_t>(row_group.row_end, max_row_id + 1);
		row_group.max_insert_commit = MAX_TRANSACTION_ID;
		row_group.is_dirty = true;
		// The executor ends with the sync: later appends and deletes run serially.
		row_group.index->SetExecutor(executor);
		try {
			// The merges its logical deletes left pending (a paged mirror ran them when it was materialized)
			row_group.index->CheckClustersHealth();
			Rotate(*row_group.index, transformed_embeddings, ids.size(), executor);
			row_group.index->BulkAppend(ids.data(), transformed_embeddings, ids.size());
		} catch (...) {
			row_group.index->SetExecutor(nullptr);
			throw;
		}
		row_group.index->SetExecutor(nullptr);
		auto flat_index = dynamic_cast<PDX::FlatIndex *>(row_group.index.get());
		if (flat_index && flat_index->GetClusterSize(0) >= MIN_EMBEDDINGS_FOR_CLUSTERING) {
			const auto embeddings = flat_index->GetEmbeddings();
			row_group.index = BuildRowGroupIndex(row_group, flat_index->GetRowIds(), embeddings.get(), executor);
		}
	}

	void DeleteRow(const row_t row_id) {
		const auto row_group_idx = LookupRowGroup(row_id);
		if (!row_group_idx.IsValid()) {
			return;
		}
		auto &row_group = *row_groups[row_group_idx.GetIndex()];
		// Rows the index does not hold (NULL embeddings, deletes replayed from the WAL) leave the row group clean. The
		// others are persisted only once enough pile up: every load reconciles the index with the table.
		// Logical only, as on a paged mirror: the merges run before the next append or checkpoint rewrite.
		if (row_group.index->Delete(static_cast<size_t>(row_id), /*logical_only=*/true)) {
			row_group.num_unwritten_deletes++;
			if (static_cast<double>(row_group.num_unwritten_deletes) >
			    MAX_UNWRITTEN_DELETES_RATIO * static_cast<double>(row_group.row_end - row_group.row_start)) {
				row_group.is_dirty = true;
			}
		}
	}

	// Deletes the rows of [start, end) that a mirror holds. Each mirror the range overlaps is dirty, even below
	// MAX_UNWRITTEN_DELETES_RATIO and when its stale rows are only tombstoned: its chain must not keep them, as no
	// reconcile can tell them from the new rows at their ids.
	void DeleteStaleRowIds(const row_t start, const row_t end) {
		if (row_groups.empty() || start >= row_groups.back()->row_end) {
			return;
		}
		const row_t stale_end = MinValue<row_t>(end, row_groups.back()->row_end);
		for (row_t row_id = start; row_id < stale_end; row_id++) {
			const auto row_group_idx = LookupRowGroup(row_id);
			if (!row_group_idx.IsValid()) {
				continue;
			}
			auto &row_group = *row_groups[row_group_idx.GetIndex()];
			row_group.is_dirty = true;
			if (row_group.index->Delete(static_cast<size_t>(row_id), /*logical_only=*/true)) {
				row_group.num_unwritten_deletes++;
			}
		}
	}

	// Position in `row_groups` of the row group holding row_id.
	optional_idx LookupRowGroup(const row_t row_id) const {
		auto it = std::upper_bound(row_groups.begin(), row_groups.end(), row_id,
		                           [](row_t id, const unique_ptr<PDXRowGroup> &rg) { return id < rg->row_start; });
		if (it == row_groups.begin()) {
			return optional_idx();
		}
		--it;
		if (row_id >= (*it)->row_end) {
			return optional_idx();
		}
		return optional_idx(static_cast<idx_t>(it - row_groups.begin()));
	}

	const PDXRowGroup &GetRowGroup(const idx_t row_group_idx) const {
		return *row_groups[row_group_idx];
	}

	bool IsEmptyRowGroup(const idx_t row_group_idx) const {
		return row_groups[row_group_idx]->index->GetNumEmbeddings() == 0;
	}

	std::vector<VSSRowGroupBounds> FindStaleRowGroups(const std::vector<VSSRowGroupBounds> &physical_row_groups) const {
		std::vector<VSSRowGroupBounds> stale;
		idx_t mirror_idx = 0;
		row_t table_end = 0;
		// The physical row groups are the ones in the DuckDB table, and the mirror row groups are the ones in the
		// index.
		for (const auto &physical : physical_row_groups) {
			const row_t physical_end = physical.row_start + static_cast<row_t>(physical.count);
			table_end = physical_end;
			idx_t overlapping = 0;
			bool aligned = true;
			while (mirror_idx < row_groups.size() && row_groups[mirror_idx]->row_start < physical_end) {
				const auto &mirror = *row_groups[mirror_idx];
				if (mirror.row_end > physical.row_start) {
					overlapping++;
					aligned = aligned && mirror.row_start == physical.row_start && mirror.row_end <= physical_end;
				} else {
					// In a row-id gap before this row group: a checkpoint dropped its row group (all rows deleted).
					stale.push_back({mirror.row_start, static_cast<idx_t>(mirror.row_end - mirror.row_start)});
				}
				if (mirror.row_end > physical_end) {
					break; // Also overlaps the next row group, which is then flagged as well.
				}
				mirror_idx++;
			}
			if (overlapping > 1 || (overlapping == 1 && !aligned)) {
				stale.push_back(physical);
			}
		}
		for (; mirror_idx < row_groups.size(); mirror_idx++) {
			const auto &mirror = *row_groups[mirror_idx];
			// Mirroring rowgroups that are beyond the end of the table
			if (mirror.row_start >= table_end) {
				stale.push_back({mirror.row_start, static_cast<idx_t>(mirror.row_end - mirror.row_start)});
			}
		}
		return stale;
	}

	// Only mirrors that gained rows need a new bound. Closed mirrors shrink now or on materialization.
	void FinalizeRowGroups(const std::function<bool(row_t)> &is_closed, const transaction_t last_commit) {
		for (auto &row_group : row_groups) {
			if (row_group->max_insert_commit == MAX_TRANSACTION_ID) {
				row_group->max_insert_commit = last_commit;
			}
			if (row_group->is_closed || !is_closed(row_group->row_start)) {
				continue;
			}
			row_group->is_closed = true;
			if constexpr (Q == PDX::SAQ) {
				row_group->needs_reencoding = !options.lean && !row_group->index->HasCodesAroundLeafCentroids() &&
				                              !dynamic_cast<PDX::FlatIndex *>(row_group->index.get()) &&
				                              row_group->index->GetNumEmbeddings() > 0;
			}
			if (!row_group->cluster_cache) {
				row_group->index->ShrinkToFit();
			}
		}
	}

	// From the table's rows of the row group (normalized), which must be the ones its index holds.
	void ReencodeRowGroupAroundLeafCentroids(const idx_t row_group_idx, const row_t *const row_ids,
	                                         float *const embeddings, const idx_t count,
	                                         optional_ptr<VSSBlockChainReader> reader, BufferManager &buffer_manager,
	                                         PDX::ParallelExecutor *const executor) {
		static_assert(Q == PDX::SAQ, "Only u4 indexes code rows around their leaf centroids");
		std::vector<size_t> ids(count);
		for (idx_t i = 0; i < count; i++) {
			ids[i] = static_cast<size_t>(row_ids[i]);
		}
		auto &row_group = *row_groups[row_group_idx];
		if (row_group.cluster_cache) {
			MaterializeRowGroup(row_group, *reader, buffer_manager);
		}
		Rotate(*row_group.index, embeddings, count, executor);
		row_group.is_dirty = true;
		row_group.index->SetExecutor(executor);
		try {
			row_group.index->ReencodeAroundLeafCentroids(ids.data(), embeddings, ids.size());
		} catch (...) {
			row_group.index->SetExecutor(nullptr);
			throw;
		}
		row_group.index->SetExecutor(nullptr);
		row_group.needs_reencoding = false;
	}

	void RemoveRowGroupsOverlapping(const row_t start, const row_t end) {
		const std::lock_guard<std::mutex> lock(row_groups_mutex);
		const auto overlaps = [&](const unique_ptr<PDXRowGroup> &row_group) {
			return row_group->row_start < end && row_group->row_end > start;
		};
		// We keep the persisted chains of the removed row groups so that SerializeToDisk can
		// free them later (via SerializeToDisk -> PersistDirtyRowGroups) when it writes the next snapshot.
		for (auto &row_group : row_groups) {
			if (overlaps(row_group) && !row_group->persisted_chain.segments.empty()) {
				orphaned_chains.push_back(std::move(row_group->persisted_chain));
			}
		}
		row_groups.erase(std::remove_if(row_groups.begin(), row_groups.end(), overlaps), row_groups.end());
	}

	// Frees the orphaned chains, then rewrites each dirty row group into a new chain. `write_partial_blocks` runs after
	// each row group, so the allocator never holds more than one rewritten row group in memory. A temporary chain
	// without unwritten deletes is copied as it is. A paged row group is loaded fully first. With page_clusters,
	// each rewritten row group is paged again from its new chain.
	// This method is called from SerializeToDisk, at CHECKPOINT. So this never runs for an :memory: database.
	// Returns whether a merge ran out of memory: its row group can then lack rows, which a reconcile brings back.
	bool PersistDirtyRowGroups(FixedSizeAllocator &allocator,
	                           const std::function<void(idx_t persisted_bytes)> &write_partial_blocks,
	                           optional_ptr<VSSBlockChainReader> reader, BufferManager &buffer_manager,
	                           const bool page_clusters) {
		bool merge_ran_out_of_memory = false;
		for (auto &chain : orphaned_chains) {
			chain.Free(allocator);
		}
		orphaned_chains.clear();
		for (auto &row_group : row_groups) {
			if (!row_group->is_dirty) {
				continue;
			}
			bool copy_temporary_chain =
			    !row_group->temporary_chain.blocks.empty() && row_group->num_unwritten_deletes == 0;
			// A lean mirror cannot be loaded fully from its home. Keep its tombstones as on OOM.
			if (row_group->cluster_cache && !copy_temporary_chain && !lean_source) {
				try {
					MaterializeRowGroup(*row_group, *reader, buffer_manager);
				} catch (std::exception &ex) {
					if (ErrorData(ex).Type() != ExceptionType::OUT_OF_MEMORY) {
						throw;
					}
				}
			}
			bool persist_with_unwritten_deletes = row_group->cluster_cache && !copy_temporary_chain;
			if (persist_with_unwritten_deletes) {
				if (row_group->temporary_chain.blocks.empty()) {
					continue;
				}
				copy_temporary_chain = true;
			}
			// The merges its logical deletes left pending, which a materialized row group's replay already ran
			if (!copy_temporary_chain) {
				try {
					row_group->index->CheckClustersHealth();
				} catch (std::exception &ex) {
					if (ErrorData(ex).Type() != ExceptionType::OUT_OF_MEMORY) {
						throw;
					}
					merge_ran_out_of_memory = true;
				}
			}
			VSSBlockChainWriter writer(allocator);
			VSSChainOutputStream out(writer);
			try {
				row_group->persisted_chain.Free(allocator);
				if (copy_temporary_chain) {
					row_group->temporary_chain.CopyTo(buffer_manager, out);
				} else {
					row_group->index->SaveToStream(out);
				}
			} catch (std::exception &ex) {
				if (ErrorData(ex).Type() != ExceptionType::OUT_OF_MEMORY) {
					throw;
				}
				// Without the memory to free its old chain or write its new one, the row group has no chain, which the
				// directory leaves out: the next load builds it from the table. As above, it keeps its home and stays
				// dirty. A free that ran out of memory leaves its other segments allocated for good.
				row_group->persisted_chain = VSSBlockChain();
				writer.Finish().Free(allocator);
				persist_with_unwritten_deletes = true;
			}
			row_group->persisted_chain = writer.Finish();
			// A copy of the temporary chain has the cache's layout. A chain the index wrote ends with its paged data,
			// unless the write ran out of memory (an empty chain, which the directory leaves out).
			if (copy_temporary_chain && row_group->cluster_cache) {
				row_group->persisted_resident_bytes = row_group->cluster_cache->GetClusterDataStart();
			} else {
				const auto chain_bytes = row_group->persisted_chain.num_bytes;
				const auto paged_bytes = row_group->index->GetPagedDataSizeInBytes();
				row_group->persisted_resident_bytes = chain_bytes > paged_bytes ? chain_bytes - paged_bytes : 0;
			}
			if (!persist_with_unwritten_deletes) {
				row_group->temporary_chain = VSSTemporaryChain();
				row_group->num_unwritten_deletes = 0;
				row_group->is_dirty = false;
			}
			write_partial_blocks(row_group->persisted_chain.num_bytes);
			if (page_clusters) {
				// The new chain has its blocks now, and writing them can have moved other chains' segments.
				reader->UpdateBlockPointers(allocator.GetInfo());
				// A row group whose temporary chain was JUST copied to its persisted chain (e.g., CREATE INDEX)
				// will end up here after a checkpoint. On these cases PageRowGroup was already
				// called by WriteTemporaryChain. The resident index and the cluster cache match the temporary chain.
				// We just need to set its home to the persisted chain.
				if (!persist_with_unwritten_deletes && copy_temporary_chain && row_group->cluster_cache) {
					row_group->cluster_cache->MoveHomeToPersistedChain(row_group->persisted_chain);
				} else if (!persist_with_unwritten_deletes && (row_group->is_closed || row_group->cluster_cache)) {
					// In any other cases we need to build its chain and cluster cache from scratch
					PageRowGroup(*row_group, *reader, buffer_manager);
				}
			}
		}
		return merge_ran_out_of_memory;
	}

	// Gives every closed row group whose clusters are on the heap (built or changed by a sync) a temporary chain as its
	// home. The open row group, which receives the appends, stays on the heap.
	void WriteTemporaryChains(VSSBlockChainReader &reader, BufferManager &buffer_manager) {
		for (auto &row_group : row_groups) {
			if (!row_group->cluster_cache && row_group->is_closed) {
				WriteTemporaryChain(*row_group, reader, buffer_manager);
			}
		}
	}

	// With each chain's segments, so that a range of a chain can be read without walking it (ReadRange).
	void AddRowGroupEntries(VSSDirectory &directory) const {
		for (const auto &row_group : row_groups) {
			// Its checkpoint ran out of memory: the next load builds it from the table.
			if (row_group->persisted_chain.segments.empty()) {
				continue;
			}
			directory.row_groups.push_back({row_group->row_start, row_group->row_end, row_group->persisted_chain,
			                                row_group->persisted_resident_bytes});
		}
	}

	// The allocator was reset: nothing is persisted anymore.
	void ResetPersistedChains() {
		orphaned_chains.clear();
		for (auto &row_group : row_groups) {
			row_group->persisted_chain = VSSBlockChain();
			row_group->persisted_resident_bytes = 0;
			row_group->is_dirty = true;
		}
	}

	// Compares the mirror of the table's row group [start, end) with the row group's committed `row_ids` (ascending).
	// Deletes the rows the mirror holds that the table no longer has, and passes the runs of rows the mirror does not
	// hold to `stage` (all of them, without a mirror).
	void ReconcileRowGroup(const row_t start, const row_t end, const row_t *const row_ids, const idx_t count,
	                       const std::function<void(row_t, row_t)> &stage) {
		const auto row_group_idx = LookupRowGroup(start);
		const auto index = row_group_idx.IsValid() ? row_groups[row_group_idx.GetIndex()]->index.get() : nullptr;
		const auto is_indexed = [&](const row_t row_id) {
			return index && index->Contains(static_cast<size_t>(row_id));
		};
		bool in_missing_run = false;
		row_t missing_run_start = 0;
		idx_t next = 0;
		for (row_t row_id = start; row_id < end; row_id++) {
			const bool in_table = next < count && row_ids[next] == row_id;
			if (in_table) {
				next++;
			}
			const bool indexed = is_indexed(row_id);
			if (!in_table && indexed) {
				DeleteRow(row_id);
			}
			const bool missing = in_table && !indexed;
			if (missing && !in_missing_run) {
				in_missing_run = true;
				missing_run_start = row_id;
			} else if (!missing && in_missing_run) {
				in_missing_run = false;
				stage(missing_run_start, row_id);
			}
		}
		if (in_missing_run) {
			stage(missing_run_start, end);
		}
	}

	// Loads a persisted row group after the ones already loaded: entries come in the directory's (row_start) order.
	// With page_clusters, only its resident data: its clusters stay in the chain until searches need them. Returns its
	// self-managed memory size.
	uint64_t LoadRowGroup(VSSBlockChainReader &reader, const VSSDirectory::RowGroupEntry &entry,
	                      BufferManager &buffer_manager, const bool page_clusters) {
		auto row_group = make_uniq<PDXRowGroup>();
		row_group->row_start = entry.row_start;
		row_group->row_end = entry.row_end;
		row_group->persisted_chain = entry.chain;
		row_group->persisted_resident_bytes = entry.resident_bytes;
		if (page_clusters) {
			PageRowGroup(*row_group, reader, buffer_manager);
		} else {
			MaterializeRowGroup(*row_group, reader, buffer_manager);
		}
		row_group->is_dirty = false;
		const auto self_managed_bytes = row_group->GetSelfManagedMemorySizeInBytes();
		row_groups.push_back(std::move(row_group));
		return self_managed_bytes;
	}

	idx_t GetTotalNumClusters() const {
		idx_t total = 0;
		for (const auto &row_group : row_groups) {
			if (row_group->index) {
				total += row_group->index->GetNumClusters();
			}
		}
		return total;
	}

	idx_t GetNumRowGroups() const {
		return row_groups.size();
	}

	uint64_t GetInMemorySizeInBytes() const override {
		uint64_t in_memory_size_in_bytes = sizeof(*this) + (pruner ? pruner->GetInMemorySizeInBytes() : 0) +
		                                   (saq_model ? saq_model->GetInMemorySizeInBytes() : 0);
		for (const auto &row_group : row_groups) {
			in_memory_size_in_bytes += row_group->GetInMemorySizeInBytes();
		}
		return in_memory_size_in_bytes;
	}

	uint64_t GetSelfManagedMemorySizeInBytes() const override {
		// The pruner's dense rotation comes from the memory allocator.
		uint64_t self_managed_bytes =
		    sizeof(*this) + (pruner ? pruner->GetInMemorySizeInBytes() - pruner->GetAllocatedSizeInBytes() : 0) +
		    (saq_model ? saq_model->GetInMemorySizeInBytes() : 0);
		for (const auto &row_group : row_groups) {
			self_managed_bytes += row_group->GetSelfManagedMemorySizeInBytes();
		}
		return self_managed_bytes;
	}

private:
	PDX::PDXIndexConfig MakeRowGroupIndexConfig(const row_t row_start, const idx_t num_embeddings, const bool is_closed,
	                                            PDX::ParallelExecutor *const executor) const {
		auto config =
		    MakePDXIndexConfig(ComputeNumClustersForRowGroup(num_embeddings), executor, static_cast<idx_t>(row_start));
		if (is_closed) {
			config.expect_appends = false;
			if constexpr (Q == PDX::SAQ) {
				config.saq_codes_around_leaf_centroids = !options.lean;
			}
		} else {
			config.max_cluster_size = GetMaxClusterSize();
		}
		return config;
	}

	void PrepareForSearches(PDX::IPDXIndex &index) const {
		index.SetClusterSketchCheck(GetClusterSketchCheckMode());
		index.SetRowSource(lean_source.get());
	}

	unique_ptr<PDX::PDXIndex<Q>> MakeIVFIndex(PDX::PDXIndexConfig config) const {
		config.num_dimensions = pruner->GetOutputDimensions();
		config.build_cluster_sketches = options.enable_cluster_sketches;
		if constexpr (Q == PDX::SAQ) {
			if (!saq_model) {
				throw InternalException("DuckIR VSS: cannot build an IVF mirror before the SAQ fit");
			}
			return make_uniq<PDX::PDXIndex<Q>>(config, *pruner, *saq_model);
		} else {
			return make_uniq<PDX::PDXIndex<Q>>(config, *pruner);
		}
	}

	// Flat keeps normalized rows. Only an IVF mirror needs the SAQ projection.
	void Rotate(const PDX::IPDXIndex &index, float *rows, idx_t count, PDX::ParallelExecutor *executor) const {
		if (Q != PDX::SAQ || dynamic_cast<const PDX::FlatIndex *>(&index)) {
			return;
		}
		VSSWrapper::Rotate(*pruner, rows, count, executor);
	}

	unique_ptr<PDX::IPDXIndex> BuildRowGroupIndex(const PDXRowGroup &row_group, const std::vector<size_t> &ids,
	                                              float *embeddings, PDX::ParallelExecutor *executor,
	                                              const PDX::SortedClusters *sorted = nullptr) {
		const auto num_embeddings = ids.size();
		const auto config = MakeRowGroupIndexConfig(row_group.row_start, num_embeddings, row_group.is_closed, executor);
		if (num_embeddings < MIN_EMBEDDINGS_FOR_CLUSTERING) {
			auto flat_index = make_uniq<PDX::FlatIndex>(config, *pruner);
			flat_index->BuildIndex(ids.data(), embeddings, num_embeddings);
			flat_index->SetExecutor(nullptr);
			return std::move(flat_index);
		}
		// Only a sync can still need a fit here. CREATE INDEX fits before its parallel builds.
		FitSAQIfNeeded(embeddings, num_embeddings, executor);
		auto ivf_index = MakeIVFIndex(config);
		Rotate(*ivf_index, embeddings, num_embeddings, executor);
		ivf_index->BuildIndex(ids.data(), embeddings, num_embeddings, sorted);
		ivf_index->SetExecutor(nullptr);
		PrepareForSearches(*ivf_index);
		return std::move(ivf_index);
	}

	// Moves an IVF index on the heap into a new temporary chain, and pages it from there. A Flat index stays on the
	// heap: paging would load it fully again.
	void WriteTemporaryChain(PDXRowGroup &row_group, VSSBlockChainReader &reader, BufferManager &buffer_manager) {
		if (dynamic_cast<PDX::FlatIndex *>(row_group.index.get())) {
			return;
		}
		VSSTemporaryChainWriter writer(buffer_manager);
		VSSChainOutputStream out(writer);
		row_group.index->SaveToStream(out);
		row_group.temporary_chain = writer.Finish();
		row_group.num_unwritten_deletes = 0;
		PageRowGroup(row_group, reader, buffer_manager);
	}

	// Loads the row group's index from its home with only its resident data: searches read its clusters from the home
	// through a new cluster cache. A Flat index is read fully.
	void PageRowGroup(PDXRowGroup &row_group, VSSBlockChainReader &reader, BufferManager &buffer_manager) {
		auto cluster_cache = make_uniq<VSSClusterCache>(reader, buffer_manager);
		std::unique_ptr<PDX::IPDXIndex> index;
		if (!row_group.temporary_chain.blocks.empty()) {
			VSSTemporaryChainReader temporary_reader(buffer_manager, row_group.temporary_chain);
			VSSChainInputStream in(temporary_reader);
			index = PDX::LoadPDXIndexFromStream(in, *pruner, cluster_cache.get(), &memory_allocator);
			if (!dynamic_cast<PDX::FlatIndex *>(index.get())) {
				cluster_cache->Bind(*index, row_group.temporary_chain, temporary_reader.GetBytesRead());
			} else {
				cluster_cache.reset();
			}
		} else {
			reader.Open(row_group.persisted_chain);
			VSSChainInputStream in(reader);
			index = PDX::LoadPDXIndexFromStream(in, *pruner, cluster_cache.get(), &memory_allocator);
			if (!dynamic_cast<PDX::FlatIndex *>(index.get())) {
				row_group.persisted_resident_bytes = reader.GetBytesRead();
				cluster_cache->Bind(*index, row_group.persisted_chain, row_group.persisted_resident_bytes);
				reader.Close();
			} else {
				cluster_cache.reset();
				reader.Finish();
				row_group.persisted_resident_bytes = row_group.persisted_chain.num_bytes;
			}
		}
		PrepareForSearches(*index);
		// The old index points to the old cache: it goes first.
		row_group.index = std::move(index);
		row_group.cluster_cache = std::move(cluster_cache);
	}

	// Rebuild only the rows still in the resident index, excluding its tombstones.
	unique_ptr<PDX::IPDXIndex> RebuildFromTable(const PDXRowGroup &row_group, const PDX::IPDXIndex &resident_index) {
		std::vector<size_t> row_ids;
		row_ids.reserve(resident_index.GetNumEmbeddings());
		for (row_t row_id = row_group.row_start; row_id < row_group.row_end; row_id++) {
			if (resident_index.Contains(static_cast<size_t>(row_id))) {
				row_ids.push_back(static_cast<size_t>(row_id));
			}
		}
		auto embeddings = skmeans::AllocateBuffer<float>(memory_allocator, row_ids.size() * GetNumDimensions());
		lean_source->ReadEmbeddings(row_ids, embeddings.get());
		NormalizeEmbeddings(embeddings.get(), row_ids.size());
		return BuildRowGroupIndex(row_group, row_ids, embeddings.get(), nullptr);
	}

	// Loads all of the row group's index from its home, so that it can be changed. The index in memory is its home now.
	void MaterializeRowGroup(PDXRowGroup &row_group, VSSBlockChainReader &reader, BufferManager &buffer_manager) {
		// The resident index points to its cache, so it is destroyed first.
		auto resident_cache = std::move(row_group.cluster_cache);
		auto resident_index = std::move(row_group.index);
		try {
			if (resident_index && lean_source) {
				row_group.index = RebuildFromTable(row_group, *resident_index);
			} else if (!row_group.temporary_chain.blocks.empty()) {
				VSSTemporaryChainReader temporary_reader(buffer_manager, row_group.temporary_chain);
				VSSChainInputStream in(temporary_reader);
				row_group.index = PDX::LoadPDXIndexFromStream(in, *pruner, nullptr, &memory_allocator);
			} else {
				reader.Open(row_group.persisted_chain);
				VSSChainInputStream in(reader);
				row_group.index = PDX::LoadPDXIndexFromStream(in, *pruner, nullptr, &memory_allocator);
				reader.Finish();
			}
			// A row group loaded with only its resident data took deletes as tombstones since its home was written.
			// These were never reflected on the index home. Therefore, we must replay them.
			if (resident_index && !lean_source) {
				for (row_t row_id = row_group.row_start; row_id < row_group.row_end; row_id++) {
					const auto id = static_cast<size_t>(row_id);
					if (row_group.index->Contains(id) && !resident_index->Contains(id)) {
						row_group.index->Delete(id, /*logical_only=*/true);
					}
				}
				// One merge pass: merging as each delete lands moves rows that later deletes remove anyway
				row_group.index->CheckClustersHealth();
			}
			if (row_group.is_closed) {
				row_group.index->ShrinkToFit();
			}
			PrepareForSearches(*row_group.index);
		} catch (...) {
			// A failed load leaves the row group as it was: paged from its home.
			reader.Close();
			row_group.index = std::move(resident_index);
			row_group.cluster_cache = std::move(resident_cache);
			throw;
		}
		row_group.temporary_chain = VSSTemporaryChain();
	}
};

using VSSWrapperF32 = VSSWrapperParallel<PDX::F32>;
using VSSWrapperU8 = VSSWrapperParallel<PDX::U8>;
using VSSWrapperSAQ = VSSWrapperParallel<PDX::SAQ>;

} // namespace duckdb
