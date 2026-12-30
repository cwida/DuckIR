#include "duckdb/catalog/catalog_entry/duck_table_entry.hpp"
#include "duckdb/common/types/hash.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/planner/operator/logical_extension_operator.hpp"
#include "duckdb/planner/operator/logical_insert.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/storage/data_table.hpp"
#include "duckdb/storage/table/index_entry.hpp"

#include "index/vss/vss_index.hpp"
#include "index/vss/vss_module.hpp"
#include "index/vss/vss_qvec8.hpp"

#include <string_view>

namespace duckdb {

// At most one transaction's batches per index. Only the committing connection publishes them.
struct VSSSortFit {
	explicit VSSSortFit(ClientContext &context) : allocator(BufferAllocator::Get(context)) {
	}
	DuckDBMemoryAllocator allocator;
	unique_ptr<PDX::ADSamplingPruner> rotation;
	PDX::SAQModel model;
	std::optional<hash_t> sample;
	unordered_map<hash_t, PDX::SortedClusters> batches;

	void SaveSortedBatch(hash_t hash, const PDX::KMeansResult &groups, bool training, idx_t budget) {
		const auto bytes = groups.centroids.size() * sizeof(float) + groups.assignments.size() * sizeof(uint32_t);
		if (!hash || (!training && batches.size() >= budget / bytes)) {
			return;
		}
		batches.try_emplace(hash, groups, allocator);
		if (training) {
			sample = hash;
		}
	}
};

// The outer pointer belongs to the index. DROP can retire it before the transaction ends.
struct VSSClusteringHint : ClientContextState {
	mutex lock;
	weak_ptr<shared_ptr<VSSSortFit>> target;
	shared_ptr<VSSSortFit> pending;

	void TransactionCommit(MetaTransaction &, ClientContext &) override {
		auto slot = target.lock();
		if (slot && pending && !pending->batches.empty()) {
			slot->atomic_store(pending);
		}
		pending.reset();
	}

	void TransactionRollback(MetaTransaction &, ClientContext &) override {
		pending.reset();
	}
};

// Hash every row before projection. INSERT combines these hashes in output order.
static hash_t HashRows(const float *rows, idx_t i, idx_t dims) {
	return std::hash<std::string_view> {}(
	    {reinterpret_cast<const char *>(rows + i * dims), NumericCast<size_t>(dims * sizeof(float))});
}

shared_ptr<PDX::SortedClusters> VSSWrapper::FindSortedBatch(const float *rows, const row_t *ids, row_t start,
                                                            idx_t count) {
	auto fit = sorted_batches->atomic_load();
	if (!fit) {
		return nullptr;
	}
	hash_t hash = count;
	const auto dims = GetNumDimensions();
	for (idx_t i = 0; i < count; i++) {
		if (ids[i] != start + static_cast<row_t>(i)) {
			return nullptr;
		}
		hash = Hash(hash ^ HashRows(rows, i, dims));
	}
	auto it = fit->batches.find(hash);
	if (it == fit->batches.end()) {
		return nullptr;
	}
	if (fit->rotation) {
		// Only the group that trained the provisional fit can establish the index-wide projection.
		if (!NeedsSAQFit() || fit->sample != hash) {
			return nullptr;
		}
		const auto matrix = fit->rotation->GetMatrix();
		auto rotation = skmeans::AllocateBuffer<float>(memory_allocator, matrix.size());
		std::copy_n(matrix.data(), matrix.size(), rotation.get());
		InstallSAQFit({std::move(rotation), std::move(fit->model)});
		fit->rotation.reset();
	}
	return shared_ptr<PDX::SortedClusters>(fit, &it->second);
}

// The last index with sort_rows enabled in DuckDB's index list determines the order.
struct VSSSortRowsTarget {
	DuckTableEntry &table;
	idx_t index_oid;
	// The indexed column, as a physical column of the table: the INSERT's input has the table's physical columns.
	idx_t column;

	void SortRowGroup(ClientContext &context, DataChunk &rows) const {
		if (auto guard = FindVSSIndex(table.GetStorage(), index_oid)) {
			SelectionVector order;
			try {
				guard->index.SortRowGroup(context, rows, order);
			} catch (const OutOfMemoryException &) {
				return;
			}
			rows.Slice(order, rows.size());
		}
	}
};

void VSSIndex::SortRowGroup(ClientContext &context, const DataChunk &rows, SelectionVector &order) const {
	if (bind_error.HasError()) {
		// A persisted index that failed to load may have no rotation. Sync reports the error.
		return;
	}
	const auto count = rows.size();
	const auto &embeddings = rows.data[GetColumnIds()[0]];
	// An explicit selection makes Sink copy cosine arrays before normalizing them in place.
	const auto sel = IsNormalized() && !QVec8Type::Is(embeddings.GetType())
	                     ? SelectionVector(idx_t(0), STANDARD_VECTOR_SIZE)
	                     : SelectionVector();
	auto sink = InitializeIndexSinkState(context, IndexSinkInput({0, count}, count, 1));
	auto &state = sink->Cast<VSSIndexSinkState>();
	DataChunk chunk;
	chunk.Initialize(context, GetScanTypes(), {false, true});
	for (idx_t start = 0; start < count; start += STANDARD_VECTOR_SIZE) {
		const idx_t batch = MinValue<idx_t>(STANDARD_VECTOR_SIZE, count - start);
		chunk.Reset();
		chunk.data[0].Slice(embeddings, start, start + batch);
		VectorOperations::GenerateSequence(chunk.data[1], batch, NumericCast<int64_t>(start));
		chunk.SetChildCardinality(batch);
		Sink(state, chunk, sel, batch);
	}

	const auto num_clusters = VSSWrapperF32::ComputeNumClustersForRowGroup(state.count);
	if (num_clusters == 1) {
		return;
	}
	auto config = MakePDXIndexConfig(num_clusters, state.executor.get(), 0);
	const bool full = count == GetRowGroupSize() && state.count == count;
	auto hint = context.registered_state->GetOrCreate<VSSClusteringHint>("duckir_vss_sorted_batches");
	shared_ptr<VSSSortFit> fit;
	bool training = false;
	const PDX::ADSamplingPruner *rotation = nullptr;
	{
		const lock_guard<mutex> guard(hint->lock);
		if (hint->target.lock() != vss_wrapper->sorted_batches || !hint->pending) {
			hint->target = vss_wrapper->sorted_batches;
			hint->pending = make_shared_ptr<VSSSortFit>(context);
		}
		fit = hint->pending;
		rotation = fit->rotation.get();
		if (!state.rotate && !rotation) {
			{
				const lock_guard<mutex> installed(vss_wrapper->fit_lock);
				if (!vss_wrapper->NeedsSAQFit()) {
					rotation = &vss_wrapper->GetPruner();
				}
			}
			// A larger group samples different rows after sorting. Leave its fit to sync.
			if (!rotation && full && count <= PDX::SAQ_FIT_SAMPLE_SIZE) {
				auto provisional = vss_wrapper->TrainSAQ(state.embeddings, count, state.executor.get());
				fit->rotation = make_uniq<PDX::ADSamplingPruner>(
				    provisional.model.num_dimensions, provisional.rotation.get(), GetNumDimensions(), &fit->allocator);
				fit->model = std::move(provisional.model);
				rotation = fit->rotation.get();
				training = true;
			}
		}
	}
	skmeans::AllocatedBuffer<hash_t> hashes;
	if (full && (state.rotate || rotation)) {
		hashes = skmeans::AllocateBuffer<hash_t>(fit->allocator, count);
		for (idx_t i = 0; i < count; i++) {
			hashes[i] = HashRows(state.embeddings, i, GetNumDimensions());
		}
	}
	if (rotation) {
		vss_wrapper->Rotate(*rotation, state.embeddings, state.count, state.executor.get());
		config.num_dimensions = rotation->GetOutputDimensions();
	}
	const auto groups =
	    PDX::IVFUtils(*config.executor, config.allocator)
	        .ComputeKMeans(state.embeddings, state.count, config.num_dimensions, config.num_clusters,
	                       config.distance_metric, config.seed, IsNormalized(), config.sampling_fraction,
	                       config.kmeans_iters, config.hierarchical_indexing, state.rotate);
	order.Initialize(count);
	// Use the prefix as scratch to put skipped rows (NULL or non-finite) at the end.
	if (state.count < count) {
		for (idx_t i = 0; i < state.count; i++) {
			order.set_index(i, NumericCast<idx_t>(state.row_ids[i]));
		}
		SelectionVector skipped(order.data() + state.count, count - state.count);
		SelectionVector::Inverted(order, skipped, state.count, count);
	}
	idx_t pos = 0;
	for (const auto &cluster : groups.assignments) {
		for (const auto i : cluster) {
			order.set_index(pos++, NumericCast<idx_t>(state.row_ids[i]));
		}
	}
	D_ASSERT(pos == state.count);
	if (hashes) {
		hash_t hash = count;
		for (idx_t i = 0; i < count; i++) {
			hash = Hash(hash ^ hashes[order.get_index(i)]);
		}
		const lock_guard<mutex> guard(hint->lock);
		fit->SaveSortedBatch(hash, groups, training, buffer_manager.GetMaxMemory() / 16);
	}
}

class VSSSortRowsGlobalState : public GlobalOperatorState {
public:
	VSSSortRowsGlobalState(ClientContext &context, DataTable &table, const LogicalType &type)
	    : row_group_size(table.GetRowGroupSize()) {
		const auto dims = GetEmbeddingDimensions(type);
		const auto row_bytes = QVec8Type::Is(type) ? PDX::LVQRecord::GetRecordSize(dims) : dims * sizeof(float);
		const auto float_bytes = row_group_size * dims * sizeof(float);
		const auto memory = BufferManager::GetBufferManager(context).GetMaxMemory() / 2;
		const auto groups = memory / (row_group_size * row_bytes + float_bytes);
		if (groups) {
			max_threads = MinValue<idx_t>(groups, TaskScheduler::GetScheduler(context).NumberOfThreads());
			budget = memory / max_threads - float_bytes;
		}
	}

	idx_t MaxThreads(idx_t source_max_threads) override {
		return MinValue(max_threads, source_max_threads);
	}

	const idx_t row_group_size;
	idx_t max_threads = 1;
	idx_t budget = 0;
};

class VSSSortRowsState : public OperatorState {
public:
	explicit VSSSortRowsState(const VSSSortRowsGlobalState &state) : budget(state.budget) {
	}

	bool Emit(ClientContext &context, const VSSSortRowsTarget &target, DataChunk &chunk) {
		const auto size = rows.size();
		if (offset == size) {
			return false;
		}
		if (!offset && budget && size >= VSSWrapperF32::MIN_EMBEDDINGS_FOR_CLUSTERING) {
			target.SortRowGroup(context, rows);
		}
		const auto end = MinValue<idx_t>(offset + STANDARD_VECTOR_SIZE, size);
		chunk.Slice(rows, offset, end);
		offset = end;
		return end < size;
	}

	DataChunk rows;
	idx_t budget;
	idx_t input_offset = 0;
	idx_t offset = 0;
};

class PhysicalVSSSortRows : public PhysicalOperator {
public:
	static constexpr const PhysicalOperatorType TYPE = PhysicalOperatorType::EXTENSION;

	PhysicalVSSSortRows(PhysicalPlan &physical_plan, vector<LogicalType> types, const VSSSortRowsTarget target,
	                    const idx_t estimated_cardinality)
	    : PhysicalOperator(physical_plan, TYPE, std::move(types), estimated_cardinality), target(target) {
	}

	const VSSSortRowsTarget target;

	string GetName() const override {
		return "DUCKIR_VSS_SORT_ROWS";
	}

	bool ParallelOperator() const override {
		return true;
	}

	unique_ptr<GlobalOperatorState> GetGlobalOperatorState(ClientContext &context) const override {
		return make_uniq<VSSSortRowsGlobalState>(context, target.table.GetStorage(), types[target.column]);
	}

	unique_ptr<OperatorState> GetOperatorState(ExecutionContext &) const override {
		return make_uniq<VSSSortRowsState>(op_state->Cast<VSSSortRowsGlobalState>());
	}

	OperatorResultType Execute(ExecutionContext &context, DataChunk &input, DataChunk &chunk,
	                           GlobalOperatorState &global, OperatorState &state) const override {
		auto &s = state.Cast<VSSSortRowsState>();
		auto &rows = s.rows;
		const auto count = input.size();
		if (s.offset && s.offset == rows.size()) {
			if (s.budget) {
				rows.Reset();
			} else {
				rows.Destroy();
			}
			s.offset = 0;
		}
		if (!s.offset) {
			if (!s.budget) {
				chunk.Slice(input, s.input_offset, count);
				s.input_offset = 0;
				return OperatorResultType::NEED_MORE_INPUT;
			}
			const auto size = global.Cast<VSSSortRowsGlobalState>().row_group_size;
			if (!rows.ColumnCount()) {
				rows.Initialize(BufferAllocator::Get(context.client), types,
				                count == STANDARD_VECTOR_SIZE ? size : STANDARD_VECTOR_SIZE);
			}
			const auto remaining = count - s.input_offset;
			const auto take = MinValue(size - rows.size(), remaining);
			rows.Append(input, take == count ? SelectionVector() : SelectionVector(s.input_offset, take), take,
			            VectorAppendMode::ALLOW_RESIZE);
			s.input_offset = take == remaining ? 0 : s.input_offset + take;
			if (rows.GetAllocationSize() > s.budget) {
				s.budget = 0;
			} else if (rows.size() < size) {
				return OperatorResultType::NEED_MORE_INPUT;
			}
		}
		return s.Emit(context.client, target, chunk) || s.input_offset ? OperatorResultType::HAVE_MORE_OUTPUT
		                                                               : OperatorResultType::NEED_MORE_INPUT;
	}

	bool RequiresFinalExecute() const override {
		return true;
	}

	OperatorFinalizeResultType FinalExecute(ExecutionContext &context, DataChunk &chunk, GlobalOperatorState &,
	                                        OperatorState &state) const override {
		return state.Cast<VSSSortRowsState>().Emit(context.client, target, chunk)
		           ? OperatorFinalizeResultType::HAVE_MORE_OUTPUT
		           : OperatorFinalizeResultType::FINISHED;
	}
};

class LogicalVSSSortRows : public LogicalExtensionOperator {
public:
	explicit LogicalVSSSortRows(const VSSSortRowsTarget target) : target(target) {
	}

	const VSSSortRowsTarget target;

	string GetName() const override {
		return "DUCKIR_VSS_SORT_ROWS";
	}

	vector<ColumnBinding> GetColumnBindings() override {
		return children[0]->GetColumnBindings();
	}

	PhysicalOperator &CreatePlan(ClientContext &context, PhysicalPlanGenerator &planner) override {
		auto &child = planner.CreatePlan(*children[0]);
		auto &sort = planner.Make<PhysicalVSSSortRows>(types, target, estimated_cardinality);
		sort.children.push_back(child);
		return sort;
	}

protected:
	void ResolveTypes() override {
		types = children[0]->types;
	}
};

void VSSModule::SortInsertedRows(ClientContext &context, LogicalInsert &insert) {
	if (insert.children.size() != 1 || insert.return_chunk ||
	    insert.on_conflict_info.action_type != OnConflictAction::THROW || !insert.column_index_map.empty() ||
	    !insert.table.IsDuckTable()) {
		return;
	}
	auto &table = insert.table.Cast<DuckTableEntry>();
	unique_ptr<LogicalVSSSortRows> sort;
	for (auto entry : VSSIndex::BindIndexes(context, table.GetStorage()).IndexEntries()) {
		if (entry->GetBindState() != IndexBindState::BOUND || entry->GetIndexType() != VSSIndex::TYPE_NAME) {
			continue;
		}
		auto index = entry->GetReadHandle<VSSIndex>();
		if (index->GetOptions().sort_rows) {
			sort = make_uniq<LogicalVSSSortRows>(
			    VSSSortRowsTarget {table, entry->GetIndexOid(), index->GetColumnIds()[0]});
		}
	}
	if (sort) {
		sort->AddChild(std::move(insert.children[0]));
		sort->ResolveOperatorTypes();
		sort->SetEstimatedCardinality(sort->children[0]->estimated_cardinality);
		insert.children[0] = std::move(sort);
	}
}

} // namespace duckdb
