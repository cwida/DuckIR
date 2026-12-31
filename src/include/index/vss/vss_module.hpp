#pragma once

#include "duckdb/main/database.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {

class LogicalInsert;

struct VSSModule {
public:
	static void Register(ExtensionLoader &loader) {
		auto &db = loader.GetDatabaseInstance();

		RegisterSettings(db);
		RegisterIndex(db);

		RegisterScanOptimizer(db);

		RegisterIndexInfo(loader);
		RegisterSyncIndex(loader);
		RegisterBlobFunctions(loader);
		RegisterQVec8(loader);
	}

	static void SortInsertedRows(ClientContext &context, LogicalInsert &insert);

private:
	static void RegisterSettings(DatabaseInstance &db);
	static void RegisterIndex(DatabaseInstance &ldb);

	static void RegisterScanOptimizer(DatabaseInstance &db);

	static void RegisterIndexInfo(ExtensionLoader &loader);
	static void RegisterSyncIndex(ExtensionLoader &loader);
	static void RegisterBlobFunctions(ExtensionLoader &loader);
	static void RegisterQVec8(ExtensionLoader &loader);
};

} // namespace duckdb
