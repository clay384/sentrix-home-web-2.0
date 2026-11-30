-- Source identity and metadata travel with the durable import operation.
ALTER TABLE import_jobs ADD COLUMN external_source_id TEXT NOT NULL DEFAULT '';
ALTER TABLE import_jobs ADD COLUMN source_timestamp TEXT NOT NULL DEFAULT '';
ALTER TABLE import_jobs ADD COLUMN source_metadata TEXT NOT NULL DEFAULT '{}';
CREATE UNIQUE INDEX idx_memory_operation_source ON import_jobs(scope_id, external_source_id)
    WHERE external_source_id <> '';
CREATE INDEX idx_memory_operation_asset ON import_jobs(scope_id, asset_id);
