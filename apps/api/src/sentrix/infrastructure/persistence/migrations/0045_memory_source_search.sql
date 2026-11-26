-- P1: 可重建的跨来源检索投影。它不是长期记忆权威，也不新增模型产物：
-- 图片来自当前有效事件/观察和用户修正，视频来自当前原生 group/segment/OCR 与既有元数据；
-- 本迁移只建表与索引，回填与索引写入由后续切片接线，零模型调用。
CREATE TABLE memory_source_search (
    id TEXT PRIMARY KEY,
    scope_id TEXT NOT NULL,
    object_kind TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    object_id TEXT NOT NULL,
    root_asset_id TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    field_type TEXT NOT NULL,
    locator_json TEXT NOT NULL DEFAULT '{}',
    search_text TEXT NOT NULL,
    source_fingerprint TEXT NOT NULL,
    content_generation INTEGER NOT NULL DEFAULT 0,
    index_generation INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    -- 幂等重建：同一 scope 目标 + 原生来源 + 字段 + 位置最多一行。
    UNIQUE(scope_id, object_kind, source_kind, object_id, source_ref, field_type, locator_json)
);

CREATE INDEX idx_mss_scope_object ON memory_source_search(scope_id, object_kind, source_kind, object_id);
CREATE INDEX idx_mss_root ON memory_source_search(root_asset_id);
CREATE INDEX idx_mss_source ON memory_source_search(source_kind, source_ref);
CREATE INDEX idx_mss_field ON memory_source_search(scope_id, field_type);

CREATE VIRTUAL TABLE memory_source_search_fts USING fts5(
    search_text,
    record_id UNINDEXED,
    scope_id UNINDEXED,
    object_kind UNINDEXED,
    source_kind UNINDEXED,
    object_id UNINDEXED,
    root_asset_id UNINDEXED,
    field_type UNINDEXED,
    source_ref UNINDEXED
);
