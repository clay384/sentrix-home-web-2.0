-- S7/P1: Agent 类型化对象、查询规格、覆盖/续页元数据与 scope 版本令牌。
-- 只追加带默认值的列，不扫描或重写历史结果集；asset_ids_json 保留为历史存储，
-- 新运行以 entries_json 为唯一权威，不双写两套竞争事实。
ALTER TABLE agent_result_sets ADD COLUMN entries_json TEXT NOT NULL DEFAULT '[]';
ALTER TABLE agent_result_sets ADD COLUMN query_spec_json TEXT NOT NULL DEFAULT '{}';
ALTER TABLE agent_result_sets ADD COLUMN coverage_json TEXT NOT NULL DEFAULT '{}';
ALTER TABLE agent_result_sets ADD COLUMN continuation_json TEXT NOT NULL DEFAULT '{}';

-- 内容/索引 epoch：缓存与读取一致性只看这里的真实令牌，不用文件时间或 TTL 冒充。
-- 已有 scope 以初始化值登记；generation 从 1 起，只表示“本次之后可追踪”，
-- 不冒称历史库已经具备完整版本链。
CREATE TABLE memory_scope_state (
    scope_id TEXT PRIMARY KEY,
    content_generation INTEGER NOT NULL DEFAULT 1,
    index_generation_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

INSERT OR IGNORE INTO memory_scope_state (scope_id, updated_at)
    SELECT id, datetime('now') FROM memory_spaces;

CREATE INDEX idx_memory_scope_state_updated ON memory_scope_state(updated_at);
