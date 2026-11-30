-- First Memory API Add atomically pins the text and visual vector spaces.
-- Existing scopes have no verified identity and must be rebuilt into a fresh scope.
CREATE TABLE memory_scope_embedding_bindings (
    scope_id TEXT PRIMARY KEY,
    embedding_identity TEXT NOT NULL
);
