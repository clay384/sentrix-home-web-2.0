-- P1: 视频原生记忆记录（整片 / 组 / 音轨 / 转写片段）的权威 JSON 落点。
-- 原义迁自 yxw 分支的 0037：主键保持 (video_id, record_id)，payload 是原生 JSON 文本；
-- video_id 指向源视频 asset，删除源视频时级联清理，不制造第二份素材表。
CREATE TABLE video_memory_records (
    video_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    record_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (video_id, record_id)
);
