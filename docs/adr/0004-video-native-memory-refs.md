# 0004. 视频原生记忆的引用、定位与来源边界

日期：2026-11-26
状态：已接受

## 背景

图片 v3 的记忆引用已经固定为「事件带 ``document_id``/``document_revision``，资产带
``content_sha256``」。视频没有图片意义的发布文档：整片、组、转写片段都存在
``video_memory_records`` 的原生 JSON 里，scene 复用既有 ``events`` 记录中的
``video_scene`` 行。如果继续用「事件必须有 document」这一条判据，视频组会被误判为坏
引用；反过来，为了通过校验去伪造 ``document_id``/``revision`` 会让评测与交付无法
区分真实发布文档和编出来的身份。本 ADR 固定 P1 引入的统一封套字段与校验边界，后续
读取、搜索、Agent、交付、评测都引用这一份，不各自改名。

## 决策

### 统一封套

``MemoryObjectRef`` / ``ResultSetEntry`` 在既有字段之后追加，不改变图片 v3 签名：

- ``source_kind``：读取来源。取值固定为 ``image_event_document``、``video_group``、
  ``video_scene``、``image_asset``、``video_asset``、``video_keyframe``；
- ``root_asset_id``：视频组/场景/关键帧的根素材是源视频；原图/原视频的根是自身；
- ``native_locator``：解释原生记录定位的映射，至少带 ``video_id``/``record_id`` 或
  ``scene_index``/``segment_id`` 中的真实字段，不写推测值；
- ``read_fingerprint``：对原生 payload 的稳定摘要，只检测内容变化，不证明历史版本。

历史引用没有 ``source_kind`` 时确定性解析：事件 → ``image_event_document``，资产 →
``image_asset``。视频来源必须显式写，禁止靠猜测把视频组当成图片事件。

### 组 / scene 映射

- 事件级检索优先命中视频组：``object_kind=event``、``object_id`` 是原生
  ``group_id``（``{video_id}:group:{index}``），``source_kind=video_group``，
  ``root_asset_id`` 是源视频。**不填写** ``events.id``/``document_id``。
- 组到帧只通过 ``group.frame_ids`` → frame asset → 该帧的 observation/event 真实映射；
  禁止假设 ``group_index == scene_index``。
- 现有 scene 记录是真实 ``events`` 行（``source_type='video_scene'``）：只有读取这条
  记录时用它的真实 ``event_id``，``source_kind=video_scene``；不因为它是事件就补造
  图片 EventDocument。
- 关键帧仍是 ``media_type='image'`` 的派生资产：``source_kind=video_keyframe``，
  ``object_id`` 是帧资产，``root_asset_id`` 是源视频，物理媒体类型不改变来源归属。
- 一个组描述被多个场景的代表帧命中时回到同一个组；不同真实组/事件保留。无法定位到
  组/场景的整片混合 caption 只作为原视频候选，不制造组级事件。

### locator 时间基准

- group：``first_frame_sec``/``last_frame_sec`` 是**源视频秒数**，来自帧采样时间；
- keyframe/scene：``source_timestamp_sec`` 与 ``events.source_start_sec/source_end_sec``
  也是源视频秒数；
- 转写 segment：``start_sec``/``end_sec`` 是**音轨秒数**；``video_start_sec`` =
  ``start_sec + audio_source_start_sec``。已经换算成视频时间的字段不再二次加 offset；
- 源片拍摄日期未知时只报相对时间；组观察范围不等于每秒连续观察。

### 字段权威与指纹

- ``video_memory_records.payload`` 的原生字段（``caption``/``short_caption``/``groups``/
  ``frames``/``audio_track``/``segments``/``ocr_text``/``tags``/``entities``/``status``/
  ``audio_status``）是内容权威；读取投影不得覆盖原值，也不得宣称由图片构建产出。
- 事件时间/地点/成员仍以既有图片事件权威为准；视频补充只作为来源，不改写既有事件。
- ``speaker_label`` 只是片内声音组，不自动绑定姓名或人脸；OCR/转写里的姓名原文不能
  推断谁在画面里。
- 图片事件的 ``authority_fingerprint`` 继续由现有投影计算；视频读指纹用原生 payload
  的稳定摘要。两者都不能冒充版本链。

### scope 与回退边界

- 任何引用先校验 ``scope_id``；越 scope 一律拒绝（``ScopeViolation``），不重定向。
- 图片事件仍必须有有效 ``document_id``（未就绪时用 ``stale_reason`` 显式说明）。
- 视频组/场景/资产/关键帧通过真实原生记录存在性 + ``read_fingerprint`` 校验；缺
  ``document_id`` 不是坏引用。视频来源的 ``read_fingerprint`` 必须非空，否则无法判断
  原生内容是否变化；原生记录不存在报 ``NativeSourceMissing``，指纹不一致报
  ``NativeSourceStale``。
- 视频来源（``video_*``）禁止携带 ``document_id``/``document_revision``；校验拒绝，
  防止伪造。
- 原生记录缺失或内容变化时只报告缺失/失效，不回退到图片文档、不取最近一帧、不重建
  虚构组。

## 被否方案

**给视频组发图片 EventDocument 来复用现有校验**：会制造并不存在的发布记录，且让删除、
重处理与评测无法区分真实图片事件和视频组。

**用 ``group_index == scene_index`` 直接映射**：长视频按比例放大窗口后两者必然分叉，
会把组描述挂到错误的帧/场景上。

**用 ``updated_at`` 或查询时刻当读取版本**：既不能检测内容变化，也会让同一对象在两次
读取间出现假变更。

## 后果

- 正面：图片旧引用原样可读；视频组/场景/关键帧有统一、可序列化的来源与定位；跨来源
  同 ID 不再碰撞；缺文档不再被误判为坏引用，伪造文档会被拒绝。
- 负面：视频引用必须多带 ``root_asset_id`` 与定位信息；读取方必须分别实现图片文档与
  视频原生两条校验，不能只查一个外键。
