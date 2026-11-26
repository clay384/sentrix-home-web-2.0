# 视频记忆与多模态 Agent 集成状态（2026-11-26）

> 本文件是实施状态快照，不是最终验收报告。功能测试与正式 QA 结果以冻结 run 为准。

## 工程与隔离实例

- 新项目：`/home/asus/Github/sentrix-multimodal-v3`
- 图片基线：119 `sentrix-image-memory-v3` 工作树（HEAD `6fba91c` + 32 个 dirty 源码）；
  新项目基线 commit `59a8e80`，tag `image-video-plan-baseline`。
- 视频源：yxw `af01a7b`，共同基线 `8c209ebc`；38 文件 / +1101 −110。
- 候选数据：`runtime/data`，从豆包图片库在线备份复制（scope `atm-full-doubao-20261124`）。
- 候选服务：API 8295、Web 8305、隔离 PhotoBench 8775。
- 原服务 8291/8292/8772 未改动；原豆包/Qwen 图片库未原地写入。
- QA 夹具：`/home/asus/benchmarks/sentrix-atm-video-20261126/datasets/atm-bench-media`
  - 图片 3759、视频 533；
  - 631 主集 = 581 图片 + 50 视频；
  - 视频 50 集从 631 派生，与 581 无交集、并集 631；原 50q 仍是图片集。

## 代码切片

| 切片 | 状态 | 关键内容 |
|---|---|---|
| P1 | 已提交/已应用 | 0044 原生视频记录、0045 可重建投影、MemoryObjectRef native 分支、ResultSetEntry |
| P2 | 已提交/已应用 | build_video_memory、选帧/组观察/ASR/关键帧、共享 import 装配 |
| P3 | 已提交 | VideoMemoryViews、IndexMemorySources、memory_source_search 仓储、读取/投影接线 |
| P4 | 已提交 | image/video 统一搜索、资格编译、单榜融合、续页代际、capability_normalized_rrf |
| P5 | 已提交 | 一个 Agent/提示词、视频引用/交付、证据来源类型、图片预精简口径保持不变 |
| P6 | 已提交 | 删除/重处理/投影清理、scope 代际、模型调用账本 |
| P7 | 已提交/已部署 8775 | PhotoBench typed 媒体映射、前端最小适配 |
| P8 | 已提交 | prepare/run/inventory CLI、matrix 配置、memory_snapshot 原生路径 |
| P9 | 已提交 | 12 机制冒烟用例、run_video_agent_smoke、ATM 比较脚本 |

## 关键修复

1. **逐视频 process 不应跑全 scope 收尾**：旧 `/pipeline/process` 对每个视频都跑
   participant projection / memory graph / family graph / insights，8 秒视频也耗时 6 分钟。
   已加 `skip_scope_projections`；逐视频只写该视频原生记录/事件，scope 收尾留给显式 finalize。
2. **图片事件文档被重写**：第一次 pilot 的旧 finalize 对全 scope 跑 participant projection，
   1881 个图片事件文档被 supersede（summary 内容不变，但 document id/input_hash 改变）。
   已回滚到 pre-pilot 快照并用修复后代码重建；当前 1881 个基线文档全部 active，
   inventory 的 changed/missing 全为 0。
3. **ATM 视频静音**：随机 20 个 + 50 题引用的全部 64 个视频 ffprobe 均无音轨。
   ASR 在 ATM 正式集上不触发；报告不能把“无音轨”写成“空转写通过”。
4. **导入路径校验**：register 实际落到 `media/asset_<id>_<原名>`；校验改为原名后缀匹配，
   533 个视频全部通过，图片计数不变。

## Pilot 结果（12 个视频）

- 12/12 completed，失败 0；单视频 p50 23.5s、p95 39.2s、mean 26.4s。
- 51 条原生记录 / 12 个 root / 39 个组 / 48 个 video_scene_events。
- 人工抽查表：所有 root `complete`、`audio_status=no_audio`，2–5 个组。
- 图片保护：assets/observations/event members/event documents changed=0、missing=0。

## 全量构建

- 已启动剩余 521 个视频（`process --selection remaining --resume`），后台运行；
  20:52 已完成 45 个、失败 0，图片基线 1881 个文档仍全部 active。
- 监控：`/tmp/video_build_monitor.log`，每 5 分钟记录完成数、视频状态、
  active docs 以及 1881 个图片基线文档是否仍 active。
- 构建完成后：运行 `inventory --phase full`、重建 `memory_source_search`、
  部署 P3–P7 到 8295、跑 12 场景冒烟，再按配额决定 631/50 视频正式 run。

## 未决风险

- 豆包配额：全量构建的组观察与正式 631 回答共用 ARK 额度；若 429，需暂停/续跑，
  不能把失败题当 0 分写进结论。
- P7 前端需要在服务器上重新构建 `apps/web/dist`；本轮只验证 Python 语法。
- 正式 run 的 50 视频无合格同模型历史基线，只能报绝对值；Q-ATM 是跨模型参考。
