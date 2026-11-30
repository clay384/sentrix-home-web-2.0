# 在 200 上运行产品版 Sentrix 全量 ATMbench

从仓库根目录执行。该入口通过产品的 Memory API 建库，通过产品会话接口答题。冻结版本为 `78e826dc07e97466b2f54443831ef9a83ab8b27c`，主集 1,013 题，Hard 31 题。两套题共用 11,034 个原件和同一个相册范围。历史 S2 快照复现方法见[历史适配器](README.md)。

## 预检冻结输入

此步骤只读题面、来源清单和原件。可以在未启动产品和模型服务时独立执行。200 上的协议目录已保留实际原件路径。如果用另一份原始目录，另加 `--raw-root /path/to/raw_memory`，该目录应包含 `image/` 和 `video/`。

```bash
export PYTHONPATH="$PWD/benchmarks/atmbench_s2"
export ATM_FREEZE=/home/sscy/benchmarks/atmbench-20261116/assets/protocol
# ATM_OUT 为本轮专用可写目录。使用已安装 requirements.txt 的 Python 3.11+。
python -m atmbench preflight --freeze "$ATM_FREEZE" --out "$ATM_OUT" --split all --verify-media
```

成功后生成 `plan-all.json`。主集与 Hard 的 UUID 必须互不重叠，原图、原视频必须与冻结 SHA-256 相符。邮件内容使用已校验哈希的清单中发布的完整文本。

## 准备正式实例

200 为单卡 RTX 3090。该配置把 WeMM-Embedding-9B 放在 GPU，以 4096 维向量统一编码查询、图片和文本。Qwen3-VL-Reranker-2B 在 CPU 单独服务，云端 VLM 负责视觉理解和问答。视频有声轨时需要兼容 OpenAI audio transcriptions 的 ASR 服务。请给本轮配置独立的 `ATM_DATA_DIR` 和全新的 scope。旧索引的维度和模型指纹属于历史运行。

1. 产品环境需要 Python 3.11+、[产品依赖](../../apps/api/pyproject.toml)、`ffmpeg`、`ffprobe` 和产品部署所需的人脸等模型资源。两个模型服务使用各自含 PyTorch、Transformers、Accelerate、qwen-vl-utils、FastAPI、uvicorn 的环境。200 现有两个模型环境和权重的路径见下方命令。历史产品环境 `.sentrix-venv` 单独缺 Katna、tzfpy、sherpa-onnx 和 tokenizers，验收时把依赖装在隔离目录。正式部署请使用依赖齐全的产品环境。人脸链路使用 200 已安装的 CPU ONNX Runtime。
2. 在运行环境设置 `ATM_DATA_DIR`、`ATM_ASR_BASE_URL`（包含 `/v1`）、`ATM_ASR_MODEL`、`SENTRIX_CLOUD_API_KEY`。ASR 如需认证，设置 `ATM_ASR_API_KEY`。云端的模型与端点可用 `ATM_VLM_MODEL`、`ATM_VLM_BASE_URL` 覆盖；示例值见[环境文件](rm-200.env.example)和[模型配置](rm-200.cloud.example.json)。
3. 2026-11-30 核查时，3090 空闲显存为 15,111 MiB。WeMM 原始权重约 17.52 GiB，运行还需留出计算空间。正式启动前要安排 GPU 有足够空闲显存的时段。
4. 数据卷需要能容纳 3,290,810,229 字节的原始媒体、邮件、派生帧、向量、数据库和运行记录，并满足产品默认 100 GiB 可用空间保留量。2026-11-30 验收时，200 的 `/ssd` 约余 13 GiB。**正式全量入库前需要可用空间充足的数据卷。**

以下三个进程分别在独立的终端从仓库根目录启动。启动产品会进行真实嵌入健康检查，限正式运行时执行。

```bash
/home/sscy/benchmarks/hindsight-cn-bench-v03/wemm-worker/.venv/bin/python \
  scripts/maintenance/atm_model_sidecar.py --role wemm9b --device cuda:0 \
  --model /home/sscy/benchmarks/hindsight-cn-bench-v03/wemm-worker/models/WeMM-Embedding-9B

/home/sscy/benchmarks/atm-full-782-20261026/.model-venv/bin/python \
  scripts/maintenance/atm_model_sidecar.py --role reranker --device cpu \
  --model /home/sscy/benchmarks/atm-full-782-20261026/models/Qwen3-VL-Reranker-2B

source benchmarks/atmbench_s2/rm-200.env.example
python -m uvicorn --factory sentrix.main:create_app --host 127.0.0.1 --port 19840
```

## 入库、答题和评分

在第四个终端激活产品 Python 环境，加载同一份配置。下面的 `--allow-cloud` 会放行真实推理。主集和 Hard 也可分别用 `--split main`、`--split hard` 运行。

```bash
source benchmarks/atmbench_s2/rm-200.env.example
campaign=(--freeze "$ATM_FREEZE" --out "$ATM_OUT" --scope atm-wemm9b-v1 --split all)
python -m atmbench ingest "${campaign[@]}" --workers 2 --allow-cloud
python -m atmbench qa "${campaign[@]}" --workers 2 --allow-cloud
python -m atmbench score "${campaign[@]}"
```

- `ingest` 通过 `POST /api/v1/memory/add` 上传原件并保存操作编号，再轮询对应的 `GetOperation`。相同范围、来源 ID 和内容的重复登记复用原操作。失败或部分就绪的阶段记录在 `sources/`。重新执行可接着轮询；处理失败时先修复回执注明的依赖。产品原生作业处于 `partial` 或 `needs_attention` 时，可通过 `/api/v1/import-jobs/{job_id}/requeue` 重排。视频阶段可通过 `/api/v1/video-jobs/{job_id}/retry` 重试。随后再执行 `ingest` 核对就绪状态。
- `qa` 核对已就绪的全量来源、服务端 scope 和模型指纹，为每个官方 UUID 创建独立产品会话。每题的尝试、回答、附件来源 ID、未映射项和轨迹分别保存在 `questions/` 与 `turns/`。相同命令恢复原尝试；确定失败或只完成部分回答时，可显式增加 `--retry-failed` 留存旧记录并开始下一次尝试。供应端可能已接单但结果不明时，`model_receipt_hold` 会保留收费回执，批量重试会跳过该题，留待和供应端核账。
- `score` 单独读取 `evaluator_private/`。列表题同时给出按回答原文的官方分、按本轮明确句柄修正的官方分，以及实际交付原件 ID 的 Jaccard 分。数字题使用冻结官方规则。开放题需要裁判，同一口径的主集和 Hard 各自列出分母、已评分数和平均分。覆盖不足时全量均分为空，待判或缺失项仍可核对。

使用正式裁判时，通过环境注入 `ATM_JUDGE_API_KEY`，并在运行时指定端点与模型。结果在 `scores/main-summary.json` 和 `scores/hard-summary.json`。

```bash
python -m atmbench score "${campaign[@]}" --allow-cloud \
  --judge-url "$ATM_JUDGE_BASE_URL" --judge-model "$ATM_JUDGE_MODEL"
```

## 接口与改动取舍

| 业务环节 | 本版接入方式 |
|---|---|
| 原件登记和构建 | 带 scope 与稳定来源 ID 的 Add，SQLite 作业队列和阶段回执，共享原件的官方别名可分别解析 |
| Agent 查询 | 同进程 Memory API v1，支持语义、实体、统计三类查询；HTTP API 和产品 Agent 复用引擎 |
| 来源与证据 | 邮件保留原文和字符区间。图片保留原图引用。视频沿用原片、组、场景、帧和带秒数的转写。同题可引用多种证据或交付指定原件 |
| S2-Q1 整合 | 原始来源去重、词法与文本/视觉/事件向量融合、来源级重排；问答可按缺失证据补查、翻页、复核与交付 |
| 本轮范围 | 独立音频和自动跨模态事件归并留待后续。浦思航报告的 631 道主集视觉题与 23 道 Hard 视觉题单独作为历史记录 |

本次工程验收的范围和结果见[离线验收记录](ACCEPTANCE.md)。
