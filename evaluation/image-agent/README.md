# 图片 Agent 评测产物

`matrix.example.json` 是矩阵模板；执行时复制成 `matrix.json` 并填真实路径。
所有脚本默认只读、不发模型请求。

## P0

```sh
python scripts/benchmarks/prepare_image_agent_eval.py \
  --phase inspect --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P0

# 只由用户显式执行：写入派生纯图片 QA 并回读 API
python scripts/benchmarks/prepare_image_agent_eval.py \
  --phase register-qa --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P0

python scripts/benchmarks/prepare_image_agent_eval.py \
  --phase freeze --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P0

python scripts/benchmarks/check_agent_migration.py \
  --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P0/migration
```

产物：`inspect.json`、`qa_registration.json`、`memory_freeze.json`、`fixed_queries.json`、
`migration_rehearsal.json`。冻结指纹排除聊天、结果集与 epoch 控制元数据。

## P8/P9

```sh
python scripts/benchmarks/prepare_image_agent_eval.py \
  --phase verify-runs --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P8

python scripts/benchmarks/prepare_image_agent_eval.py \
  --phase smoke-specs --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/P9

python scripts/benchmarks/compare_image_agent_runs.py \
  --matrix evaluation/image-agent/matrix.json --out evaluation/image-agent/report
```

模型执行继续走正式 PhotoBench `POST /api/v1/runs`（`mode=reuse`、`switch_model=false`）。
`compare` 只读已有 run；无有效配对基线时输出绝对值与 `not_estimable`，不宣称改善。

## 已冻结口径

- ATM 631 中 581 纯图片；PhotoBench `image-related-1115q` 中 1087 纯图片（引用 140 张图）。
- 派生集合：`atm-media-main-581q`、`image-related-1087q`；原题包与 GT 不修改。
- 默认三组合：D-ATM、D-PB、Q-ATM；Q-PB 缺库，不在默认矩阵。
- 姓名策略：`user_verified_only`；真实库当前基本匿名化，正例指标 N/A。
