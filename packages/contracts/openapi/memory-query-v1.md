# Memory Query API v1

V1 与 V2 使用同一个 HTTP 主版本 `/api/v1` 及响应字段 `api_version="1.0"`。系统版本表示检索实现，HTTP 版本表示客户端可依赖的协议。精确字段、枚举、默认值和类型见同目录的 `sentrix-v1.yaml`。

| 调用 | 输入 | 客户端可依赖的结果 |
| --- | --- | --- |
| `GET /api/v1/search` | 相册内容词、范围、人物、时间、地点、媒体类型等查询参数 | 命中的原始资产与匹配依据、排序通道和降级状态 |
| `POST /api/v1/memory/search`，`mode=semantic` | `scope_id`、`arguments`，含查询、过滤、粒度及续页 | `result_set_id`、命中对象、续页信息、通道和覆盖情况 |
| 同一路径，`mode=entity` | `arguments.person` | 人物名和可用的关系、别名等资料。找不到人物时返回 `ok=true`、`found=false` |
| 同一路径，`mode=aggregate` | `arguments.operation`、`subject`、可选过滤和分组 | 类型化统计值、分组行、统计单位及适用范围 |
| `POST /api/v1/memory/evidence` | `scope_id` 与已发布结果的令牌或带版本的对象引用，可指定关系、字段、页长 | 内容、后续读取位置、可交付引用，追踪中含版本化来源 |

两个 POST 的响应均包含 `ok`、`result`、`trace`、`error`、`api_version`。客户端按请求模式和 `ok` 选择响应分支。分页与覆盖范围分别表达，空页由 `objects=[]` 表示。V2 可以在追踪中附带 `retrieval_stages`。未提供的可选字段保留缺省，已有显式 null 和提供方扩展字段按原值传递。

未知模式、非法信封（如非对象 arguments）返回 422。可识别模式中的业务参数由各模式解析器处理，业务拒绝沿用 200 和 `ok=false`，调用方按 `error` 机器码处理。语义检索绑定冲突为 409/`scope_embedding_mismatch`，检索不可用为 503/`retrieval_unavailable`。证据不存在和跨作用域访问均为 404。已经过期或缺少版本的引用保留原业务错误。普通相册同名人物歧义沿用 409，正文为 `code="conflict"`、`message` 与 `detail={}`。

兼容变更可增加可选字段与诊断信息。客户端应忽略未知字段。删除或重命名已发布字段、改变输入必填项、已有类型或默认值、错误码含义及状态码时，应发布新主版本并给调用方迁移窗口。`make check-memory-contract` 检查运行时代码、OpenAPI 和三个查询入口的两份冻结快照，并纳入 `make check-docs`。第一份 `memory-v1-released.yaml` 来自发布提交 `9d395cf4`，固定原有相册字段、查询信封及状态。第二份 `memory-v1-typed.json` 固定本版每种模式的入参、成功和失败结果、类型及约束。契约测试另行覆盖旧版自由对象中的拒绝和兼容行为。

发布审核确认契约后，可从导出的 OpenAPI 执行 `python scripts/check_memory_api_compat.py --freeze <新快照路径>`，与上一份快照比较后按版本归档。日常门禁只读快照。
