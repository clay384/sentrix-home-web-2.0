"""Agent 工具契约：一个检索、一个读取、一个人物档案、一个精确统计、一个临时看图、一个收尾。

本轮图片只读。工具体只声明真实能力；模式/端点差异不再各自维护一套业务规则。

两条结构性约束：

1. 参数是标准 JSON Schema，走原生 ``tools`` 字段；没有第二套 brief/自由描述分叉。
2. ``satisfies`` 仍驱动证据账本，但它只表示“这次调用可能提供了哪类材料”，
   不等于事实已经核实。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from sentrix.domain.assistant.evidence_ledger import EvidenceType

#: 单页对象数。检索工具与结果集共用同一宽度；不再固定 6 张。
_SEARCH_LIMIT = 20


class CostClass(StrEnum):
    CHEAP = "cheap"
    EXPENSIVE = "expensive"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    brief: str
    parameters: Mapping[str, Any]
    satisfies: tuple[EvidenceType, ...]
    required: tuple[str, ...] = ()
    cost_class: CostClass = CostClass.CHEAP
    free_description: str = ""

    def as_openai_tool(self) -> Mapping[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


def _object_schema(properties: Mapping[str, Any], required: Sequence[str]) -> Mapping[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(required),
        "additionalProperties": False,
    }


SEARCH_MEMORIES = ToolSpec(
    name="search_memories",
    brief="检索图片记忆：事件或资产，可按内容、时间、地点、人物、文字类型筛选。",
    description=(
        "检索图片记忆。granularity=event 返回事件（标题、摘要、成员、人物、时间地点）；"
        "granularity=asset 返回单张照片/关键帧及其观察字段。"
        "query 是内容词或自然语言描述；纯结构化筛选时可以为空，但 query 与全部条件都空会被拒绝。"
        "filters.time 用自然语言（如 2023年7月、去年夏天），由后端按本回合的当前日期解释；"
        "time_range/start_date/end_date 接受 ISO 日期或区间，end 日期包含当天，不做月/年粗化；"
        "非法、反向或无法解析的时间会明确 invalid，不会撤掉过滤继续查。"
        "filters.place 是真实拍摄地/行政区，filters.scene 是画面场景，两者不能互相顶替。"
        "filters.person_names 只解析已确认人物姓名，同名歧义会报错而不是任选一个；"
        "person_ids 用于查出现记录，未确认候选仍按 candidate 口径返回，不报成已确认本人。"
        "match=exact 做指定字段的规范化字面子串匹配（事件不会改走语义向量）；未知字段/来源、"
        "semantic+字段隔离会明确 unsupported。condition_scope=same_asset 要求同一条资产/成员满足条件，"
        "event_members 允许同事件不同成员分别满足；same_segment 本轮不支持。"
        "返回对象自带的是**有界预览**、命中依据、版本、来源与跨层引用；完整 OCR/正文/成员用 read_memory。objects[*].ref_token 是"
        "不可歧义引用（result_set_id:handle）；裸 handle 只在本回合唯一时可用。事件成员保留"
        "可直接 read/inspect/交付的 ref。候选池耗尽的 has_more=false 不证明全库没有其他内容；"
        "精确总数用 query_memory_facts。"
    ),
    parameters=_object_schema(
        {
            "query": {"type": "string", "description": "内容词或描述；纯筛选时可为空。"},
            "granularity": {
                "type": "string",
                "enum": ["event", "asset"],
                "description": "输出对象粒度；省略默认 event。",
            },
            "modalities": {
                "type": "array",
                "items": {"type": "string"},
                "description": "本轮只接入 image；显式请求其他模态会返回 unsupported。",
            },
            "content_sources": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "限定真实来源类别：caption / short_caption / detail_caption / ocr / tags / "
                    "entities / metadata / person_occurrence。未知来源会明确 unsupported。"
                ),
            },
            "match": {
                "type": "string",
                "enum": ["semantic", "exact"],
                "description": "semantic 语义检索；exact 指定字段字面匹配。",
            },
            "filters": _object_schema(
                {
                    "time": {"type": "string", "description": "时间说法，例如 2023年7月、去年夏天；相对时间原样填写。"},
                    "time_role": {
                        "type": "string",
                        "enum": ["capture", "occurrence"],
                        "description": "时间角色：拍摄时间或事件记载的发生时间。默认 capture。",
                    },
                    "time_strict": {"type": "boolean", "description": "严格过滤（true）还是偏好（false）。"},
                    "place": {"type": "string", "description": "真实地点/行政区，不是画面场景。"},
                    "place_strict": {"type": "boolean", "description": "严格过滤（true）还是偏好（false）。"},
                    "scene": {"type": "string", "description": "画面场景描述，不当作真实地点。"},
                    "person_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "人物 ID；可查关联出现，未确认的仍按 candidate 口径返回。",
                    },
                    "person_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "已确认人物姓名或别名。",
                    },
                    "media_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "媒体类型；本轮只有 image。",
                    },
                    "fields": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "caption", "short_caption", "detail_caption", "ocr", "tags",
                                "entities", "source_text", "place", "activity", "object",
                                "clothing", "person",
                            ],
                        },
                        "description": "exact 要匹配的真实字段；未知字段或 semantic+字段隔离会返回 unsupported。",
                    },
                },
                [],
            ),
            "time_range": {
                "type": "object",
                "properties": {
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "description": "结构化 ISO 起止；与 filters.time 同时给出且不一致会被拒绝。",
            },
            "start_date": {"type": "string", "description": "ISO 日期起点（可与 filters.time 二选一）。"},
            "end_date": {"type": "string", "description": "ISO 日期终点；无时刻时包含当天。"},
            "condition_scope": {
                "type": "string",
                "enum": ["same_asset", "event_members", "same_segment"],
                "description": "same_asset 要求同一条资产/成员支持全部条件；event_members 允许不同成员分别支持；same_segment 本轮明确不支持。",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "description": "本页对象数，默认 20。",
            },
            "continuation": {"type": "string", "description": "上一页返回的续页令牌；首查留空。"},
        },
        [],
    ),
    satisfies=(EvidenceType.PHOTO_SET, EvidenceType.SPOKEN_CONTENT),
    required=(),
    free_description=(
        "检索图片事件或资产，支持内容、时间、地点、人物与精确字面筛选；返回完整对象字段与来源。"
    ),
)

READ_MEMORY = ToolSpec(
    name="read_memory",
    brief="按引用读取事件或资产的完整字段，并可查看关联事件/成员资产。",
    description=(
        "按检索返回的 handle 或对象 ID 读取完整内容。object_kind=event 返回 active 文档正文、"
        "成员与人物投影；object_kind=asset 返回有效观察的描述/OCR/标签/实体、人物出现、时地与"
        "关联事件引用。relation=self 只读自身，events 读资产关联事件，assets 读事件成员资产。"
        "fields 可限定返回字段；limit/continuation 用于成员或关联对象较多的集合。"
        "relation=assets 返回的成员 ref/object_id 可直接交给 inspect_asset 或 final 交付。"
        "发布快照过期时会返回 stale_reason 与仍有效的当前字段，旧摘要不作为当前事实。"
        "search_memories 的 content 是有界预览；需要完整 OCR/正文/成员/关联时用 read_memory，不要拿预览当成全文。"
        "object_kind 可省略：给 handle 或 ID 时会按真实引用/前缀推断。"
    ),
    parameters=_object_schema(
        {
            "object_kind": {"type": "string", "enum": ["asset", "event"], "description": "引用对象类型；可省略，由 handle/ID 推断。"},
            "handle": {
                "type": "string",
                "description": "本回合结果集句柄或 ref_token，例如 photo_3、rs_xxx:photo_3；也可给已返回的 object_id。",
            },
            "ref_token": {
                "type": "string",
                "description": "result_set_id:handle 形式的不可歧义引用；与 handle 等价，二选一。",
            },
            "object_id": {"type": "string", "description": "已知对象 ID；与 handle 二选一。"},
            "relation": {
                "type": "string",
                "enum": ["self", "events", "assets"],
                "description": "读取自身、资产关联事件或事件成员资产。",
            },
            "fields": {"type": "array", "items": {"type": "string"}, "description": "限定返回字段。"},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "description": "关联对象本页数量。"},
            "continuation": {"type": "string", "description": "续页令牌。"},
        },
        [],
    ),
    satisfies=(
        EvidenceType.PHOTO_SET,
        EvidenceType.SOURCE_TEXT,
        EvidenceType.PHOTO_IDENTITY,
        # 旧 read_photo_text 已并入 read_memory：它原本就是 visible_text 的提供者。
        # 资产读取返回同一份权威 OCR；但只有真的返回了 OCR 才算（run_turn 里收紧）。
        EvidenceType.VISIBLE_TEXT,
    ),
    required=(),
    free_description="按引用读取事件/资产完整字段，或读取它们的关联事件与成员。",
)

GET_PERSON_PROFILE = ToolSpec(
    name="get_person_profile",
    brief="读取人物档案、用户维护的关系与画像来源；不证明未确认脸属于该人。",
    description=(
        "读取一位人物的已有档案、用户维护的关系与画像来源。姓名只有 user_verified 出现才可释放；"
        "candidate/local_only 输出稳定标签。关系来自有效用户维护数据，画像/称呼/同框不自动成为关系。"
        "档案中存在某姓名，不代表簇内每张候选脸都属于这个人。"
        "没有关系数据时 relationships 为空，只表示尚未记录，不表示查不到这个人。"
    ),
    parameters=_object_schema(
        {
            "person": {"type": "string", "description": "人物姓名或别名。"},
            "person_id": {"type": "string", "description": "已知人物/实体 ID，可与姓名二选一。"},
        },
        [],
    ),
    satisfies=(EvidenceType.PERSON_PROFILE,),
    required=(),
    free_description="读取人物已有档案、用户维护的关系与画像来源。",
)

QUERY_MEMORY_FACTS = ToolSpec(
    name="query_memory_facts",
    brief="精确统计：数量/最早最晚/分组，返回单位、条件与缺失率。",
    description=(
        "对权威表做精确统计，不经过相似度检索。subject 区分原始资产、事件记录、人物出现、"
        "已确认姓名关联资产与处理状态；不同单位不能混答。"
        "未确认候选不计入某人的确认照片；颜色/活动等不支持的条件会明确报告，不静默丢弃。"
        "first/last 会说明是拍摄时间还是记载时间；时间精度不可比较或身份不完整时返回覆盖限制。"
        "search_memories 的候选数是候选池大小，不是相册总数。"
    ),
    parameters=_object_schema(
        {
            "operation": {
                "type": "string",
                "enum": ["count", "exists", "first", "last", "group"],
                "description": "统计操作。",
            },
            "subject": {
                "type": "string",
                "enum": [
                    "asset",
                    "event_record",
                    "person_appearance",
                    "person_confirmed_asset",
                    "processing",
                ],
                "description": "统计单位；人物出现与获准姓名关联资产分开。",
            },
            "group_by": {
                "type": "string",
                "enum": ["month", "place", "media", "status"],
                "description": "仅 group 使用。",
            },
            "filters": _object_schema(
                {
                    "time": {"type": "string", "description": "时间说法，由后端换算。"},
                    "media": {"type": "string", "enum": ["image", "video"], "description": "媒体类型。"},
                    "place": {"type": "string", "description": "结构化地名，不是活动/主题。"},
                    "person": {"type": "string", "description": "用户明确提到的已确认人名。"},
                },
                [],
            ),
        },
        ["operation", "subject"],
    ),
    satisfies=(EvidenceType.STRUCTURED_FACT,),
    required=("operation", "subject"),
    free_description="精确统计数量、最早最晚与分组，返回单位、范围和覆盖限制。",
)

INSPECT_ASSET = ToolSpec(
    name="inspect_asset",
    brief="对已取得的单张资产按具体问题临时查看；不写回记忆、不确认姓名。",
    description=(
        "对已取得的资产（当前为图片）按具体问题临时查看。handle 用本回合结果集，object_id 可直指"
        "已取得的资产；单图默认，长边上限 1280。这是一次显式查看：不自动分块、不自动多图、"
        "不多轮放大。结果只记为本轮工具观察，不写回观察/实体/事件，也不确认姓名或触发重建。"
        "search/read_memory 的 OCR/描述是已存字段，且 search 预览有截断；需要完整文字或看图确认细节时用 inspect_asset。"
        "question 可省略；省略时默认读取图中可见文字、菜单、招牌与关键细节，但必须给 handle 或 object_id。"
    ),
    parameters=_object_schema(
        {
            "question": {"type": "string", "description": "要从这张图确认的具体问题。"},
            "handle": {
                "type": "string",
                "description": "本回合结果集中的资产 handle/ref_token，或 read_memory 返回的成员 object_id。",
            },
            "ref_token": {
                "type": "string",
                "description": "result_set_id:handle 形式的不可歧义引用；与 handle 等价，二选一。",
            },
            "object_id": {"type": "string", "description": "已取得的资产 ID；与 handle 二选一。"},
        },
        [],
    ),
    satisfies=(EvidenceType.VISUAL_OBSERVATION, EvidenceType.VISIBLE_TEXT),
    required=(),
    cost_class=CostClass.EXPENSIVE,
    free_description="对单张资产按具体问题临时查看；结果不写回长期记忆。",
)

FINAL_ANSWER_TOOL = "final_answer"

#: 旧 read_source_text 的分页宽度。工具已并入 read_memory，常量保留给历史数据读取。
SOURCE_TEXT_PAGE_CHARS = 1600

#: 一次交付的对象上限。旧版固定 6 张并静默截断；现在按结果集页宽与真实集合分页。
MAX_DELIVERED_OBJECTS = 20
MAX_DELIVERED_PHOTOS = MAX_DELIVERED_OBJECTS

FINAL_ANSWER = ToolSpec(
    name=FINAL_ANSWER_TOOL,
    brief="给出最终回答并结束本轮；交付对象填 selected_object_handles。",
    description=(
        "给出最终回答并结束本轮。answer 是给用户的话；要交付事件或图片，就在同一次调用里把"
        "它们在本回合结果集中的 handle 填进 selected_object_handles。交付事件不自动等于交付"
        "它的全部成员图片；题目要求图片时显式交付资产。search/read_memory 已返回的内容可以直接"
        "引用，不需要额外工具轮。草稿不会先展示后撤回；最终稿才提交正文与交付。"
    ),
    parameters=_object_schema(
        {
            "answer": {"type": "string", "description": "给用户的中文回答。"},
            "source_citations": {
                "type": "array",
                "maxItems": 50,
                "description": "引用本轮实际返回/读取过的对象：result_set_id + handle，或 ref_token/object_id。",
                "items": _object_schema(
                    {
                        "result_set_id": {"type": "string"},
                        "handle": {"type": "string"},
                        "ref_token": {"type": "string"},
                        "object_id": {"type": "string"},
                    },
                    [],
                ),
            },
            "selected_object_handles": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    f"本回合结果集中要交付的对象 handle/ref_token（资产或事件），"
                    f"或 read_memory 返回的成员 object_id，最多 {MAX_DELIVERED_OBJECTS} 个；"
                    "不交付填空数组。"
                ),
                "maxItems": MAX_DELIVERED_OBJECTS,
            },
            # 兼容历史调用：新提示词不再使用它，读取方仍接受旧回合数据。
            "selected_image_handles": {
                "type": "array",
                "items": {"type": "string"},
                "description": "历史字段，等价于 selected_object_handles；新调用请用后者。",
                "maxItems": MAX_DELIVERED_OBJECTS,
            },
        },
        ["answer"],
    ),
    satisfies=(EvidenceType.DELIVERED_PHOTO,),
    required=("answer",),
    free_description=(
        "给出最终回答并结束本轮；要交付的事件或图片在同一次调用里填 selected_object_handles。"
    ),
)


TOOL_SPECS: tuple[ToolSpec, ...] = (
    SEARCH_MEMORIES,
    READ_MEMORY,
    GET_PERSON_PROFILE,
    QUERY_MEMORY_FACTS,
    INSPECT_ASSET,
    FINAL_ANSWER,
)

TOOLS_BY_NAME: Mapping[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}

#: 能产出候选集合的工具。门禁用它判断“有没有检索过”。
RETRIEVAL_TOOLS = frozenset({"search_memories", "read_memory"})


def unrestricted_tools(specs: Sequence[ToolSpec] = TOOL_SPECS) -> tuple[ToolSpec, ...]:
    """全量工具集。描述不再按模式分叉。"""
    return tuple(replace(spec, description=spec.free_description or spec.description) for spec in specs)


def openai_tools(specs: Sequence[ToolSpec] = TOOL_SPECS) -> tuple[Mapping[str, Any], ...]:
    return tuple(spec.as_openai_tool() for spec in specs)
