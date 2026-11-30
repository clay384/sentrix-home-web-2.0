"""规划：模型声明「回答这个问题最少需要哪些证据」，本模块只做校验与归一。

这是 1.0 ``backend/agent_runtime/goal_planner.py`` 的忠实移植。S3 曾经把它改成纯函数
（按问句里的关键词判规则），理由是「``planner_call_error`` 在生产轨迹里出现 1,974 次」。
审计推翻了这条理由，数据在 ``docs/refactor/s3-deviations.md`` 里，摘要：

- ``planner_call_error`` 只在 ``chat_fn`` **抛异常**时产生（1.0 ``goal_planner.py:135``
  的裸 ``except``）。1,974 条里 1,672 条 ``latency_s`` 落在 0.12 秒——那是连接被拒的
  形状，不是模型输出不好的形状；
- 它们全部挤在 15 个「一分钟内**所有**回合都失败」的黑障窗口里（439/439、96/96、
  393/396……），窗口之外整个 25,112 条的语料里只剩 47 条；
- 同样的窗口里，别的模型调用记的是 ``model_call_error: ...
  [Errno 111] Connection refused`` 与 ``timed out``；
- 非 PhotoBench 的 ``album3-v2`` 口径：0 / 763 = 0.0%。

那些窗口是模型端点不可用（PhotoBench 每跑一轮就 ``lifecycle.stop()`` → ``start()`` →
``bind-runtime`` 换一次模型），不是规划器设计有问题。所以规划还是一次模型调用，照 1.0。

**证据类型表是「有工具能满足的类型」那个集合。** S3 收窄到它那四个工具能产出的三类
（``photo_set`` / ``delivered_photo`` / ``person_profile``），理由写在下面那段历史里；
S6 随着工具补齐又加回四类（``structured_fact`` / ``photo_identity`` /
``visual_observation`` / ``visible_text``），现在七类。**收窄与放宽的都是词表**，
机制（模型声明 → 校验 → 带错误回灌重试）从 S3 起没动过。

1.0 的注册表有九类，因为 1.0 有十来个工具；**声明一个没有工具能满足的类型会让那一轮
必然以缺口收场**——所以这个表跟着工具走，不跟着 1.0 的公共表走。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from sentrix.domain.assistant.evidence_ledger import (
    REQUIREMENT_SCOPE_KEYS,
    EvidenceRequirement,
    EvidenceType,
    RequirementValueType,
)
from sentrix.domain.retrieval.memory_search import (
    CONTENT_SOURCE_FIELDS,
    SUPPORTED_MODALITIES,
)

# **一处对 1.0 与对 2.0 自己的双重偏离（2026-10-10 回退）。**
#
# 2026-10-09 曾把 ``delivered_photo`` 的声明条件收紧成「**只有**用户明确说要看图
# （给我看看 / 我想看 / 有没有…的照片）时才声明」——实测它把声明数从 212 道压到 **51 道**。
# 但那个方向是错的：**判据不是「用户有没有说要图」，而是「这是不是一道关于相册的真问题」**。
# 用户对着一张婚礼合影问「这是在哪儿拍的」，答案就该配着那张照片给出来——他没说
# 「给我看看」，但他显然要的是那张照片的答案。
#
# 现在退回的判据是 1.0 也没有的（1.0 是「只要声明 photo_set 就无条件同时声明」，
# 实测 212:3 说明那个太宽）：**非普通聊天就声明**。普通聊天的判据交给模型自己判——
# 它读得到整句话，比在这里跑关键词正则准。
#
# 1.0 ``goal_planner.py:228`` 允许「零需求」。S3 不允许：零需求会让模型一次工具都不调
# 直接作答——1.0 实测 29.3% 的回合零工具调用，JIT 提示词正是靠「当前没有待确认的证据
# 需求……可直接输出 final」把它们放过去的。这条是 S3 唯一一处对 1.0 规划行为的收紧，
# 理由是可验证的失败率，不是偏好。
MIN_REQUIREMENTS = 1

# 规划提示词。结构与 1.0 ``goal_planner.py:42-83`` 的 ``_DECLARATION_PROMPT`` 一一对应，
# 四段防御原样保留，因为它们各自对应一个实测出来的失败：
#
# 1. **示例里不出现真实的 scope_id。** 1.0 早期把 ``"scope_id":"{scope_id}"`` 写进示例，
#    小模型整段照抄，16 位十六进制的值抄错一位就触发 ``scope_mismatch``——实测长问题里
#    约 70% 因此失败。scope 是系统注入的，模型不产出它，示例里也不该出现。
# 2. **明确要求把尖括号占位符替换成真实内容。** 同上，模型会原样吐出 ``<用户目标>``。
# 3. **goal 必须用简体中文。** 英文目标会让语义检索与中文图片描述失配，召回直接失败。
# 4. **要求 JSON 完整闭合、不要围栏。** 解析器的修复能力有限（见 ``parse_json``），
#    提示词里先说清楚比事后补括号便宜。
_DECLARATION_PROMPT = """你正在规划家庭记忆任务。只返回一个 JSON 对象，不要解释，不要 Markdown 代码块围栏。

字段由 schema 固定；每条 requirement 的 predicate 写这条需求要查的具体谓词
（如 拍摄地点、花费金额）。顶层必须包含 action 与 declaration 两个字段：action 只能是
declare 或 revise；declaration 必须包含 goal、requirements、initial_search。每条 requirement
必须同时写 id、evidence_type、description、predicate、value_type、scope、required，缺一不可；
description 与 predicate 都不能为空，required 必须是布尔值 true/false。

示例只示意字段形状，内容不要照抄：
{{"action":"declare","declaration":{{"goal":"确认婚礼举办地点","requirements":[{{"id":"req_1","evidence_type":"photo_set","description":"婚礼仪式照片","predicate":"婚礼仪式","value_type":"media_set","scope":{{"event":"婚礼仪式"}},"required":true}},{{"id":"req_2","evidence_type":"delivered_photo","description":"交付找到的婚礼照片","predicate":"婚礼仪式","value_type":"media_set","scope":{{"event":"婚礼仪式"}},"required":true}}],"initial_search":{{"query":"婚礼 仪式 地点","granularity":"asset","limit":20}}}}}}

evidence_type 只能来自系统注册表，不得创造新类型：
{evidence_types}

value_type 是「用户最终想要的值」，不是 evidence_type。只能取：
place / time / duration / amount / count / person / media_set / description / boolean / value
判定表（按用户问题的主要诉求选一个）：
- 是否 / 有没有 / 禁止 / 允许 / 是不是 -> boolean
- 哪一年 / 哪一天 / 什么时候 / 日期 / 几点 / 季节 -> time
- 在哪里 / 哪儿 / 地点 / 位置 / 举办地 / 拍摄地 -> place
- 多少钱 / 金额 / 价格 / 费用 / 花费 / 门票 / 小费 -> amount
- 几张 / 几个 / 几次 / 多少人 / 数量 / 总数 -> count
- 多久 / 多长时间 / 时长 / 停留 -> duration
- 谁 / 哪些人 / 姓名 / 身份 / 关系 -> person
- 全部记录 / 所有照片 / 找照片 / 找视频 / 合影 / 留影 -> media_set
- 做了什么 / 什么活动 / 描述 / 画面 / 场景 / 穿着 / 布置 / 动作 -> description
- 住院号 / 号码 / 客户 / 产品 / 结果 / 数值 / CRP -> value
- 哪几类 / 哪几种 / 哪些类别 / 哪些种类 / 什么类型 / 哪次活动 / 哪场活动 -> description
  即使句子里有地点，地点只放 scope，value_type 仍必须是 description。
问句里同时出现时间/地点和真正诉求时，value_type 由诉求决定，时间和地点只进 scope。
例如“2017年那场婚礼一共花了多少钱”的 value_type 是 amount，不是 time。
scope 的键只能是 event / time / place / person；能从问题确定的事件、地点、人物、时间必须写上，
不确定就输出空对象 {{}}；time 只放时间表达式（年份/日期/季节），地名不能塞进 time。
person 只填所问事实的主体或要求出镜的人，保留原姓名或别名；同张合照的多人用顿号连接。
不同人物的独立问题用各自的需求；不把排除的人、拍摄者或尚待识别的人写成人物筛选。
任何字段都禁止输出 <...> 占位符；scope 里禁止写“未知”“unknown”“n/a”。

另外在 declaration.initial_search 里给出**可空的首搜**（与正式检索同义）：
- 需要先找邮件/文档/照片/视频/事件时填 query（用户问题里的实词）与 granularity；不需要首搜时 query 填空串。
- 首搜目标是**图片原始资产、视频关键帧、图中文字、某个画面细节或物体**时，granularity=asset；
  问**一段经历/图片事件/视频片段（组/场景）**的时间、地点、成员或整体时用 event。
  原视频是根素材，需要原片时按 root 交付；event 返回的是片段描述，asset 返回的是图片资产或关键帧。
- 邮件或文本原文用 granularity=asset、modalities=["text"]。
- 可选 modalities 限定 text / image / video；可选 content_sources 限定真实来源：
  caption / ocr / tags / entities 等图片来源，视频还可用 group_description / group_ocr /
  transcript / speech / video_caption 等。省略表示按已接入模态与来源执行。
- 视觉描述查询用简体中文实词；邮件或文档保留原语言、专名和编号，以便核对原文。
- 首搜参数无效不会丢掉已声明的需求，主 Agent 会自行修正；不要把“打算检索”写成一条证据需求。
- 首搜只执行一次；之后主 Agent 仍可补查、改词或换粒度。
- 首搜是检索动作，不是必须完成的证据；不要把它的每个步骤拆成多条 requirement。

只声明回答问题所必需的最小证据集合，不要把检索步骤本身当成答案证据。规则：
- goal 用简体中文并保留完整语义（英文 goal 会让检索与中文描述失配）。
{source_rule}
- 问已确认人物是谁、家庭角色、人物档案，或问人与人的关系时声明 person_profile——照片本身没有关系信息。
- 只有全相册级统计（共几张、多少次、哪些媒体类型）才声明 structured_fact；单张的时间、地点在 preview 里。
- 只有 preview 摘要不足、且问画面可见属性（颜色、服饰、动作、物体、建筑）时才声明 visual_observation。
- 只有问图内文字、数字、价格、招牌时声明 visible_text；地点、颜色、服饰、场景不算。
- 问视频或录音里的人说了什么、提到什么内容时声明 spoken_content；不要把语音转写归为图内 OCR。
- 只有问照片里的人是谁、身份归属时声明 photo_identity。
- 一条 requirement 只对应一种 evidence_type；「先找照片」与「看清细节」要分成两条。
- photo_set + delivered_photo 之外最多再声明 2 条证据需求；同一 evidence_type 可按
  value_type 拆多条，但不得两条完全相同。
- 每条 requirement 都必须能由注册表中的工具直接获得。

不要调用工具，不要输出 SQL，不要直接回答用户。"""

_PHOTO_SOURCE_RULE = (
    "- 关于相册的真问题通常声明 photo_set + delivered_photo（成对、不计额度）。\n"
    "  这两个标识现在指“记忆对象集合/原素材交付”，同时覆盖原图、原视频、图片事件与"
    "视频原生组/场景；视频题不要另造证据类型。\n"
    "  与相册无关的闲聊或写作不声明；仅问人物档案或相册统计时单独声明对应证据。\n"
    "  需要依据照片或视频回答场景、事件或人物活动时仍声明媒体需求。"
)
_MIXED_SOURCE_RULE = (
    "- 当前范围含文本资料。邮件或文档中的内容用 source_text，保留原文的名字、编号和检索词。\n"
    "  以图片或视频作答时声明 photo_set 和 delivered_photo。纯文本问题无需这两项。\n"
    "  同时需要正文与媒体时，分别声明对应证据。"
)

# 1.0 ``goal_planner.py:85-103`` 的 ``_TYPE_MAP``：小模型常写的近义词 → 注册表里的类型。
# 1.0 的九类在 S3 收窄成三类，于是别名也一并映射到这三类（1.0 也是这么做的：它把所有
# 照片类别名都收进 ``memory_asset``）。认不出来的别名保持原样，交给校验去报
# ``invalid_planner_action``——静默改写成某个类型等于替模型编需求。
_TYPE_ALIASES: Mapping[str, str] = {
    "photo": EvidenceType.PHOTO_SET.value,
    "image": EvidenceType.PHOTO_SET.value,
    "video": EvidenceType.PHOTO_SET.value,
    "video_set": EvidenceType.PHOTO_SET.value,
    "video_group": EvidenceType.PHOTO_SET.value,
    "video_scene": EvidenceType.PHOTO_SET.value,
    "video_keyframe": EvidenceType.PHOTO_SET.value,
    "asset": EvidenceType.PHOTO_SET.value,
    "photo_set": EvidenceType.PHOTO_SET.value,
    "memory_asset": EvidenceType.PHOTO_SET.value,
    "media_set": EvidenceType.PHOTO_SET.value,
    "delivery": EvidenceType.DELIVERED_PHOTO.value,
    "deliver": EvidenceType.DELIVERED_PHOTO.value,
    "delivered": EvidenceType.DELIVERED_PHOTO.value,
    "delivered_photo": EvidenceType.DELIVERED_PHOTO.value,
    "person": EvidenceType.PERSON_PROFILE.value,
    "identity": EvidenceType.PERSON_PROFILE.value,
    "profile": EvidenceType.PERSON_PROFILE.value,
    "person_profile": EvidenceType.PERSON_PROFILE.value,
    # S6（T123）补上的两个轴词。1.0 ``goal_planner.py:68-69`` 的
    # ``"visual" / "detail" → "visual_observation"``——收窄期（S3 只有三类）它们无处可去，
    # 现在 ``VISUAL_OBSERVATION`` 落地了，照 1.0 映射回来。
    "visual": EvidenceType.VISUAL_OBSERVATION.value,
    "detail": EvidenceType.VISUAL_OBSERVATION.value,
    "visual_observation": EvidenceType.VISUAL_OBSERVATION.value,
    # S6（T124）补的三个轴词。1.0 ``goal_planner.py:70-72``。**在这之前它们是
    # 认不出来的别名**，于是「招牌上写了什么」这类问题会让规划器报
    # ``invalid_planner_action`` 并重规划——`_TYPE_ALIASES` 的注释写着「认不出来的别名
    # 保持原样，交给校验去报」，这三条正是那种情况。
    "text": EvidenceType.VISIBLE_TEXT.value,
    "source_text": EvidenceType.SOURCE_TEXT.value,
    "ocr": EvidenceType.VISIBLE_TEXT.value,
    "price": EvidenceType.VISIBLE_TEXT.value,
    "visible_text": EvidenceType.VISIBLE_TEXT.value,
    "speech": EvidenceType.SPOKEN_CONTENT.value,
    "spoken": EvidenceType.SPOKEN_CONTENT.value,
    "transcript": EvidenceType.SPOKEN_CONTENT.value,
    "audio_transcript": EvidenceType.SPOKEN_CONTENT.value,
    "spoken_content": EvidenceType.SPOKEN_CONTENT.value,
}

# 小模型在没有 JSON Schema 约束的端点上会把 value_type 写成近义词。这里只做词表归一，
# 不替模型推断未给出的值：认不出来的仍交给 parse_declaration 报 invalid_requirement。
_VALUE_ALIASES: Mapping[str, str] = {
    "number": "value",
    "numeric": "value",
    "integer": "value",
    "float": "value",
    "string": "value",
    "text": "value",
    "date": "time",
    "datetime": "time",
    "year": "time",
    "location": "place",
    "address": "place",
    "where": "place",
    "photos": "media_set",
    "photo": "media_set",
    "images": "media_set",
    "image": "media_set",
    "media": "media_set",
    "money": "amount",
    "cost": "amount",
    "price": "amount",
    "quantity": "count",
    "qty": "count",
    "bool": "boolean",
    "name": "person",
    "person_name": "person",
}

_HEX_DIGITS = re.compile(r"^[0-9a-f]+$")
_ANGLE_PLACEHOLDER = re.compile(r"<[^>]*>")

_UNKNOWN_SCOPE_VALUES = frozenset({"未知", "unknown", "n/a", "na", "none", "null", "-"})


def planner_evidence_types(*, has_source_text: bool = False) -> tuple[str, ...]:
    """给提示词用的证据类型清单。1.0 ``evidence_contract.planner_evidence_types`` 同形：
    稳定顺序，集合本身是唯一事实来源。"""
    types = (item.value for item in EvidenceType if has_source_text or item is not EvidenceType.SOURCE_TEXT)
    return tuple(sorted(types))


def build_prompt(*, has_source_text: bool = False) -> str:
    """规划提示词的最终形态（把注册表渲染进去）。1.0 ``goal_planner.py:113`` 同形。"""
    evidence_types = planner_evidence_types(has_source_text=has_source_text)
    return _DECLARATION_PROMPT.format(
        evidence_types="\n".join(f"- {item}" for item in evidence_types),
        source_rule=_MIXED_SOURCE_RULE if has_source_text else _PHOTO_SOURCE_RULE,
    )


def planner_response_format(*, has_source_text: bool = False) -> dict[str, Any]:
    """规划器的 JSON Schema。

    llama.cpp 的 schema 语法对 ``pattern`` / ``minLength`` 支持不稳定：复杂 schema 会直接
    500（实测 2026-10-26）。因此这里只约束**结构**（必填字段、枚举、布尔），文本层面的
    占位符与“未知”由 ``parse_declaration`` 再校验一次。``enable_thinking=false`` 同样
    必须一起发：思考 token 与语法约束冲突时，llama.cpp 会回
    “does not match the expected peg-native format”。
    """
    string = {"type": "string"}
    scope = {
        "type": "object",
        "properties": {
            "event": string,
            "time": string,
            "place": string,
            "person": string,
        },
        "additionalProperties": False,
    }
    requirement = {
        "type": "object",
        "properties": {
            "id": string,
            "evidence_type": {
                "type": "string",
                "enum": list(planner_evidence_types(has_source_text=has_source_text)),
            },
            "description": string,
            "predicate": string,
            "value_type": {"type": "string", "enum": [item.value for item in RequirementValueType]},
            "scope": scope,
            "required": {"type": "boolean"},
        },
        "required": [
            "id",
            "evidence_type",
            "description",
            "predicate",
            "value_type",
            "scope",
            "required",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "planner_declaration",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["declare", "revise"]},
                    "declaration": {
                        "type": "object",
                        "properties": {
                            "goal": string,
                            "requirements": {
                                "type": "array",
                                "minItems": MIN_REQUIREMENTS,
                                "items": requirement,
                            },
                            "initial_search": {
                                "type": "object",
                                "properties": {
                                    "query": string,
                                    "granularity": {"type": "string", "enum": ["event", "asset"]},
                                    "limit": {"type": "integer"},
                                    # 可空能力声明：模型能表达模态与真实来源，但不必填。
                                    "modalities": {
                                        "type": "array",
                                        "items": {
                                            "type": "string",
                                            "enum": sorted(SUPPORTED_MODALITIES),
                                        },
                                    },
                                    "content_sources": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                    "match": {"type": "string", "enum": ["semantic", "exact"]},
                                },
                                "required": ["query", "granularity", "limit"],
                                "additionalProperties": False,
                            },
                        },
                        "required": ["goal", "requirements", "initial_search"],
                        "additionalProperties": False,
                    },
                },
                "required": ["action", "declaration"],
                "additionalProperties": False,
            },
        },
    }


def planner_chat_template_kwargs() -> dict[str, Any]:
    """规划调用关闭 thinking。其他调用方不受影响。"""
    return {"enable_thinking": False}


def history_prompt_suffix(history: str) -> str:
    """历史对话折进 system 文本，**不要再插一条 system 消息**。

    1.0 ``goal_planner.py:115-117`` 的注释：严格 chat template（Qwen3.5/3.8、llama.cpp
    的 Jinja）要求 system 必须在开头，插入第二条会直接 400/500
    （"System message must be at the beginning"）。实测 24 题（4.9%）因此失败。
    2.0 的 ``OpenAIChatModel`` 把这条约束做成了硬检查，所以这里必须折进正文。
    """
    return "\n\n历史对话背景：\n" + history if history else ""


def correction_hint(reason: str) -> str:
    """把上一轮的失败原因翻译成给模型的修正指令（重规划用）。1.0 ``_correction_hint``。"""
    by_reason = {
        "scope_mismatch": "不要输出 scope_id 字段。相册范围由系统注入，你填任何值都是错的。",
        "invalid_planner_action": (
            '输出的 JSON 结构必须是 {"action":"declare","declaration":{"goal":"...","requirements":'
            '[{"id":"req_1","evidence_type":"...","description":"..."}]}}，并且必须完整闭合'
            "（每个 { 都要有配对的 }）。"
        ),
        "no_requirements": (
            "至少要声明一条证据需求。零需求会让这一轮一次检索都不做——"
            "即使你认为可以直接回答，也要声明取到哪些证据才算数。"
        ),
        "invalid_requirement": (
            "每条 requirement 必须带 predicate、value_type、scope、required。"
            "value_type 只能取 place/time/duration/amount/count/person/media_set/"
            "description/boolean/value；required 必须是 true 或 false；"
            "scope 必须是对象且只能有 event/time/place/person 四个键，"
            "不确定就写空对象 {}；任何字段都不能保留 <...> 占位符或写“未知”。"
        ),
    }
    return (
        "你上一次的输出无法被解析（原因：{reason}）。{hint} "
        "另外：只输出一个 JSON 对象，不要解释、不要 Markdown 代码块围栏（```）；"
        "尖括号 <...> 是占位符，必须替换成这道题的实际内容，不要把占位符原样写出来。"
        "请重新输出修正后的 JSON。"
    ).format(reason=reason, hint=by_reason.get(reason, ""))


def parse_json(raw: str) -> dict[str, Any]:
    """把模型输出解析成一个对象；对常见畸形做**有限**修复。1.0 ``_parse_json`` 逐行同构。

    三处修复各自对应一个实测失败（1.0 的注释）：

    - 剥开头/结尾的 ``` 围栏。结尾那步必须独立：模型常给出「只有结尾 ```、没有开头」
      的输出。旧写法把两步嵌在同一个 if 里，结尾的 ``` 残留 → ``json.loads`` 在非末尾
      位置报错 → 下面「补一个收尾 }」的修复路径被跳过 → 直接判 invalid_planner_action。
      实测 5 题里 4 题因此失败（模型只是漏了根对象的 ``}``，本可自动补上）。
    - 从第一个 ``{`` 开始截。
    - 只在「错误位置就在最后一个字符附近」且根括号差一个时才补 ``}``——不能在任意
      畸形上乱补，那会把一个坏输出修补成一个看似合法的错输出。
    """
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("planner did not return JSON")
    candidate = text[start:]
    # **先取第一个完整对象。** 实测 2026-10-26：模型会在 ``</think>`` 后再重复输出一个
    # JSON，``json.loads`` 因 “Extra data” 整段失败，而第一个对象本身是合法的。
    # ``raw_decode`` 只读第一个；它失败（例如缺少收尾 ``}``）时再走下面那条有限修复。
    try:
        first, _ = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError:
        first = None
    if isinstance(first, dict):
        return first
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        if exc.pos < len(candidate) - 1 or root_brace_balance(candidate) != 1:
            raise
        payload = json.loads(candidate + "}")
    if not isinstance(payload, dict):
        raise ValueError("planner action must be an object")
    return payload


def root_brace_balance(text: str) -> int:
    """未配对的对象花括号数——引号里的花括号不算语法（1.0 ``_root_brace_balance``）。"""
    balance = 0
    quoted = False
    escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "{":
            balance += 1
        elif char == "}":
            balance -= 1
    return balance


def normalize_payload(payload: Mapping[str, Any], *, scope_id: str, default_goal: str) -> dict[str, Any]:
    """把小模型可能简化的 declaration 结构归一为严格 schema。1.0 ``_normalize_payload``。

    归一的三件事：补 ``scope_id``（模型不产出它）、补 ``goal``、把 ``requirements`` 里
    的字符串/近义字段拉平。去重按 ``(evidence_type, value_type, description)``：
    同一 evidence_type 下按 value_type 拆成多条是允许的，只有内容完全相同的才丢。
    """
    if not isinstance(payload, Mapping):
        return dict(payload) if isinstance(payload, Mapping) else {}
    data = dict(payload)

    decl = data.get("declaration")
    if not isinstance(decl, dict):
        if "requirements" in data or "needs" in data:
            decl = dict(data)
            data = {"action": "declare", "declaration": decl}
        else:
            return data
    else:
        decl = dict(decl)
        data["declaration"] = decl
        # 云端端点的 json_object 模式不保证执行 schema：模型经常只给 declaration，
        # 漏掉顶层 action。声明对象存在就说明它的意图是 declare，补回来不改变语义。
        if data.get("action") not in {"declare", "revise"}:
            data["action"] = "declare"

    if not decl.get("scope_id"):
        decl["scope_id"] = scope_id
    if not decl.get("goal"):
        decl["goal"] = default_goal

    raw_requirements = decl.get("requirements") or decl.get("needs") or []
    default_scope = decl.get("scope") if isinstance(decl.get("scope"), Mapping) else {}
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for index, item in enumerate(raw_requirements if isinstance(raw_requirements, list) else []):
        if isinstance(item, str):
            evidence_type = _TYPE_ALIASES.get(item.lower(), "photo_set")
            # 旧形状（字符串需求）没有 value_type，仍按 evidence_type 去重：
            # ["photo", "image"] 是同一个意思，不应变成两条。
            fingerprint = (evidence_type, "__legacy__", "")
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            normalized.append(
                {
                    "id": f"req_{index + 1}",
                    "evidence_type": evidence_type,
                    "description": item,
                    "required": True,
                }
            )
        elif isinstance(item, Mapping):
            evidence_type = str(item.get("evidence_type") or item.get("type") or "photo_set").strip()
            evidence_type = _TYPE_ALIASES.get(evidence_type.lower(), evidence_type)
            description = str(
                item.get("description") or item.get("desc") or item.get("constraint") or ""
            )
            value_type = str(item.get("value_type") or "").strip()
            value_type = _VALUE_ALIASES.get(value_type.lower(), value_type)
            predicate = str(item.get("predicate") or "").strip() or description
            required = item.get("required", True)
            if isinstance(required, str) and required.strip().lower() in {"true", "false"}:
                required = required.strip().lower() == "true"
            item_scope = item.get("scope")
            scope_value = item_scope if isinstance(item_scope, Mapping) and item_scope else default_scope
            fingerprint = (evidence_type, value_type, description)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            normalized.append(
                {
                    "id": str(item.get("id") or f"req_{index + 1}"),
                    "evidence_type": evidence_type,
                    "description": description,
                    # **不要在这里 ``bool()``。** ``None``/字符串会被悄悄变成
                    # ``False``/``True``，而 schema 要的是显式布尔；归一阶段保留原值，
                    # 由 ``parse_declaration`` 判非法并触发一次纠正。
                    "required": required,
                    "predicate": predicate,
                    "value_type": value_type,
                    "scope": scope_value,
                }
            )
    decl["requirements"] = normalized
    return data


def parse_declaration(
    raw: str, *, scope_id: str, question: str
) -> tuple[tuple[EvidenceRequirement, ...] | None, str]:
    """解析并校验一次规划输出，返回 ``(需求, 失败原因)``。1.0 ``_parse_declaration``。

    失败原因就是重规划时回灌给模型的那句话的键，取值与 1.0 一致：
    ``invalid_planner_action`` / ``scope_mismatch`` / ``no_requirements``。
    """
    try:
        payload = parse_json(raw)
        payload = normalize_payload(payload, scope_id=scope_id, default_goal=question)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None, "invalid_planner_action"

    declaration = payload.get("declaration")
    if payload.get("action") not in {"declare", "revise"} or not isinstance(declaration, Mapping):
        return None, "invalid_planner_action"
    if str(declaration.get("scope_id") or "") != scope_id:
        return None, "scope_mismatch"

    requirements: list[EvidenceRequirement] = []
    for item in declaration.get("requirements") or []:
        if not isinstance(item, Mapping):
            return None, "invalid_planner_action"
        try:
            evidence_type = EvidenceType(str(item.get("evidence_type") or ""))
        except ValueError:
            return None, "invalid_planner_action"

        description = str(item.get("description") or "").strip()
        predicate = str(item.get("predicate") or "").strip()
        raw_value_type = str(item.get("value_type") or "").strip()
        required = item.get("required", True)
        if not description or not predicate or _ANGLE_PLACEHOLDER.search(description):
            return None, "invalid_requirement"
        try:
            value_type = RequirementValueType(raw_value_type)
        except ValueError:
            return None, "invalid_requirement"
        if not isinstance(required, bool):
            return None, "invalid_requirement"

        raw_scope = item.get("scope", {})
        if not isinstance(raw_scope, Mapping):
            return None, "invalid_requirement"
        scope: list[tuple[str, str]] = []
        for key, value in raw_scope.items():
            key_text = str(key)
            if key_text not in REQUIREMENT_SCOPE_KEYS:
                return None, "invalid_requirement"
            value_text = str(value or "").strip()
            # **空值/未知/占位符的 scope 键直接丢弃，不让整条规划失败。**
            # 这些键本来就是可选的；模型写 ``person: ""`` 或 ``time: "未知"`` 只说明
            # 它没有这条信息，重试三次仍会得到同样的输出，最后变成 planner_blocked。
            # 丢弃不丢语义，保留其余可用的 scope。
            if not value_text or _ANGLE_PLACEHOLDER.search(value_text):
                continue
            if value_text.lower() in _UNKNOWN_SCOPE_VALUES:
                continue
            scope.append((key_text, value_text))

        requirements.append(
            EvidenceRequirement(
                id=str(item.get("id") or f"req_{len(requirements) + 1}"),
                evidence_type=evidence_type,
                description=description,
                required=required,
                predicate=predicate,
                value_type=value_type,
                scope=tuple(sorted(scope)),
            )
        )
    if len(requirements) < MIN_REQUIREMENTS:
        return None, "no_requirements"
    return tuple(requirements), ""


def _initial_search_list(value: object, *, name: str) -> tuple[str, ...]:
    """首搜的模态/来源列表。单值字符串也接受；认不出的值由调用方判非法。"""
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, (str, int, float)) for item in value):
            raise ValueError(f"{name} 必须是字符串数组")
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"{name} 必须是字符串或字符串数组")


def parse_initial_search(raw: str) -> tuple[dict[str, Any] | None, str]:
    """从规划原文里取 ``initial_search``。

    与需求解析分开校验：规划有效但首搜参数无效时，保留需求，把参数问题交主 Agent 修正。
    返回 ``(原始参数字典或 None, 错误码)``；查询为空表示“不首搜”。

    首搜直接使用 P4 的 ``search_memories`` 契约，因此模态/来源/匹配方式在这里先按同一张
    白名单校验；省略时保持旧行为（图片默认 limit=20），不额外塞默认模态。
    """
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None, "invalid_planner_action"
    declaration = payload.get("declaration") if isinstance(payload, Mapping) else None
    if not isinstance(declaration, Mapping):
        return None, "invalid_planner_action"
    value = declaration.get("initial_search")
    if value is None:
        return None, ""
    if not isinstance(value, Mapping):
        return None, "invalid_initial_search"
    query = str(value.get("query") or "").strip()
    if not query:
        return None, ""
    granularity = str(value.get("granularity") or "").strip().lower()
    if granularity not in {"event", "asset"}:
        return None, "invalid_initial_search_granularity"
    try:
        modalities = _initial_search_list(value.get("modalities"), name="modalities")
        content_sources = _initial_search_list(
            value.get("content_sources"), name="content_sources"
        )
    except ValueError:
        return None, "invalid_initial_search"
    if any(item not in SUPPORTED_MODALITIES for item in modalities):
        return None, "invalid_initial_search_modalities"
    if any(item not in CONTENT_SOURCE_FIELDS for item in content_sources):
        return None, "invalid_initial_search_sources"
    match = str(value.get("match") or "").strip().lower()
    if match and match not in {"semantic", "exact"}:
        return None, "invalid_initial_search_match"
    try:
        limit = int(value.get("limit") or 20)
    except (TypeError, ValueError):
        limit = 20
    result: dict[str, Any] = {
        "query": query,
        "granularity": granularity,
        "limit": min(100, max(1, limit)),
    }
    # 只在模型真的声明时才带可选键：旧调用（只有 query/granularity/limit）的
    # 输出形状保持不变，主 Agent 仍按 P4 的默认值执行。
    if modalities:
        result["modalities"] = list(modalities)
    if content_sources:
        result["content_sources"] = list(content_sources)
    if match:
        result["match"] = match
    return result, ""


def requirements_of(goal_type: EvidenceType) -> EvidenceRequirement:
    """按类型造一条需求——给「规划失败但必须给出一条」的收尾用。"""
    descriptions = {
        EvidenceType.PHOTO_SET: "从记忆里取到与问题相关的原图、原视频或事件/视频组。",
        EvidenceType.DELIVERED_PHOTO: "把要展示的原图/原视频交接给用户，让它们真的能打开。",
        EvidenceType.PERSON_PROFILE: "读取这位已确认人物的家庭角色。",
    }
    return EvidenceRequirement(
        id=f"req_{goal_type.value}",
        evidence_type=goal_type,
        description=descriptions[goal_type],
    )


def json_output_fact(raw: str | None = None) -> dict[str, Any]:
    """记录明确要求 JSON 对象的调用；语法与业务字段校验分开统计。"""
    valid: bool | None = None
    if raw is not None:
        try:
            valid = isinstance(json.loads(raw), dict)
        except (TypeError, ValueError):
            valid = False
    return {"required": True, "attempted": raw is not None, "json_object_valid": valid}
