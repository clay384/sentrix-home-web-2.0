"""出现可信状态与姓名授权：发布、读取、统计共用同一判定。

产品策略是 ``user_verified_only``：``auto_trusted`` 本轮不启用，只有
``user_verified`` 才能释放姓名。``candidate`` / ``local_only`` / ``rejected`` 一律
输出稳定标签和本图描述；确认了实体不等于确认它名下的每张脸。

这个模块只做纯规则，不读库、不调用模型。任何“把 confirmed 实体名覆盖到 candidate
出现上”的路径都必须经过这里，而不是各自实现一套启发式。
"""

from __future__ import annotations

from sentrix.domain.identity.models import PersonOccurrenceRecord
from sentrix.domain.media.memory_refs import stable_person_label

NAME_RELEASE_POLICY = "user_verified_only"

#: 允许释放姓名的出现状态。``auto_trusted`` 刻意不在里面——开关关闭时把它算进来
#: 等于绕过产品决策。
NAME_AUTHORIZED_STATES = frozenset({"user_verified"})

#: 已知状态。未知值保留为 unknown，不默认成成功。
KNOWN_STATES = frozenset({"user_verified", "auto_trusted", "candidate", "local_only", "rejected"})


def normalize_state(value: object) -> str:
    state = str(value or "").strip()
    return state if state in KNOWN_STATES else "unknown"


def name_authorized(state: object) -> bool:
    return normalize_state(state) in NAME_AUTHORIZED_STATES


def is_pending(state: object) -> bool:
    return not name_authorized(state)


def release_name(state: object, name: str) -> str:
    """只有获准状态才返回姓名；其余一律空串，不用标签内容反推身份。"""
    if not name_authorized(state):
        return ""
    return str(name or "").strip()


def occurrence_name(record: PersonOccurrenceRecord) -> str:
    return release_name(record.identity_state, record.display_label)


def occurrence_label(record: PersonOccurrenceRecord) -> str:
    """模型可见的人物标签。获准状态用姓名，否则保留已有的稳定标签。

    已有 ``本图…`` / ``人物…`` 标签是稳定标识，不因为身份未确认就换一个；
    看起来像姓名的文本也不会被当成姓名使用。
    """
    name = occurrence_name(record)
    if name:
        return name
    label = str(record.display_label or "")
    if label.startswith(("人物…", "本图…")):
        return label
    return stable_person_label(record.person_id or "")


def participant_name(status: str, name: str) -> str:
    """事件参与者本身是用户维护的确认关系；只在该事件没有同人 face 出现时可用。"""
    if str(status or "") == "confirmed" and name:
        return str(name)
    return ""


def aggregate_states(states: object) -> tuple[str, ...]:
    return tuple(sorted({normalize_state(item) for item in states or ()}))


def group_has_authorized_name(states: object) -> bool:
    return any(name_authorized(state) for state in aggregate_states(states))
