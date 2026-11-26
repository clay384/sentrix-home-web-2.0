"""把一次观察的语义文本变成文本向量：嵌入 → 写进 semantic / episodic 两个空间。

对应 1.0 ``backend/pipeline.py:333-344``。**它是 text_ann 通道的存在前提**：
没有写进去的文本向量，`RetrieveTextAnn` 接上去只会永远返回空，而「空」与「没接」
在读数上分不开。

## 三条照抄 1.0

**一、同一条向量写三行。** 1.0 ``pipeline.py:342-344``：

    episodic / observation   metadata={"asset_id":…, "event_id":…}
    episodic / event         metadata={"observation_id":…}
    semantic / observation   metadata={"asset_id":…, "event_id":…}

`asset_id` 那一条是**召回能不能落地**的关键——ANN 命中的是 observation，
而候选要按 Asset 交付，`text_ann` 就是靠这个 metadata 映回去的（1.0
``retrieval/text_ann.py`` 的模块注释）。

**二、写在事件归并之后。** 1.0 在 ``pipeline.py:324`` 归并完事件才写向量，
注释写着「Update the same vector with its final event link **after selection**」——
先写会导致 `event_id` 恒为空，而那条 metadata 只在召回时用得到，
**错了不会有任何报错**，只是事件维度的扩展永远失效。

**三、空向量不写。** 与 ``IndexAssetVisual`` 同一条：1.0 拿到空向量照样 upsert，
于是「这条观察没有文本向量」在整条链路上不可见。

## 一处与 1.0 的差异（记在 s6-deviations）

1.0 拼的是八个字段：``caption`` / ``activity`` / ``place`` / ``ocr_text`` /
``transcript`` / ``clothing`` / ``facts`` / ``detail.visible_details``。
2.0 的 ``Observation`` 缺两个：

- ``transcript`` —— 视频/音频的转写，属于 S8（设计 §8）。**不是遗漏，是那一侧还没做**；
- ``detail.visible_details`` —— 2.0 把它提升成了结构化的 ``objects`` 元组
  （``Observation`` 的字段注释：S4 把散在 ``*_json`` 里的语义字段提升成正式成员）。
  取 ``objects`` 而不是重新解析 JSON blob，正是那次提升要解决的问题。

**所以文本内容与 1.0 不完全相同**，这会让同一张图的向量与 1.0 不可比。
本切片接受这一点：2.0 与 1.0 的向量本来就不该混用（模型与维度都不同），
可比的只有「同一版 2.0 内部写入与查询一致」。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from sentrix.domain.media.models import Observation
from sentrix.domain.media.text_chunks import TextChunk
from sentrix.domain.retrieval import scheme
from sentrix.domain.retrieval.ports import TextEmbedder, VectorRecord, VectorRepository

log = logging.getLogger("sentrix.retrieval.index_observation_text")

OBSERVATION_SOURCE = "observation"
EVENT_SOURCE = "event"


@dataclass(frozen=True, slots=True)
class TextIndexOutcome:
    """写没写成、写了几行、为什么没成。

    ``rows`` 与 ``indexed`` 分开：幂等命中时 ``indexed=True`` 而 ``rows=0``，
    这两件事在日志里必须分得开——前者是「早就有」，后者是「刚写上」。
    """

    indexed: bool
    rows: int = 0
    reason: str = ""


def compose_text(observation: Observation, person_text: str = "") -> str:
    """观察 → 一段可嵌入的文本。**原有字段顺序不变**，新字段只追加在尾部。

    顺序本身不影响向量质量，但它决定了「同一份数据两次跑出来的文本是否逐字相同」——
    而幂等判据（``has_vector``）判的是 model_name，不是文本；所以新增字段只能追加，
    不能插进旧顺序中间。``person_text`` 是同一张图里当前有效的脸级描述，去重后并入
    这一次图片文本嵌入；不产生 per-face 向量。
    """
    facts_text = " ".join(f"{fact.subject} {fact.predicate} {fact.object}" for fact in observation.facts)
    person_parts = tuple(dict.fromkeys(part.strip() for part in person_text.split("\n") if part.strip()))
    return " ".join(
        part
        for part in (
            observation.caption,
            observation.source_text,
            observation.activity,
            observation.place,
            observation.ocr_text,
            " ".join(observation.clothing),
            facts_text,
            " ".join(observation.objects),
            observation.detail_caption,
            " ".join(observation.tags),
            " ".join(person_parts),
        )
        if part
    ).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class IndexObservationText:
    """写入侧。构造参数与 ``IndexAssetVisual`` 对称：embedder + 权威仓储。"""

    def __init__(
        self,
        *,
        embedder: TextEmbedder,
        vectors: VectorRepository,
        source_projection: Callable[[str], object] | None = None,
    ) -> None:
        self._embedder = embedder
        self._vectors = vectors
        self._source_projection = source_projection

    def index_document(self, observation: Observation, chunks: Sequence[TextChunk]) -> TextIndexOutcome:
        rows = 0
        for index, chunk in enumerate(chunks):
            source_id = observation.id if index == 0 else f"{observation.id}:chunk:{index}"
            if all(
                self._vectors.has_vector(
                    space=space,
                    source_type=OBSERVATION_SOURCE,
                    source_id=source_id,
                    model_name=self._embedder.model_id,
                )
                for space in (scheme.SEMANTIC_SPACE, scheme.EPISODIC_SPACE)
            ):
                continue
            vector = self._embedder.embed_query(chunk.text)
            if not vector or len(vector) != self._embedder.dimension:
                raise ValueError("文档嵌入未完成，可用同一来源ID重试补齐")
            for record in self._records(
                replace(observation, id=source_id),
                None,
                tuple(float(v) for v in vector),
                text_hash=_text_hash(chunk.text),
            ):
                self._vectors.upsert(
                    replace(
                        record,
                        metadata={
                            **record.metadata,
                            "observation_id": observation.id,
                            "start_offset": str(chunk.start),
                            "end_offset": str(chunk.end),
                            "chunk_index": str(index),
                            "chunk_count": str(len(chunks)),
                            "chunk_protocol": chunk.protocol,
                        },
                    )
                )
                rows += 1
        return TextIndexOutcome(indexed=True, rows=rows)

    def index(
        self,
        observation: Observation,
        event_id: str | None,
        *,
        person_text: str = "",
        force: bool = False,
        text_unchanged_ok: bool = False,
    ) -> TextIndexOutcome:
        """``text_unchanged_ok`` 用于修正同步：revision 可能因姓名/归属变化而递增，
        但嵌入文本逐字未变；此时不能 force 重算整段嵌入。"""
        text = compose_text(observation, person_text)
        if not text:
            # 1.0 拼完可能得到空串（一条什么都没观察到的观察）。空串不该去打一次
            # sidecar——那是一次注定拿到零向量的往返。
            return TextIndexOutcome(indexed=False, reason="empty_text")

        # 共同词法投影只读当前字段，零模型调用；失败不影响文本向量主链路。
        self._project_source(observation.id)

        if not force and self._already_indexed(
            observation, _text_hash(text), ignore_revision=text_unchanged_ok
        ):
            return TextIndexOutcome(indexed=True, reason="already_indexed")

        vector = self._embedder.embed_query(text)
        if not vector:
            # 到这里说明适配器已经记过 load_error 了；这里只负责不让它变成一次
            # 「导入成功但没有文本向量」的静默成功。
            return TextIndexOutcome(indexed=False, reason="embedding_unavailable")
        if len(vector) != self._embedder.dimension:
            # 维度不一致**在检索侧不报错**，只是永远算不出相似度——所以在这里挡掉。
            return TextIndexOutcome(
                indexed=False,
                reason=f"dimension_mismatch:{len(vector)}!={self._embedder.dimension}",
            )

        values = tuple(float(value) for value in vector)
        records = self._records(observation, event_id, values, text_hash=_text_hash(text))
        for record in records:
            self._vectors.upsert(record)
        # ``event_id`` 为 ``None`` 时少写一行。**1.0 里这条路走不到**——它总是先把观察
        # 归并进一个事件再写向量（``pipeline.py:324``）。2.0 的事件归并是可选的协作者，
        # 所以这里留一条退路：没有事件就只写观察那两行，语义空间照样可检索。
        return TextIndexOutcome(indexed=True, rows=len(records), reason="" if event_id else "no_event")

    def _project_source(self, observation_id: str) -> None:
        if self._source_projection is None:
            return
        try:
            self._source_projection(observation_id)
        except Exception as error:  # noqa: BLE001 - 投影失败不影响文本向量
            log.warning("观察来源投影失败（observation=%s）: %s", observation_id, error)

    def _already_indexed(
        self, observation: Observation, text_hash: str, *, ignore_revision: bool = False
    ) -> bool:
        """幂等必须按**内容依赖**判：source_id 存在不等于向量来自当前文本。

        旧行没有 ``text_hash`` 时返回 False（unverified），宁可重算一次，也不能把
        旧向量贴上新版本号。三行是同一次调用写的，只查 ``semantic/observation`` 一行。
        """
        record = self._vectors.get(
            space=scheme.SEMANTIC_SPACE,
            source_type=OBSERVATION_SOURCE,
            source_id=observation.id,
            model_name=self._embedder.model_id,
        )
        if record is None:
            return False
        if str(record.metadata.get("text_hash") or "") != text_hash:
            return False
        return ignore_revision or str(record.metadata.get("revision") or "") == str(
            observation.revision
        )

    def _records(
        self,
        observation: Observation,
        event_id: str | None,
        vector: tuple[float, ...],
        *,
        text_hash: str = "",
    ) -> tuple[VectorRecord, ...]:
        # 字段逐个写出来而不用 ``**common``：字典展开会让 mypy 把值推成 ``object``，
        # 于是 ``VectorRecord`` 的每个字段都成了 arg-type 错误——而那条错误指向的是
        # 展开处，不是真正写错的那个字段名。
        def record(space: str, source_type: str, source_id: str, metadata: dict[str, str]) -> VectorRecord:
            return VectorRecord(
                scope_id=observation.scope_id,
                space=space,
                source_type=source_type,
                source_id=source_id,
                model_name=self._embedder.model_id,
                vector=vector,
                metadata=metadata,
            )

        observation_meta = {
            "asset_id": observation.asset_id,
            "event_id": event_id or "",
            "revision": str(observation.revision),
            "text_hash": text_hash,
        }
        records = [
            record(scheme.EPISODIC_SPACE, OBSERVATION_SOURCE, observation.id, dict(observation_meta)),
            record(scheme.SEMANTIC_SPACE, OBSERVATION_SOURCE, observation.id, dict(observation_meta)),
        ]
        if event_id:
            # 事件那一行不带 asset_id——1.0 只给了 observation_id，而它的用途是
            # 「按事件扩展」（adjacency 那条边，1.0 里关着）。照抄形状，不顺手加。
            records.insert(
                1,
                record(
                    scheme.EPISODIC_SPACE,
                    EVENT_SOURCE,
                    event_id,
                    {"observation_id": observation.id},
                ),
            )
        return tuple(records)
