"""候选融合：加权 RRF + 证据分级。纯函数，零 IO。

对应 1.0 ``backend/retrieval/fusion.py``。数值全部取自
``docs/refactor/behaviour-baseline.md`` 的冻结项：

- ``RRF_K = 60``（Cormack 2009 的常数）
- anchor 通道 +1.0
- 冻结通道权重 visual 2.5 / lexical 1.0 / text 0.5 / metadata 1.0 / entity 1.0 /
  adjacency 0.5；graph 的 0.5 是新能力的应用层覆盖，不改冻结基线常量。

权重不是拍脑袋：R7 消融里 chinese-clip 视觉 r10=0.887、词法 0.373、文本 0.158，
平权 RRF 会让弱通道把强通道稀释掉，混合反而低于纯视觉。改任何一个数字前先改基线。

通道分三类：
- **anchor**（metadata / entity）：确定性锚点，融合后加固定加成；
- **semantic**（lexical / visual_ann / text_ann）：只按 RRF 名次融合；
- **expander**（adjacency / graph）：继承种子，不独立提升；graph 是新的可选派生通道，
  adjacency 仍按冻结契约保留但不重新启用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sentrix.domain.retrieval.models import CandidateHit, FusedCandidate

RRF_K = 60
ANCHOR_BOOST = 1.0

ANCHOR_CHANNELS = ("metadata", "entity")
EXPANDER_CHANNELS = ("adjacency", "graph")

DEFAULT_CHANNEL_WEIGHTS: Mapping[str, float] = {
    "visual_ann": 2.5,
    "lexical": 1.0,
    "text_ann": 0.5,
    "metadata": 1.0,
    "entity": 1.0,
    "adjacency": 0.5,
}


def weighted_rrf_score(ranks: Mapping[str, int], weights: Mapping[str, float], k: int = RRF_K) -> float:
    """``sum(weight[channel] / (k + rank))``；未登记的通道按 1.0 计权。"""
    return sum(weights.get(channel, 1.0) / (k + rank) for channel, rank in ranks.items())


def evidence_class_for(channel: str) -> str:
    if channel in ANCHOR_CHANNELS:
        return "anchor"
    if channel in EXPANDER_CHANNELS:
        return "expander"
    return "semantic"


def fuse(
    channel_hits: Mapping[str, Sequence[CandidateHit]],
    *,
    k: int = RRF_K,
    anchor_boost: float = ANCHOR_BOOST,
    channel_weights: Mapping[str, float] | None = None,
) -> list[FusedCandidate]:
    """把各通道的排名结果合并成一份融合排名。

    与 1.0 的两处行为差异：

    1. 名次取自 ``hit.rank``，不取列表下标。1.0 用 ``enumerate``，命中列表一旦
       不是按名次排好的，算出来的分数与命中自报的名次就会对不上，而且不报错。
    2. 同分时按 ``asset_id`` 升序稳定排序。1.0 用 ``sort(reverse=True)``，同分
       名次取决于调用方传通道的先后，同一份数据换个调用顺序就换一套结果。
    """
    weights = DEFAULT_CHANNEL_WEIGHTS if channel_weights is None else channel_weights
    candidates: dict[str, FusedCandidate] = {}

    for channel, hits in channel_hits.items():
        for hit in hits:
            candidate = candidates.get(hit.asset_id)
            if candidate is None:
                candidate = FusedCandidate(
                    asset_id=hit.asset_id,
                    score=0.0,
                    channels={},
                    raw_scores={},
                    evidence_class=evidence_class_for(channel),
                )
                candidates[hit.asset_id] = candidate
            # dataclass 是 frozen 的，累加通过重建完成——避免把可变状态漏给调用方。
            channels = {**candidate.channels, channel: hit.rank}
            raw_scores = {**candidate.raw_scores, channel: hit.raw_score}
            score = weighted_rrf_score(channels, weights, k=k)
            if candidate.evidence_class == "anchor":
                score += anchor_boost
            candidates[hit.asset_id] = FusedCandidate(
                asset_id=hit.asset_id,
                score=score,
                channels=channels,
                raw_scores=raw_scores,
                evidence_class=candidate.evidence_class,
            )

    return sorted(candidates.values(), key=lambda item: (-item.score, item.asset_id))


# ---- 能力归一化 RRF（D08）：未来跨视觉/文本/纯音频组合的纯规则 -------------------
#
# 普通 image/video 资产仍走上面的 ``fuse``（冻结的 2.5/1/0.5 权重）。下面这条规则只
# 给「请求允许的通道 × 资产固有能力」这种组合用，当前 image/video 请求不进入这个
# profile。公式冻结为：
#
#   R(r) = 61 / (60 + r)；未命中 = 0
#   S(o) = Σ[w_c × R(rank_c(o))] / Σ[w_c，c ∈ E(o)]
#
# E(o) 必须在看结果之前确定：它只由「请求允许的通道」与「资产固有能力」决定。
# 「本来不适用」的通道不进分母；而没命中 / 字段为空 / 服务失败 / 索引缺失都不算
# 不适用，分母保留、分子记 0。每个目标每个逻辑通道最多一票。

CAPABILITY_RRF_K = RRF_K


@dataclass(frozen=True, slots=True)
class CapabilityContribution:
    """一条通道对某个目标的归一化贡献，供 ranking_details 使用。"""

    channel: str
    applicable: bool
    rank: int
    weight: float
    rrf: float
    contribution: float


def best_rank_per_channel(hits: Sequence[tuple[str, int]]) -> dict[str, int]:
    """把同一目标的原始命中压成「每逻辑通道一票」，取该通道最好名次。

    视频多帧命中同一 root、同一观察的语义/episodic 副本都会在这里被合并；存储副本
    和帧数不能变成更多佐证。
    """
    best: dict[str, int] = {}
    for channel, rank in hits:
        if rank <= 0:
            continue
        current = best.get(channel)
        if current is None or rank < current:
            best[channel] = rank
    return best


def capability_contributions(
    ranks: Mapping[str, int],
    *,
    applicable_channels: Sequence[str],
    weights: Mapping[str, float] | None = None,
    k: int = CAPABILITY_RRF_K,
) -> tuple[CapabilityContribution, ...]:
    """逐通道展开归一化 RRF；``ranks`` 里不属于 E(o) 的通道直接忽略。

    返回顺序与 ``applicable_channels`` 去重后的顺序一致。``ranks`` 中 rank<=0 或缺项
    视为「未命中」：``rrf=0``，但权重仍留在分母里。
    """
    applicable: list[str] = []
    seen: set[str] = set()
    for channel in applicable_channels:
        if channel in seen:
            continue
        seen.add(channel)
        applicable.append(channel)
    rows: list[CapabilityContribution] = []
    for channel in applicable:
        weight = float(weights.get(channel, 1.0)) if weights is not None else 1.0
        rank = int(ranks.get(channel, 0) or 0)
        rrf = (k + 1) / (k + rank) if rank > 0 else 0.0
        rows.append(
            CapabilityContribution(
                channel=channel,
                applicable=True,
                rank=rank if rank > 0 else 0,
                weight=weight,
                rrf=rrf,
                contribution=weight * rrf,
            )
        )
    return tuple(rows)


def capability_normalized_rrf(
    ranks: Mapping[str, int],
    *,
    applicable_channels: Sequence[str],
    weights: Mapping[str, float] | None = None,
    k: int = CAPABILITY_RRF_K,
) -> float:
    """D08 公式的标量值；不适用通道不进分母，缺索引/失败/未命中不删分母。"""
    rows = capability_contributions(
        ranks, applicable_channels=applicable_channels, weights=weights, k=k
    )
    denominator = sum(row.weight for row in rows if row.applicable)
    if denominator <= 0:
        return 0.0
    numerator = sum(row.contribution for row in rows if row.applicable)
    return numerator / denominator
