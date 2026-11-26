"""D08 能力归一化 RRF 的纯规则测试。

公式冻结为 ``R(r)=61/(60+r)``、``S(o)=Σw_c R(rank_c)/Σw_c (c∈E(o))``。
本文件钉住三件事：未命中为 0 但**不删分母**、不适用通道**不进分母**、同一目标每个
逻辑通道最多一票。
"""

from sentrix.domain.retrieval.fusion import (
    CAPABILITY_RRF_K,
    RRF_K,
    best_rank_per_channel,
    capability_contributions,
    capability_normalized_rrf,
)


def test_constants_match_frozen_formula() -> None:
    assert CAPABILITY_RRF_K == 60 == RRF_K


def test_rank_one_is_rrf_61_over_61() -> None:
    score = capability_normalized_rrf({"visual_ann": 1}, applicable_channels=("visual_ann",))
    assert score == 61 / 61


def test_two_equal_channels_average_their_rrf() -> None:
    score = capability_normalized_rrf(
        {"visual_ann": 1, "text_ann": 2},
        applicable_channels=("visual_ann", "text_ann"),
    )
    assert score == (61 / 61 + 61 / 62) / 2


def test_missing_channel_keeps_denominator() -> None:
    """未命中/索引缺失不是“不适用”：分子 0，分母保留。"""
    missed = capability_normalized_rrf(
        {"visual_ann": 1}, applicable_channels=("visual_ann", "text_ann")
    )
    assert missed == (61 / 61) / 2


def test_inapplicable_channel_is_excluded_from_denominator() -> None:
    """E(o) 之外的通道既不投票也不进分母；它出现在 ranks 里也不能抬高/拉低。"""
    score = capability_normalized_rrf(
        {"visual_ann": 1, "audio": 1},
        applicable_channels=("visual_ann",),
    )
    assert score == 61 / 61
    rows = capability_contributions(
        {"visual_ann": 1, "audio": 1}, applicable_channels=("visual_ann",)
    )
    assert [row.channel for row in rows] == ["visual_ann"]


def test_explicit_weights_are_used() -> None:
    score = capability_normalized_rrf(
        {"visual_ann": 1},
        applicable_channels=("visual_ann", "text_ann"),
        weights={"visual_ann": 2.0, "text_ann": 1.0},
    )
    assert score == (2.0 * (61 / 61)) / 3.0


def test_zero_or_missing_rank_is_zero_contribution() -> None:
    rows = capability_contributions(
        {"visual_ann": 0}, applicable_channels=("visual_ann", "text_ann")
    )
    assert rows[0].rrf == 0.0 and rows[0].contribution == 0.0
    assert rows[1].rank == 0 and rows[1].rrf == 0.0


def test_empty_applicable_channels_yield_zero() -> None:
    assert capability_normalized_rrf({}, applicable_channels=()) == 0.0


def test_one_vote_per_logical_channel_keeps_best_rank() -> None:
    """同一 root 的多帧/多观察命中压成一个名次，不把存储副本当更多佐证。"""
    ranks = best_rank_per_channel(
        [("visual_ann", 5), ("visual_ann", 2), ("visual_ann", 9), ("lexical", 3)]
    )
    assert ranks == {"visual_ann": 2, "lexical": 3}
    score = capability_normalized_rrf(
        ranks, applicable_channels=("visual_ann", "lexical")
    )
    assert score == (61 / 62 + 61 / 63) / 2
