"""视频原生引用的媒体映射：帧/组/场景落到同一 root，定位与 0 秒不丢。"""

from __future__ import annotations

from photobench.domain.evaluation.contract import MEDIA_MAPPING_VERSION
from photobench.domain.evaluation.media import delivered_media_aliases, media_metrics_for_sets
from photobench.domain.runs.execution import (
    event_member_expansion,
    index_assets_by_name,
    media_mapping_complete,
    modality_metrics,
    resolve_predicted_media,
    retrieved_candidate_refs,
    retrieved_member_refs,
    selected_media_refs,
)


def assets():
    return [
        {"id": "v1", "file_name": "clip.mp4", "media_type": "video"},
        {
            "id": "k1",
            "file_name": "clip_0001.jpg",
            "media_type": "image",
            "derived_kind": "video_keyframe",
            "parent_asset_id": "v1",
            "source_timestamp_sec": 12.5,
        },
        {
            "id": "k0",
            "file_name": "clip_0000.jpg",
            "media_type": "image",
            "derived_kind": "video_keyframe",
            "parent_asset_id": "v1",
            "source_timestamp_sec": 0.0,
        },
        {"id": "img1", "file_name": "a.jpg", "media_type": "image"},
    ]


def test_frame_group_scene_and_video_refs_share_the_root_and_keep_locators():
    by_name = index_assets_by_name(assets())
    resolved = resolve_predicted_media(
        [
            {"asset_id": "v1", "source_kind": "video_asset", "root_asset_id": "v1"},
            {
                "asset_id": "k1",
                "source_kind": "video_keyframe",
                "root_asset_id": "v1",
                "source_start_sec": 12.5,
            },
            {
                "event_id": "v1:group:2",
                "source_kind": "video_group",
                "root_asset_id": "v1",
                "source_start_sec": 0.0,
                "source_end_sec": 8.0,
                "read_fingerprint": "group-native-fingerprint",
                "native_locator": {"first_frame_sec": 0.0, "last_frame_sec": 8.0},
            },
            {
                "event_id": "scene-1",
                "source_kind": "video_scene",
                "root_asset_id": "v1",
                "native_locator": {"source_start_sec": 30.0, "source_end_sec": 40.0},
            },
        ],
        by_name,
    )

    assert {item["media_id"] for item in resolved} == {"clip"}
    assert {item["root_asset_id"] for item in resolved} == {"v1"}
    assert all(item["media_type"] == "video" for item in resolved)
    assert all(
        item["mapping_status"] == "ok" and item["mapping_version"] == MEDIA_MAPPING_VERSION
        for item in resolved
    )

    group = next(item for item in resolved if item.get("event_id") == "v1:group:2")
    scene = next(item for item in resolved if item.get("event_id") == "scene-1")
    keyframe = next(item for item in resolved if item.get("source_keyframe_asset_id") == "k1")
    assert (group["source_start_sec"], group["source_end_sec"]) == (0.0, 8.0)
    assert (scene["source_start_sec"], scene["source_end_sec"]) == (30.0, 40.0)
    assert keyframe["source_start_sec"] == 12.5
    # 视频组没有图片文档 revision；原生指纹必须保留下来做一致性命中。
    assert group["read_fingerprint"] == "group-native-fingerprint"
    assert group["native_locator"] == {"first_frame_sec": 0.0, "last_frame_sec": 8.0}


def test_group_id_fallback_is_deterministic_when_root_asset_is_omitted():
    # 组 id 的稳定格式自带源视频 id；缺失 root 时可用它确定性回落，而不是猜。
    group = resolve_predicted_media(
        [{"event_id": "v1:group:2", "source_kind": "video_group"}],
        index_assets_by_name(assets()),
    )[0]
    assert group["root_asset_id"] == "v1"
    assert group["media_id"] == "clip"
    assert group["mapping_status"] == "ok"


def test_zero_second_source_time_is_preserved_on_both_paths():
    by_name = index_assets_by_name(assets())

    # 旧调用（纯 asset id）也不能用 `value or fallback` 把 0 秒吃掉。
    legacy = resolve_predicted_media(["k0"], by_name)[0]
    assert legacy["source_timestamp_sec"] == 0.0

    typed = resolve_predicted_media(
        [
            {
                "asset_id": "k0",
                "source_kind": "video_keyframe",
                "root_asset_id": "v1",
                "source_start_sec": 0.0,
            }
        ],
        by_name,
    )[0]
    assert typed["source_start_sec"] == 0.0
    assert typed["source_timestamp_sec"] == 0.0

    group = resolve_predicted_media(
        [
            {
                "event_id": "v1:group:0",
                "source_kind": "video_group",
                "root_asset_id": "v1",
                "native_locator": {"first_frame_sec": 0.0, "last_frame_sec": 5.0},
            }
        ],
        by_name,
    )[0]
    assert group["source_start_sec"] == 0.0


def test_unavailable_root_is_not_scored_as_a_fake_zero_or_pass():
    by_name = index_assets_by_name(assets())
    resolved = resolve_predicted_media(
        [
            {
                "event_id": "v9:group:0",
                "source_kind": "video_group",
                "root_asset_id": "missing",
                "source_start_sec": 0.0,
            }
        ],
        by_name,
    )
    assert len(resolved) == 1
    assert resolved[0]["mapping_status"] == "unavailable"
    assert resolved[0]["mapping_reason"] == "root_asset_missing"
    assert resolved[0]["media_id"] == ""
    assert media_mapping_complete(resolved) is False

    row = {
        "retrieval_media_refs": [{"media_type": "video", "media_id": "clip"}],
    }
    record = {
        **row,
        "predicted_media": resolved,
        "media_mapping_complete": False,
    }
    metrics = media_metrics_for_sets({}, row, record, [], retrieval_available=True)
    assert metrics["delivery"]["status"] == "unavailable"
    assert metrics["delivery"]["recall"] is None
    assert metrics["delivery"]["mapping_version"] == MEDIA_MAPPING_VERSION

    # 诊断口径同样不把失败映射算成「预测到了」。
    triplet = modality_metrics(row["retrieval_media_refs"], resolved)
    assert triplet["media"]["predicted"] == 0
    assert modality_metrics(row["retrieval_media_refs"], resolved, available=False)["media"][
        "recall"
    ] is None


def test_event_members_are_taken_from_the_run_return_not_current_membership():
    turn = {
        "attachments": [
            {
                "handle": "event_1",
                "object_kind": "event",
                "event_id": "v1:group:2",
                "source_kind": "video_group",
                "root_asset_id": "v1",
                "source_start_sec": 0.0,
                "source_end_sec": 8.0,
            }
        ],
        "trace": {
            "candidate_objects": [
                {
                    "result_set_id": "rs1",
                    "handle": "photo_1",
                    "object_kind": "asset",
                    "object_id": "img1",
                    "source_kind": "image_asset",
                    "root_asset_id": "",
                    "native_locator": {},
                }
            ],
            "retrieval_observations": {
                "version": 1,
                "complete": True,
                "asset_ids": ["img1"],
                "member_asset_ids": ["k1", "k0"],
                "read_expanded_asset_ids": ["k1", "k0", "k2"],
            },
        },
    }
    by_name = index_assets_by_name(assets())

    # 直接候选与事件成员分层：交付的视频组不会冒充「召回候选」。
    candidate_media = resolve_predicted_media(retrieved_candidate_refs(turn), by_name)
    assert [item["media_id"] for item in candidate_media] == ["a.jpg"]

    member_refs = retrieved_member_refs(turn)
    assert [ref["asset_id"] for ref in member_refs] == ["k1", "k0"]
    member_media = resolve_predicted_media(member_refs, by_name)
    assert {item["root_asset_id"] for item in member_media} == {"v1"}
    assert {item["media_id"] for item in member_media} == {"clip"}

    expansion = event_member_expansion(turn)
    assert expansion["basis"] == "run_returned_members"
    assert expansion["current_members_reread"] is False
    assert expansion["read_minus_returned"] == ["k2"]

    # 交付层单独记录；它不是候选层。
    delivered = resolve_predicted_media(selected_media_refs(turn), by_name)
    assert [item.get("event_id") for item in delivered] == ["v1:group:2"]


def test_candidate_objects_map_video_events_to_the_root_by_identity_not_order():
    turn = {
        "trace": {
            "candidate_objects": [
                {
                    "result_set_id": "rs1",
                    "handle": "event_2",
                    "object_kind": "event",
                    "object_id": "v1:group:2",
                    "source_kind": "video_group",
                    "root_asset_id": "v1",
                    "native_locator": {"first_frame_sec": 0.0, "last_frame_sec": 8.0},
                },
                {
                    "result_set_id": "rs1",
                    "handle": "photo_1",
                    "object_kind": "asset",
                    "object_id": "img1",
                    "source_kind": "image_asset",
                    "root_asset_id": "",
                    "native_locator": {},
                },
            ]
        }
    }
    resolved = resolve_predicted_media(
        retrieved_candidate_refs(turn), index_assets_by_name(assets())
    )
    video = next(item for item in resolved if item.get("event_id") == "v1:group:2")
    assert video["root_asset_id"] == "v1"
    assert video["media_id"] == "clip"
    assert video["source_start_sec"] == 0.0
    assert next(item for item in resolved if item["media_id"] == "a.jpg")["media_type"] == "image"


def test_image_asset_and_image_event_keep_the_existing_media_behavior():
    by_name = index_assets_by_name(assets())
    image = resolve_predicted_media(
        [{"asset_id": "img1", "source_kind": "image_asset"}], by_name
    )[0]
    # 新增的只是定位/来源元数据；图片的媒体身份与旧口径一致。
    assert (image["asset_id"], image["file_name"], image["media_type"], image["media_id"]) == (
        "img1",
        "a.jpg",
        "image",
        "a.jpg",
    )
    assert image["mapping_status"] == "ok"

    # 图片事件整体交付没有单一媒体身份：沿用旧口径跳过，不误标成映射失败。
    assert (
        selected_media_refs(
            {
                "attachments": [
                    {
                        "handle": "event_1",
                        "object_kind": "event",
                        "event_id": "evt_1",
                        "document_id": "doc_1",
                        "source_kind": "image_event_document",
                    }
                ]
            }
        )
        == []
    )


def test_delivered_aliases_resolve_video_event_and_keyframe_by_their_real_identity():
    record = {
        "predicted_media": [
            {
                "media_type": "video",
                "media_id": "clip",
                "asset_id": "v1",
                "event_id": "v1:group:2",
                "source_kind": "video_group",
                "root_asset_id": "v1",
            },
            {
                "media_type": "video",
                "media_id": "clip",
                "asset_id": "v1",
                "source_keyframe_asset_id": "k1",
                "source_kind": "video_keyframe",
                "root_asset_id": "v1",
            },
        ],
        "attachments": [
            {
                "handle": "event_1",
                "asset_id": "",
                "event_id": "v1:group:2",
                "source_kind": "video_group",
                "root_asset_id": "v1",
            },
            {"handle": "photo_1", "asset_id": "k1", "source_kind": "video_keyframe"},
        ],
    }
    assert delivered_media_aliases(record) == [
        {"handle": "event_1", "media_type": "video", "media_id": "clip"},
        {"handle": "photo_1", "media_type": "video", "media_id": "clip"},
    ]
