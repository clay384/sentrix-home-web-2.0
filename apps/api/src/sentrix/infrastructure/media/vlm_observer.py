"""8100 上的视觉观察器（OpenAI 兼容 ``/v1``，multimodal）。

三段结构逐段对应 1.0 ``backend/model_clients.py:1130-1198`` 的 ``analyze_image``：

1. **首轮**：要 caption / activity / place / event_type 这些**自然语言**观察，
   加上 objects / clothing / ocr_text；
2. **补全**：首轮只回了分类字段、没有任何自然语言字段时，补问一次；
3. **中文化**：结果里出现拉丁文字时，把整包观察规范化成简体中文。

**上限 3 次模型调用，串行，同一段不重试**（1.0 的 ``analyze_image`` 也是三次
``self.chat``）。单卡 GPU 上整册导入是串行的，这个上限就是「一张图最多占用多少次
推理」的答案。

**明确不搬**（见 ``s4-deviations.md``）：

- 1.0 的 semantic 受控词表（地点 / 物品 / 氛围三个主类体系）——那是 S6 的精读；
- ``detail``（visible_details / regions / text_blocks / uncertainties）——同上，
  2.0 的 ``Observation`` 没有 ``detail`` 字段（S4 不建 ``_terms_from_detail``）。

**模型自报的 ``facts`` 在 S5b 搬进来了**（用户裁决④）。S4 曾把它判给 S5 并写下
「事实由 ``maintain_fact`` 规则决定，不由模型自报」——那句话把两件事混成了一件：
**候选由模型自报，写法由规则决定**。规则层（``domain/memories/facts.py``）只能决定
「这条候选怎么写」，它变不出候选；少了这一路，``MaintainFacts`` 的 ``candidates``
在生产装配下恒为空元组，门禁全开也写不出一条事实。

模型不可用、HTTP 失败、返回的不是 JSON——一律返回 ``None``：观察是**增强**，
不是导入的前置条件。1.0 在 ``pipeline`` 里也是这么收尾的（异常吞掉、留下无向量的资产）。
**探测不到模型名（``ModelServiceError``）也走这一条**，但那条 ``log.warning`` 里带着端点
地址与原因——降级是设计好的，静默不是。

**模型名同样不写死**：观察与对话打的是同一个 8100，写死名字的后果与对话侧一样（换后端
就 404）。名字由 ``ServedModel`` 问端点要，见 ``assistant/model_endpoint.py``。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageOps

from sentrix.domain.assistant.intent import json_output_fact
from sentrix.domain.assistant.ports import ModelServiceError
from sentrix.domain.assistant.request_budget import admit_model_attempt
from sentrix.domain.assistant.request_context import request_slot
from sentrix.domain.media.models import (
    MODEL_FACT_CONFIDENCE,
    OBSERVATION_ENTITY_TYPES,
    ObservationEntity,
    ObservationFact,
    ObservedFace,
)
from sentrix.domain.media.ports import ObservationSemantics
from sentrix.infrastructure.assistant.chat_client import MAX_ANSWER_TOKENS
from sentrix.infrastructure.assistant.model_endpoint import FixedModelName, ServedModel
from sentrix.infrastructure.models.gateway import model_auth_headers

log = logging.getLogger(__name__)

# 1.0 ``model_clients.py:1130-1198``：首轮 + 补全 + 中文化，三段三调用。
MAX_MODEL_CALLS = 3

# 1.0 ``normalize_confidence(parsed.get("confidence"), 0.65)``——提示词不要求模型给
# confidence，所以它是一个常数而不是模型输出。
OBSERVATION_CONFIDENCE = 0.65

#: 送进视觉模型前把长边压到这个尺寸。**只用于「看图理解」的两条调用**（导入观察与
#: ``inspect_photo``）；人物识别保持原图，理由见 ``person_vision_model`` 的模块注释。
#:
#: 依据是 158 上的实测（3264×2448 的家庭照片，同一套提示词）：
#: 观察：原图 4,260 prompt token / 48s，1280 长边 1,445 / 24s，1024 长边 1,013 / 22s；
#: 精读：原图 ~4,100 token / 30–33s，1280 长边 ~1,295 / 7.6–8.8s，1024 长边 ~865 / 5.2–6.7s。
#: 1024 与 1280 的观察/精读语义一致（certainty 8/8 一致），选 1280 是保守档：
#: 多花约 1–2s/次，换小字与小物件的余量。全景图（9852×2936）原图出现过解析失败，
#: 两档缩放都能正常输出。
#:
#: 8100 的视觉编码按原图分辨率出 token；服务器侧的 ``--image-max-tokens`` 只截
#: LLM token，省不掉编码与上传。Mac 的 prefill 只有约 250 tok/s，这一项是导入与
#: 精读的主要成本。
IMAGE_MAX_SIDE = 1280

_LANGUAGE_FIELDS = ("caption", "short_caption", "detail_caption", "activity", "place", "event_type")
_TEXT_FIELDS = (
    "caption",
    "short_caption",
    "detail_caption",
    "activity",
    "place",
    "event_type",
    "ocr_text",
)
_LIST_FIELDS = ("objects", "clothing", "tags", "entities")
# ``facts`` 是**结构化**字段，不是字符串列表：补全那一步按 ``_COPY_FIELDS`` 逐个搬
# 标量/列表，搬不动它，所以它单列一份、由 ``semantics_from_payload`` 统一解析。
_COPY_FIELDS = (*_TEXT_FIELDS, *_LIST_FIELDS)

_LATIN_RE = re.compile(r"[A-Za-z]{2,}")
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

_OBSERVE_PROMPT = """你是家庭记忆观察器。仅根据图片抽取可验证的观察，不猜测姓名。
严格返回简体中文 JSON 对象，不要解释。不要输出 GPS 坐标、经纬度、文件名或路径。
字段固定为：caption、short_caption、detail_caption、activity、place、event_type、objects、
clothing、ocr_text、tags、entities、facts。
caption 是画面里看到什么（160 字内）；short_caption 是一句主要主体/活动（40 字内）；
detail_caption 是完整可见描述（300-600 字，覆盖主体、动作、物体、场景和可见关系；不猜姓名，
不把画面推断成拍摄时间或拍摄地点）；activity 是正在发生什么（40 字内）；
place 是语义地点，例如家中客厅、餐厅、公园（40 字内）；event_type 40 字内；
objects 是可见物品（最多 40 项）；clothing 是可见衣物（最多 12 项）；
ocr_text 是图中文字原文（1000 字内），保留数字、品牌和英文，不改写、不翻译；
tags 是可见概念/活动/物体（最多 20 项字符串）；
entities 是画面或文字可确认的名称+类型数组，每项仅含 name、type，
type 取值 person/place/object/event/organization/other；人物只写可见描述或图中文字，
不猜身份，不输出坐标或内部 ID；facts 最多 8 项，仅含 subject、predicate、object、confidence。
caption、short_caption、activity、place、event_type 必须**同时**给出自然语言描述，
画面能判断时不要留空；确实看不清才用空字符串或空数组。"""

_RECOVERY_PROMPT = """首轮结果缺少自然语言观察，请补齐可验证的观察。只根据图片，不猜测姓名，不输出坐标。
严格返回简体中文 JSON：caption（160 字内）、short_caption（40 字内）、detail_caption（300-600 字）、
activity（40 字内）、place（语义地点，40 字内）、event_type（40 字内）、objects（最多 40 项）、
clothing（最多 12 项）、ocr_text（1000 字内，保留原文）、tags（最多 20 项）、
entities（name+type 数组，type 为 person/place/object/event/organization/other；不猜身份）、
facts（最多 8 项，仅含 subject、predicate、object、confidence）。
画面确实看不清才留空；不要只返回分类字段。"""

_CANONICAL_PROMPT = """把下面的家庭图片观察规范化为简体中文 JSON。只翻译和整理已有内容，
不新增人物、物体、活动或事实，不猜测姓名。保留字段 caption、short_caption、detail_caption、
activity、place、event_type、objects、clothing、ocr_text、tags、entities、facts
（facts 每项仍只含 subject、predicate、object、confidence；entities 每项仅含 name、type）。
**不得改写 ocr_text、数字、品牌或编号；后端会丢弃你对 ocr_text 的修改。**
\n原始观察："""

_PROMPT_HASH = hashlib.sha256((_OBSERVE_PROMPT + _RECOVERY_PROMPT + _CANONICAL_PROMPT).encode()).hexdigest()[
    :16
]


def _shrink_image(payload: bytes, mime: str, path: Path, max_side: int) -> tuple[bytes, str]:
    """把长边压到 ``max_side`` 以内，返回（字节, mime）。

    **已经装得下就原样返回**——重新编码一次只会掉画质，不会更省。
    缩放失败（坏图、不支持的格式）时也退回原图：观察是增强，不是导入的前置条件。
    """
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image = ImageOps.exif_transpose(image)
            if max(image.size) <= max_side:
                return payload, mime
            if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
                # JPEG 没有 alpha；透明区按白底合成，而不是变成黑块。
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                image = background
            else:
                image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=85, optimize=True)
            return out.getvalue(), "image/jpeg"
    except Exception:  # noqa: BLE001 —— 坏图不该让导入或精读变成失败
        log.warning("图片缩放失败，按原图发送: %s", path, exc_info=True)
        return payload, mime


def _encode_image(path: Path, *, max_side: int | None = None) -> str | None:
    """把图片编码成 data URL；给了 ``max_side`` 就先把长边压到它以内。

    ``max_side=None`` 保持原图字节与按后缀定的 mime——人物识别那条通道依赖这个
    默认值（它的模块注释里写着「图像不再下采样」是照 1.0 的）。
    """
    try:
        payload = path.read_bytes()
    except OSError as error:
        log.warning("观察用的图片读不了: %s (%s)", path, error)
        return None
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    if max_side is not None:
        payload, mime = _shrink_image(payload, mime, path, max_side)
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _text(value: object) -> str:
    return str(value).strip() if value is not None else ""


def _as_text_tuple(value: object) -> tuple[str, ...]:
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value]
    else:
        items = [str(value).strip()] if value else []
    return tuple(item for item in items if item)


def parse_json_object(text: str) -> dict[str, Any] | None:
    """从模型回复里取出一个 JSON 对象；取不到返回 ``None``。

    只做两件事：先试整串，再试第一个 ``{...}`` 块。1.0 的
    ``parse_json_response`` 还要补花括号、补引号、删尾随逗号（``runtime.py:1586-1661``），
    那套修复器是为「让模型在正文里写 action JSON」服务的；这里少一层，
    解析不出来就当这次观察没拿到。
    """
    stripped = text.strip()
    for candidate in (stripped, *(_JSON_OBJECT_RE.findall(stripped))):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _confidence(value: object) -> float:
    """1.0 ``normalize_confidence``：拿不到数就用 ``MODEL_FACT_CONFIDENCE``，拿得到就 clamp。"""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return MODEL_FACT_CONFIDENCE
    return min(1.0, max(0.0, number))


def facts_from_payload(value: object) -> tuple[ObservationFact, ...]:
    """1.0 ``normalize_fact_confidences``（``model_clients.py:221-226``）。

    **只做两件事**：丢掉不是 dict 的元素、给缺 confidence 的补上默认值。字段缺失
    （subject / predicate / object 有空串）的项**照留**——「这条候选写不写得出来」
    是 ``is_writable_fact`` 的判据，解析器在这里多判一次，那条规则就有一半永远走不到。
    """
    items = value if isinstance(value, (list, tuple)) else ([value] if value else [])
    facts = [
        ObservationFact(
            subject=_text(item.get("subject")),
            predicate=_text(item.get("predicate")),
            object=_text(item.get("object")),
            confidence=_confidence(item.get("confidence")),
        )
        for item in items
        if isinstance(item, dict)
    ]
    # 1.0 的提示词写的是「facts 最多8项」，那条上限在提示词里；解析侧不再截断——
    # 模型多回了一条不比少回一条更值得丢。
    return tuple(facts)


def entities_from_payload(value: object) -> tuple[ObservationEntity, ...]:
    """收敛单图实体候选；模型不创造持久 ID，类型非法时折成 ``other``。"""
    items = value if isinstance(value, (list, tuple)) else ([value] if value else [])
    entities: list[ObservationEntity] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if isinstance(item, dict):
            name = _text(item.get("name"))
            entity_type = _text(item.get("type")) or "other"
        else:
            name = _text(item)
            entity_type = "other"
        if not name:
            continue
        if entity_type not in OBSERVATION_ENTITY_TYPES:
            entity_type = "other"
        key = (name, entity_type)
        if key in seen:
            continue
        seen.add(key)
        entities.append(ObservationEntity(name=name, entity_type=entity_type))
    return tuple(entities)


def faces_from_payload(value: object) -> tuple[ObservedFace, ...]:
    """解析 ``people`` / ``faces``；只保留有 label 与 description 的条目。"""
    items = value if isinstance(value, (list, tuple)) else ([value] if value else [])
    faces: list[ObservedFace] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        label = _text(item.get("label") or item.get("face_label"))
        description = _text(item.get("description") or item.get("desc"))
        if label and description:
            faces.append(ObservedFace(label=label, description=description))
    return tuple(faces)


def field_states_from_payload(payload: dict[str, Any], values: dict[str, object]) -> dict[str, str]:
    """区分「模型没给这个键」与「给了但结果为空」。"""
    states: dict[str, str] = {}
    for key, value in values.items():
        if key not in payload:
            states[key] = "not_provided"
        elif value in (None, "", [], ()):
            states[key] = "empty_observed"
        else:
            states[key] = "present"
    return states


def semantics_from_payload(payload: dict[str, Any]) -> ObservationSemantics:
    """把模型返回的对象收敛成 ``ObservationSemantics``。纯函数，便于单独测。"""
    caption = _text(payload.get("caption"))
    short_caption = _text(payload.get("short_caption"))
    detail_caption = _text(payload.get("detail_caption"))
    place = _text(payload.get("place"))
    activity = _text(payload.get("activity"))
    event_type = _text(payload.get("event_type"))
    ocr_text = _text(payload.get("ocr_text"))
    objects = _as_text_tuple(payload.get("objects"))
    clothing = _as_text_tuple(payload.get("clothing"))
    tags = _as_text_tuple(payload.get("tags"))
    entities = entities_from_payload(payload.get("entities"))
    faces = faces_from_payload(payload.get("people") or payload.get("faces"))
    facts = facts_from_payload(payload.get("facts"))
    field_states = field_states_from_payload(
        payload,
        {
            "caption": caption,
            "short_caption": short_caption,
            "detail_caption": detail_caption,
            "activity": activity,
            "place": place,
            "event_type": event_type,
            "ocr_text": ocr_text,
            "objects": objects,
            "clothing": clothing,
            "tags": tags,
            "entities": entities,
            "facts": facts,
        },
    )
    return ObservationSemantics(
        caption=caption,
        short_caption=short_caption,
        detail_caption=detail_caption,
        tags=tags,
        entities=entities,
        faces=faces,
        field_states=field_states,
        place=place,
        activity=activity,
        event_type=event_type,
        ocr_text=ocr_text,
        objects=objects,
        clothing=clothing,
        facts=facts,
        confidence=OBSERVATION_CONFIDENCE,
    )


def chat_json(
    endpoint: str,
    model: ServedModel | FixedModelName,
    prompt: str,
    image: str | Sequence[str] | None,
    timeout_s: float,
    observations: list[dict[str, Any]] | None = None,
    *,
    api_key: str = "",
    max_tokens: int = MAX_ANSWER_TOKENS,
    json_mode: bool = False,
    allow_id_slot: bool = True,
    generation_parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """一次「提示词（+ 一张或多张图）→ JSON 对象」的往返。任何失败都返回 ``None``。

    ``OpenAIVlmObserver`` / ``person_vision_model.OpenAIPersonVision`` /
    ``photo_inspector.OpenAIPhotoInspector`` 共用这一段：请求体的形状（``content`` 是块
    数组、图走 ``image_url`` 的 data URL）与失败口径只在这一处，改一次三边都动——三条
    链路都不许把「模型没答」升级成「导入失败」。

    **为什么会收一串图。** 1.0 的 ``inspect_photo`` 在指名了目标人物时发**两张**：
    裁剪件在前、原图在后（``tools.py:2192``）。多图在这里只是多几个 ``image_url`` 块，
    **顺序即语义**（提示词说「第一张图（如有）是该人物的定位裁剪图」），所以照传进来的
    次序发，不排序、不去重。单张仍然照旧传字符串——``OpenAIVlmObserver`` 与
    ``OpenAIPersonVision`` 的调用点一个字都不用改。
    """
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for url in [image] if isinstance(image, str) else list(image or ()):
        content.append({"type": "image_url", "image_url": {"url": url}})
    fact: dict[str, Any] = {
        "call_id": uuid.uuid4().hex,
        "status": "error",
        "role": "tool_internal",
        "json_output": json_output_fact(),
        "diagnostics": {"request_sent": False},
    }
    started = time.perf_counter()
    try:
        generation = dict(generation_parameters or {})
        if model.generation_profile != "legacy" and generation_parameters is None:
            generation.update(model.generation_parameters())
        body: dict[str, Any] = {
            **generation,
            "model": model.current(),
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
        }
        slot = request_slot()
        if slot is not None and allow_id_slot:
            body["id_slot"] = slot
        if json_mode or model.generation_profile == "qwen35_nonthinking":
            body["response_format"] = {"type": "json_object"}
        fact["diagnostics"].update(model.apply_output_budget(body, timeout_s=timeout_s))
        fact["diagnostics"]["request_sent"] = None
        timeout = admit_model_attempt(timeout_s, kind="tool_vlm")
        response = httpx.post(endpoint, json=body, timeout=timeout, headers=model_auth_headers(api_key))
        if response.status_code in {400, 422} and "response_format" in body:
            # 端点不认 response_format 时退回普通提示；只退回一次。
            body.pop("response_format", None)
            timeout = admit_model_attempt(timeout_s, kind="tool_vlm")
            response = httpx.post(endpoint, json=body, timeout=timeout, headers=model_auth_headers(api_key))
        fact["diagnostics"].update(request_sent=True, http_status=response.status_code)
        response.raise_for_status()
        payload = response.json()
        if (payload.get("choices") or [{}])[0].get("finish_reason") == "length":
            fact["diagnostics"]["error_category"] = "output_truncated"
            fact.update(error_type="OutputTruncatedError", error="vision generation reached context limit")
            return None
        raw_content = _first_content(payload)
        fact["json_output"] = json_output_fact(raw_content)
        parsed = parse_json_object(raw_content)
        fact.update(status="complete" if parsed is not None else "error", model=body["model"])
        if parsed is None:
            fact.update(error_type="ModelOutputFormatError", error="vision model output is not a JSON object")
            fact["diagnostics"]["error_category"] = "model_output_format"
        if isinstance(payload, dict):
            fact.update(
                {
                    k: v
                    for k, v in (payload.get("usage") or {}).items()
                    if k in {"prompt_tokens", "completion_tokens"}
                }
            )
        return parsed
    except (httpx.HTTPError, ModelServiceError, ValueError) as error:
        fact.update(error_type=type(error).__name__, error=str(error))
        fact["diagnostics"]["error_category"] = (
            "request_timeout"
            if isinstance(error, httpx.TimeoutException)
            else "response_json_invalid"
            if isinstance(error, ValueError)
            else "service_error"
        )
        log.warning("视觉调用失败，本次结果跳过: %s", error)
        return None
    finally:
        fact["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if observations is not None:
            observations.append(fact)


class OpenAIVlmObserver:
    """实现 ``VlmObserver`` 端口。模型进程的生命周期不归 2.0 管。"""

    def __init__(
        self,
        base_url: str,
        model: ServedModel | FixedModelName,
        *,
        timeout_s: float = 180.0,
        api_key: str = "",
        max_side: int | None = IMAGE_MAX_SIDE,
        max_tokens: int = MAX_ANSWER_TOKENS,
        json_mode: bool = False,
        allow_id_slot: bool = True,
        generation_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._timeout = timeout_s
        self._api_key = api_key
        self._max_side = max_side
        self._max_tokens = max_tokens
        self._json_mode = json_mode
        self._allow_id_slot = allow_id_slot
        self._generation_parameters = (
            dict(generation_parameters) if generation_parameters is not None else None
        )

    @property
    def model_id(self) -> str:
        """这个观察器实际会请求的模型名。探不到就如实抛 ``ModelServiceError``——不编一个。"""
        return self._model.current()

    @property
    def prompt_hash(self) -> str:
        """当前三段提示词的稳定哈希前缀；构建记录用它区分提示词版本。"""
        return _PROMPT_HASH

    @property
    def protocol_version(self) -> str:
        return "image-observation-v1"

    def observe(self, path: Path) -> ObservationSemantics | None:
        image = _encode_image(Path(path), max_side=self._max_side)
        if image is None:
            return None
        return self._observe_encoded(image, _OBSERVE_PROMPT)

    def observe_with_faces(
        self, path: Path, faces: Sequence[object]
    ) -> ObservationSemantics | None:
        """编号图观察：faces 的顺序必须与检测项顺序一致，P1..Pn 由后端绘制。"""
        if not faces:
            return self.observe(path)
        try:
            from sentrix.infrastructure.media.image_io import ensure_heif_support
            from sentrix.infrastructure.media.person_vision import render_numbered_preview

            ensure_heif_support()
            items = [
                {"detection_ref": index, "bbox": list(getattr(face, "bbox", ()) or ())}
                for index, face in enumerate(faces)
            ]
            preview_path, label_map = render_numbered_preview(str(path), items)
        except Exception:  # noqa: BLE001 —— 编号图失败退化为普通观察，不能丢整次导入
            log.warning("编号预览生成失败，回退无标签观察: %s", path, exc_info=True)
            return self.observe(path)
        try:
            image = _encode_image(Path(preview_path), max_side=self._max_side)
            if image is None:
                return None
            labels = "、".join(label_map)
            prompt = _OBSERVE_PROMPT + (
                f"\n本次图片已用红框和 {labels} 标出人脸。标签仅用于定位，不是画面文字，"
                "不得写入 caption 或 ocr_text。额外返回 people 数组，每项仅含 label 和 description："
                "label 只能取上述标签；description 是该人物本图可见衣着/位置/动作（≤40字）；"
                "不猜姓名和身份。"
            )
            semantics = self._observe_encoded(image, prompt)
            if semantics is None:
                return None
            mapped = tuple(
                replace(
                    face,
                    detection_ref=(
                        label_map.get(face.label, {}).get("detection_ref")
                        if isinstance(label_map.get(face.label, {}).get("detection_ref"), int)
                        else None
                    ),
                )
                for face in semantics.faces
            )
            return replace(semantics, faces=mapped)
        finally:
            Path(preview_path).unlink(missing_ok=True)

    def _observe_encoded(self, image: str, prompt: str) -> ObservationSemantics | None:
        parsed = self._chat(prompt, image)
        calls = 1
        if parsed is None or not parsed:
            # Qwen3.8-flash 偶发空回复：finish_reason=stop，content 只有 2 个字符，
            # 同一请求重试一次通常就能拿到完整 JSON。不重试会把整张图静默记成空观察。
            log.warning("观察模型返回空结果，重试一次")
            retried = self._chat(prompt, image)
            calls += 1
            if retried is not None and retried:
                parsed = retried
        if parsed is None or not parsed:
            log.warning("观察模型连续返回空结果，放弃本次观察")
            return None

        if not any(_text(parsed.get(field)) for field in _LANGUAGE_FIELDS) and not parsed.get("objects"):
            recovered = self._chat(_RECOVERY_PROMPT, image)
            calls += 1
            if recovered is not None:
                for key in _COPY_FIELDS:
                    if recovered.get(key) not in (None, "", []):
                        parsed[key] = recovered[key]
                # facts 是结构化字段，进不了上面那张标量/列表的表；首轮一个字都没说
                # 画面里有什么的时候，补全这一轮的事实候选同样是唯一来源。
                if recovered.get("facts"):
                    parsed["facts"] = recovered["facts"]

        scalar = " ".join(_text(parsed.get(field)) for field in _TEXT_FIELDS)
        if calls < MAX_MODEL_CALLS and _LATIN_RE.search(scalar):
            canonical = self._chat(_CANONICAL_PROMPT + json.dumps(parsed, ensure_ascii=False), None)
            if canonical is not None:
                # OCR 原文只认首轮/补全轮；中文化返回的 ocr_text 一律丢弃。
                canonical.pop("ocr_text", None)
                if "ocr_text" in parsed:
                    canonical["ocr_text"] = parsed["ocr_text"]
                parsed = {
                    **parsed,
                    **{key: value for key, value in canonical.items() if value not in (None, "", [])},
                }

        return semantics_from_payload(parsed)

    def observe_group(self, frames: Sequence[tuple[Path, float]]) -> dict[str, Any] | None:
        if not frames:
            raise ValueError("a video group must contain at least one frame")
        max_side = min(self._max_side or 512, int(1024 / len(frames) ** 0.5))
        images: list[str] = []
        for path, _ in frames:
            encoded = _encode_image(path, max_side=max_side)
            if encoded is None:
                return None
            images.append(encoded)
        times = ", ".join(f"{seconds:.3f}s" for _, seconds in frames)
        prompt = (
            f"这是同一视频按时间排序的连续采样图，送入顺序对应原片时间 {times}。"
            "联合描述可见场景、活动、事件和画面变化。只依据所给画面，不猜测身份、语音或采样间隔中的事情。"
            "跨帧跟踪同一对象，保留出现、移动和变化；数量仅报告能逐个确认的对象，区分遮挡与未展示部分。"
            "物品种类不能确认时保留外观描述和不确定性。画面文字按原文抄录。"
            "用中文返回一个JSON对象：short_caption（一句话）、caption（详细描述）、"
            "ocr_text（可见原文，无则空串）、tags（字符串数组）、entities（明确可辨认的实体名称数组）。"
        )
        calls: list[dict[str, Any]] = []
        payload = self._chat(prompt, images, observations=calls)
        if payload is None or not _text(payload.get("caption")):
            return None
        return {
            "model_used": self.model_id,
            "short_caption": _text(payload.get("short_caption")),
            "caption": _text(payload.get("caption")),
            "ocr_text": _text(payload.get("ocr_text")),
            "tags": list(_as_text_tuple(payload.get("tags"))),
            "entities": list(_as_text_tuple(payload.get("entities"))),
            # 组 VLM 的 token/耗时由调用方记账后剥离，不写进原生记录。
            "model_calls": calls,
        }

    def _chat(
        self,
        prompt: str,
        image: str | Sequence[str] | None,
        *,
        observations: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        return chat_json(
            self._endpoint,
            self._model,
            prompt,
            image,
            self._timeout,
            observations=observations,
            api_key=self._api_key,
            max_tokens=self._max_tokens,
            json_mode=self._json_mode,
            allow_id_slot=self._allow_id_slot,
            generation_parameters=self._generation_parameters,
        )


def _first_content(payload: object) -> str:
    """取 ``choices[0].message.content``。取不到返回空串——由 ``parse_json_object`` 判负。"""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    return _text(message.get("content"))
