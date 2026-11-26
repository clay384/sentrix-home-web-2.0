import { useState } from "react";

import {
  assetPosterUrl,
  assetPreviewUrl,
  resultSetPhotoUrl,
  type AssistantProgressEvent,
} from "../../shared/api/client";
import { Lightbox } from "../../shared/ui/Lightbox";

/**
 * 助手这一轮检索到的对象墙。
 *
 * 数据只来自已经发生的进度事件：`tool_result` 的 `payload.result` 是工具 observation。
 * 新检索带 `objects`（handle + object_kind + title/summary），旧轨迹只有 `asset_ids`，
 * 这里仍按资产投影读取，不重写历史。
 *
 * 前端不重新检索、不重排：资产 handle 映射成授权图片 URL，事件对象显示标题入口，
 * 由上层打开已有事件详情。句柄只在所属结果集内解析。
 */

const DEFAULT_PAGE_SIZE = 20;

export interface ResultSetObjectView {
  handle: string;
  objectKind: string;
  objectId: string;
  title: string;
  summary: string;
  /** 原生来源：image_event_document / video_group / video_scene / video_keyframe … */
  sourceKind: string;
  /** 视频组/场景/关键帧都指向同一源视频；原图/图片事件为空。 */
  rootAssetId: string;
  /** 源视频定位秒数；0 是合法起点，不用 `||` 丢掉。 */
  startSec: number | null;
}

export interface ResultSetView {
  resultSetId: string;
  page: number;
  objects: ResultSetObjectView[];
  total: number;
  remaining: number;
  hasMore: boolean;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
}

function pageNumber(
  payload: Record<string, unknown>,
  result: Record<string, unknown>,
): number {
  if (typeof result.page === "number" && result.page >= 1) return Math.floor(result.page);
  if (typeof payload.page === "number" && payload.page >= 1) return Math.floor(payload.page);
  return 1;
}

function locatorStart(locator: Record<string, unknown> | null): number | null {
  if (locator === null) return null;
  // 帧用 timestamp_sec，组用 first_frame_sec，场景用 source_start_sec。
  for (const key of ["source_start_sec", "first_frame_sec", "timestamp_sec"]) {
    const value = locator[key];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

function objectRows(result: Record<string, unknown>): ResultSetObjectView[] {
  const raw = result.objects;
  if (!Array.isArray(raw)) return [];
  return raw.flatMap((item) => {
    const row = asRecord(item);
    if (row === null) return [];
    const handle = typeof row.handle === "string" ? row.handle : "";
    if (handle === "") return [];
    return [{
      handle,
      objectKind: typeof row.object_kind === "string" ? row.object_kind : "asset",
      objectId: typeof row.object_id === "string" ? row.object_id : "",
      title: typeof row.title === "string" ? row.title : "",
      summary: typeof row.summary === "string" ? row.summary : "",
      sourceKind: typeof row.source_kind === "string" ? row.source_kind : "",
      rootAssetId: typeof row.root_asset_id === "string" ? row.root_asset_id : "",
      startSec: locatorStart(asRecord(row.native_locator)),
    }];
  });
}

/** 从一组进度事件里取**最近一次**检索结果。 */
export function resultSetFromEvents(events: AssistantProgressEvent[]): ResultSetView | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (event.stage !== "tool_result") continue;
    const payload = asRecord(event.payload);
    if (payload === null) continue;
    const result = asRecord(payload.result);
    if (result === null) continue;

    const resultSetId = typeof result.result_set_id === "string" ? result.result_set_id : "";
    if (resultSetId === "") continue;

    let objects = objectRows(result);
    if (objects.length === 0) {
      // 旧轨迹只有 asset_ids；投影成资产对象，不伪造事件。
      const assetIds = Array.isArray(result.asset_ids)
        ? result.asset_ids.filter((item): item is string => typeof item === "string")
        : [];
      objects = assetIds.map((assetId, offset) => ({
        handle: `photo_${offset + 1}`,
        objectKind: "asset",
        objectId: assetId,
        title: "",
        summary: "",
      }));
    }
    if (objects.length === 0) continue;

    const total =
      typeof result.total === "number" && result.total >= 0
        ? Math.floor(result.total)
        : objects.length;
    const page = pageNumber(payload, result);
    const pageSize =
      typeof result.page_size === "number" && result.page_size > 0
        ? Math.floor(result.page_size)
        : DEFAULT_PAGE_SIZE;
    const start = Math.max(0, (page - 1) * pageSize);
    const window = objects.slice(start, start + pageSize);
    const remaining = Math.max(0, total - (start + window.length));
    const hasMore = typeof result.has_more === "boolean" ? result.has_more : remaining > 0;

    return { resultSetId, page, objects: window, total, remaining, hasMore };
  }
  return null;
}

export interface ResultSetWallProps {
  events: AssistantProgressEvent[];
  scopeId: string;
  onNextPage?: () => void;
  onOpenEvent?: (eventId: string) => void;
  busy?: boolean;
}

export function ResultSetWall({
  events,
  scopeId,
  onNextPage,
  onOpenEvent,
  busy = false,
}: ResultSetWallProps) {
  const [lightbox, setLightbox] = useState<{ src: string; caption: string } | null>(null);
  const view = resultSetFromEvents(events);
  if (view === null || view.objects.length === 0) return null;

  return (
    <section className="result-set-wall">
      <header className="result-set-head">
        <strong>结果集</strong>
        <small>
          共 {view.total} 个对象{view.remaining > 0 ? ` · 还有 ${view.remaining} 个` : ""}
        </small>
      </header>
      <ul className="result-set-thumbs">
        {view.objects.map((item) => {
          // 视频组/场景/关键帧没有可直接打开的图片详情入口；落到源视频的真实定位，
          // 不为它们伪造 ``/events/{id}``。
          const isVideo = item.sourceKind.startsWith("video_") && item.rootAssetId !== "";
          if (isVideo) {
            const rootAssetId = item.rootAssetId;
            const startSec = item.startSec;
            return (
              <li key={item.handle}>
                <video
                  controls
                  preload="metadata"
                  playsInline
                  poster={assetPosterUrl(rootAssetId)}
                  src={assetPreviewUrl(rootAssetId)}
                  aria-label={item.title || item.summary || "检索命中的视频"}
                  onLoadedMetadata={(event) => {
                    if (startSec !== null && Number.isFinite(startSec)) {
                      event.currentTarget.currentTime = Math.max(0, startSec);
                    }
                  }}
                />
                {item.title === "" ? null : <small>{item.title}</small>}
              </li>
            );
          }
          return item.objectKind === "event" ? (
            <li key={item.handle}>
              <button
                type="button"
                className="result-set-event"
                title={item.summary || item.title || item.handle}
                onClick={() => onOpenEvent?.(item.objectId)}
                disabled={onOpenEvent === undefined || item.objectId === ""}
              >
                <strong>{item.title || "相关事件"}</strong>
                <small>事件 · 查看成员</small>
              </button>
            </li>
          ) : (
            <li key={item.handle}>
              <button
                type="button"
                className="result-set-open"
                title={`${item.handle} · 查看大图`}
                onClick={() =>
                  setLightbox({
                    src: resultSetPhotoUrl(view.resultSetId, item.handle, scopeId, true),
                    caption: item.title || item.handle,
                  })
                }
              >
                <img
                  src={resultSetPhotoUrl(view.resultSetId, item.handle, scopeId)}
                  alt={item.title || item.handle}
                  loading="lazy"
                />
              </button>
            </li>
          );
        })}
      </ul>
      {view.hasMore ? (
        onNextPage !== undefined ? (
          <button
            type="button"
            className="result-set-next"
            onClick={onNextPage}
            disabled={busy}
          >
            {view.remaining > 0 ? `还有 ${view.remaining} 个 · 看下一页` : "看下一页"}
          </button>
        ) : (
          <p className="result-set-more">
            {view.remaining > 0 ? `还有 ${view.remaining} 个` : "还有更多"}
          </p>
        )
      ) : null}
      {lightbox === null ? null : (
        <Lightbox
          src={lightbox.src}
          caption={lightbox.caption}
          onClose={() => setLightbox(null)}
        />
      )}
    </section>
  );
}
