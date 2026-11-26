import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import {
  assetPosterUrl,
  assetPreviewUrl,
  deliveredPhotoThumbUrl,
  deliveredPhotoUrl,
  getConversation,
  pollTurn,
  type AssistantAttachment,
  type AssistantProgressEvent,
  type AssistantTurnPoll,
  type ConversationDetail,
} from "../../shared/api/client";
import { Lightbox } from "../../shared/ui/Lightbox";
import { TimelineEventDetail } from "../timeline/TimelineEventDetail";
import { ResultSetWall } from "./ResultSetWall";
import { TurnTimeline, isTerminalStatus } from "./TurnTimeline";
import { useTurnStream, waitForTurnAcceptance } from "./useTurnStream";
import { useSpeechInput } from "./speech/useSpeechInput";
import "./speech/speechInput.css";

interface Exchange {
  key: string;
  question: string;
  answer: string;
  attachments: AssistantAttachment[];
  status: string;
  reason: string;
  turnId: string;
  /** 已拿到的过程事件。历史回合这里是空的，展开时间线时才去读。 */
  events: AssistantProgressEvent[];
}

/**
 * 把会话详情摊成「一问一答」。
 *
 * 消息与回合是两个数组：`messages` 给顺序与文本，`turns` 给附件与终态。用
 * `turn_id` 对起来——**交付的照片只存在回合那一侧**，只看 messages 会全部丢掉。
 */
function replayExchanges(
  detail: Pick<ConversationDetail, "messages" | "turns">,
): Exchange[] {
  const turns = new Map(detail.turns.map((turn) => [turn.id, turn]));
  const exchanges: Exchange[] = [];
  const byTurn = new Map<string, Exchange>();

  for (const message of detail.messages) {
    if (message.role === "user") {
      const exchange: Exchange = {
        key: message.id,
        question: message.content,
        answer: "",
        attachments: [],
        status: "running",
        reason: "",
        turnId: message.turn_id,
        events: [],
      };
      exchanges.push(exchange);
      if (message.turn_id !== "") byTurn.set(message.turn_id, exchange);
      continue;
    }

    const exchange = byTurn.get(message.turn_id);
    if (exchange === undefined) continue;
    const turn = turns.get(message.turn_id);
    exchange.answer = message.content || (turn?.answer ?? "");
    exchange.attachments = turn?.attachments ?? [];
    exchange.status = turn?.status ?? "complete";
    exchange.reason = turn?.termination_reason ?? "";
  }

  // 回合已落库但 assistant 消息还没写（进行中/异常退出），也要出现在回放里。
  for (const turn of detail.turns) {
    const exchange = byTurn.get(turn.id);
    if (exchange !== undefined) {
      exchange.status = turn.status;
      exchange.reason = turn.termination_reason;
      exchange.attachments = turn.attachments;
      if (exchange.answer === "") exchange.answer = turn.answer;
      continue;
    }
    exchanges.push({
      key: turn.id,
      question: turn.question,
      answer: turn.answer,
      attachments: turn.attachments,
      status: turn.status,
      reason: turn.termination_reason,
      turnId: turn.id,
      events: [],
    });
  }

  // 界面要求最新的问答在最上面；后端仍按时间正序返回（分页游标也依赖这个顺序）。
  return exchanges.reverse();
}

/**
 * 助手对话。问一句「给我看看在海边的照片」，回答下面就是能直接点开的照片。
 *
 * 交付的照片只来自后端 ``complete`` 帧里的 ``attachments``——那是**模型在终止动作
 * （``final_answer``）的 ``selected_image_handles`` 字段里显式选的那些**。前端不自己从
 * 候选里挑图，也不做任何相关性判断。
 *
 * ``scopeId`` **只用于拼结果集照片的授权 URL**（端点要求 scope 匹配）；会话的创建与
 * 切换仍然在 AssistantPage，面板不参与 scope 决策。
 */
/**
 * 交付附件的视频定位。视频组/场景/关键帧都指向 `root_asset_id`，用真实
 * `source_start_sec` 定位；`0` 是合法起点，所以只能用 `??` 不能用 `||`。
 * 没有 root 时不猜，交给调用方如实显示「无法定位」。
 */
function attachmentVideoPosition(photo: AssistantAttachment): { assetId: string; startSec: number | null } | null {
  const root = photo.root_asset_id ?? "";
  const sourceKind = photo.source_kind ?? "";
  if (sourceKind.startsWith("video_")) {
    return root === "" ? null : { assetId: root, startSec: photo.source_start_sec ?? null };
  }
  if (photo.media_type === "video" && (photo.asset_id ?? "") !== "") {
    return { assetId: photo.asset_id ?? "", startSec: photo.source_start_sec ?? null };
  }
  return null;
}

export function AssistantPanel({
  conversationId,
  scopeId,
  initialQuestion = "",
}: {
  conversationId: string | null;
  scopeId: string;
  /** 概览页交过来的问题；非空时自动问一次，问过就不再重复。 */
  initialQuestion?: string;
}) {
  // 「问过就不再重复」用一个 ref 记已消费的问题，而不是清 URL：清 URL 会触发
  // 一次导航，而用户按「后退」时那条 URL 又是对的——两件事会打架。
  const consumed = useRef<string | null>(null);
  const [text, setText] = useState("");
  // 推理模式是**下一问的开关**，不是会话状态：用户开一次问完，可以再关掉。
  const [reasoning, setReasoning] = useState(false);
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [historyCursor, setHistoryCursor] = useState("");
  const [historyHasMore, setHistoryHasMore] = useState(false);
  const [loadingEarlier, setLoadingEarlier] = useState(false);
  const {
    progress,
    result,
    busy,
    stopping,
    error,
    ask,
    resume,
    cancel,
    cancelled,
    executionState,
    attemptNo,
    turnId: liveTurnId,
  } = useTurnStream();

  const settled = useRef<string | null>(null);
  /** 当前这一轮是哪个会话的哪条 exchange——切换会话后到达的结果不该串台。 */
  const [live, setLive] = useState<{ conversationId: string; key: string } | null>(null);
  // 交付照片点开是全屏看图，不是新标签打开原文件。
  const [lightbox, setLightbox] = useState<{ src: string; caption: string } | null>(null);
  // 事件交付打开已有事件详情（含成员），不另造事件页。
  const [eventDetailId, setEventDetailId] = useState<string>("");
  const progressRef = useRef<AssistantProgressEvent[]>([]);
  const historyToken = useRef(0);
  const pollTimers = useRef<Map<string, number>>(new Map());
  const pollGeneration = useRef(0);
  const sequence = useRef(0);

  useEffect(() => {
    progressRef.current = progress;
  }, [progress]);

  // 切会话：加载并回放历史消息。换了会话就作废上一次未完成的读取。
  useEffect(() => {
    const token = ++historyToken.current;
    settled.current = null;
    setLive(null);
    setHistoryError(null);

    if (conversationId === null) {
      setExchanges([]);
      setHistoryLoading(false);
      return;
    }

    setExchanges([]);
    setHistoryCursor("");
    setHistoryHasMore(false);
    setHistoryLoading(true);
    waitForTurnAcceptance(conversationId)
      .then(() => getConversation(conversationId))
      .then((detail) => {
        if (token !== historyToken.current) return;
        const history = replayExchanges(detail);
        setExchanges(history);
        setHistoryCursor(detail.next_cursor ?? "");
        setHistoryHasMore(detail.has_more === true);
        const active = history.find((item) => item.turnId !== "" && !isTerminalStatus(item.status));
        if (active) {
          setLive({ conversationId, key: active.key });
          resume(active.turnId);
        }
      })
      .catch((cause: Error) => {
        if (token !== historyToken.current) return;
        setExchanges([]);
        setHistoryError(cause.message);
      })
      .finally(() => {
        if (token === historyToken.current) setHistoryLoading(false);
      });
    return () => { historyToken.current++; };
  }, [conversationId, resume]);

  const loadEarlier = useCallback(async () => {
    if (conversationId === null || historyCursor === "" || loadingEarlier) return;
    setLoadingEarlier(true);
    setHistoryError(null);
    const token = historyToken.current;
    try {
      const page = await getConversation(conversationId, historyCursor);
      if (token !== historyToken.current) return;
      const older = replayExchanges(page);
      // 最新在上：更早的一页接在列表末尾，不会把用户正在看的内容顶走。
      setExchanges((previous) => {
        const keys = new Set(previous.map((item) => item.key));
        return [...previous, ...older.filter((item) => !keys.has(item.key))];
      });
      setHistoryCursor(page.next_cursor ?? "");
      setHistoryHasMore(page.has_more === true);
    } catch (cause) {
      if (token === historyToken.current) {
        setHistoryError((cause as Error).message);
      }
    } finally {
      if (token === historyToken.current) setLoadingEarlier(false);
    }
  }, [conversationId, historyCursor, loadingEarlier]);

  // R7：历史里的非终态回合用现有轮询接口跟踪；切换会话时清空所有定时器。
  useEffect(() => {
    const token = ++pollGeneration.current;
    return () => {
      pollGeneration.current += 1;
      for (const timer of pollTimers.current.values()) window.clearTimeout(timer);
      pollTimers.current.clear();
      void token;
    };
  }, [conversationId]);

  useEffect(() => {
    if (conversationId === null) return;
    const generation = pollGeneration.current;
    const apply = (poll: AssistantTurnPoll) => {
      setExchanges((previous) =>
        previous.map((item) =>
          item.turnId === poll.turn_id
            ? {
                ...item,
                status: poll.status,
                reason: poll.result?.termination_reason ?? (poll.waiting_reason || item.reason),
                answer: poll.result?.answer || item.answer,
                attachments: poll.result?.attachments ?? item.attachments,
                events: poll.public_progress,
              }
            : item,
        ),
      );
    };
    const schedule = (turnId: string, delay: number) => {
      if (pollTimers.current.has(turnId)) return;
      const timer = window.setTimeout(async () => {
        pollTimers.current.delete(turnId);
        if (generation !== pollGeneration.current) return;
        try {
          const poll = await pollTurn(turnId);
          if (generation !== pollGeneration.current) return;
          apply(poll);
          if (!isTerminalStatus(poll.status)) schedule(turnId, 2000);
        } catch {
          if (generation === pollGeneration.current) {
            schedule(turnId, Math.min(10_000, delay * 2));
          }
        }
      }, delay);
      pollTimers.current.set(turnId, timer);
    };

    for (const exchange of exchanges) {
      if (exchange.turnId === "") continue;
      if (isTerminalStatus(exchange.status)) {
        const timer = pollTimers.current.get(exchange.turnId);
        if (timer !== undefined) {
          window.clearTimeout(timer);
          pollTimers.current.delete(exchange.turnId);
        }
        continue;
      }
      // 当前页面发起的回合由 SSE 负责，避免同一回合重复轮询。
      if (busy && exchange.turnId === liveTurnId) continue;
      schedule(exchange.turnId, 1500);
    }
  }, [busy, conversationId, exchanges, liveTurnId]);

  const runQuestion = useCallback(
    (question: string) => {
      if (conversationId === null) return;
      const key = `live-${(sequence.current += 1)}`;
      setLive({ conversationId, key });
      setExchanges((previous) => [
        {
          key,
          question,
          answer: "",
          attachments: [],
          status: "running",
          reason: "",
          turnId: "",
          events: [],
        },
        ...previous.filter((item) => !(item.turnId === "" && item.status === "failed" && item.question === question)),
      ]);
      return ask(conversationId, question, reasoning);
    },
    [ask, conversationId, reasoning],
  );

  // ``complete`` 到了就补到发起它的那条提问上。**按 key 定位**，不按「最后一条」——
  // 中途切换会话时，最后一条已经不属于这一轮了。
  useEffect(() => {
    if (result === null || live === null || live.conversationId !== conversationId) return;
    if (settled.current === result.turn_id) return;
    settled.current = result.turn_id;
    const key = live.key;
    const events = [...progressRef.current];
    setExchanges((previous) =>
      previous.map((item) =>
        item.key === key
          ? {
              ...item,
              answer: result.answer,
              attachments: result.attachments,
              status: result.status,
              reason: result.termination_reason,
              turnId: result.turn_id,
              events,
            }
          : item,
      ),
    );
    setLive(null);
  }, [conversationId, live, result]);

  // 建回合/轮询失败时 hook 只给一句 error；把那条提问标成失败，别一直停在「处理中」。
  useEffect(() => {
    if (error === null || live === null || liveTurnId !== null || busy) return;
    setExchanges((previous) =>
      previous.map((item) =>
        item.key === live.key && item.status === "running"
          ? { ...item, status: "failed", reason: error }
          : item,
      ),
    );
  }, [busy, error, live, liveTurnId]);

  // 用户点了停止：就地收尾这一条，不再等一个不会到达的 complete。
  useEffect(() => {
    if (!cancelled || live === null) return;
    setExchanges((previous) =>
      previous.map((item) =>
        item.key === live.key && item.status === "running"
          ? { ...item, status: "cancelled", reason: "已停止" }
          : item,
      ),
    );
  }, [cancelled, live]);

  // 自动提问：等会话历史读完、且这个问题还没被消费过。
  useEffect(() => {
    const trimmed = initialQuestion.trim();
    if (trimmed === "" || conversationId === null || busy || historyLoading) return;
    if (consumed.current === `${conversationId}\u0000${trimmed}`) return;
    consumed.current = `${conversationId}\u0000${trimmed}`;
    runQuestion(trimmed);
  }, [busy, conversationId, historyLoading, initialQuestion, runQuestion]);

  const storeEvents = useCallback((key: string, events: AssistantProgressEvent[]) => {
    setExchanges((previous) =>
      previous.map((item) => (item.key === key ? { ...item, events } : item)),
    );
  }, []);

  const submitting = useRef(false);
  const draftVersion = useRef(0);
  const contextRef = useRef(conversationId);
  useEffect(() => { contextRef.current = conversationId; draftVersion.current++; }, [conversationId, scopeId]);

  async function submitQuestion(question: string): Promise<string> {
    if (!question.trim() || conversationId === null || busy || historyLoading || submitting.current) {
      return "当前暂不能发送，已保留文字，请稍后发送。";
    }
    submitting.current = true;
    const context = conversationId;
    const version = draftVersion.current;
    try {
      const accepted = await runQuestion(question.trim());
      if (contextRef.current !== context || draftVersion.current !== version) return "";
      if (accepted) {
        setText("");
        return "已发送，正在等待回答。";
      }
      return "发送失败或状态未确认，已保留文字，请检查会话后再试。";
    } finally { submitting.current = false; }
  }

  const speech = useSpeechInput({
    contextKey: JSON.stringify([scopeId, conversationId]),
    enabled: conversationId !== null && !historyLoading && !busy,
    onTranscript: async (recognized, autoSend) => {
      const question = text.trim() ? `${text.trimEnd()} ${recognized}` : recognized;
      setText(question);
      if (!autoSend) return "已达到录音时限，请确认文字后发送。";
      return submitQuestion(question);
    },
  });

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (speech.active) return;
    await submitQuestion(text);
  }

  // 最新一轮在最上面；“下一页”只挂在它上面，不能挂到列表末尾的旧问题上。
  const lastKey = exchanges[0]?.key ?? "";

  return (
    <section className="assistant">
      <h2>问一句</h2>
      <form className="assistant-ask" onSubmit={submit}>
        <input
          value={text}
          onChange={(event) => { draftVersion.current++; setText(event.target.value); }}
          placeholder="例如：给我看看在海边的照片"
          aria-label="向助手提问"
          disabled={conversationId === null || historyLoading || speech.active}
        />
        <button
          type="button"
          className="assistant-voice-button"
          aria-label={speech.phase === "recording" ? "停止并识别" : "语音输入"}
          aria-pressed={speech.phase === "recording"}
          aria-describedby="assistant-speech-status"
          title={speech.unavailable ?? "将录音发送到本机后端识别，不使用云端 ASR"}
          disabled={busy || historyLoading || conversationId === null || speech.unavailable !== null
            || (speech.active && speech.phase !== "recording")}
          onClick={() => void (speech.phase === "recording" ? speech.stop() : speech.start())}
        >
          <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <rect x="9" y="2" width="6" height="12" rx="3" />
            <path d="M5 10v2a7 7 0 0 0 14 0v-2M12 19v3M8 22h8" />
          </svg>
          {speech.phase === "recording" ? "停止并识别" : speech.phase === "transcribing" ? "识别中…" : speech.active ? "准备中…" : "语音输入"}
        </button>
        {speech.active ? <button type="button" onClick={speech.cancel}>取消语音</button> : null}
        <button
          type="submit"
          disabled={busy || historyLoading || conversationId === null || text.trim() === "" || speech.active}
        >
          {busy ? "处理中…" : "发送"}
        </button>
        {busy ? (
          <button type="button" className="ghost-action" disabled={stopping} onClick={() => void cancel()}>
            {stopping ? "正在停止…" : "停止回答"}
          </button>
        ) : null}
        <button
          type="button"
          className={reasoning ? "assistant-reasoning on" : "assistant-reasoning"}
          aria-pressed={reasoning}
          onClick={() => setReasoning((value) => !value)}
          disabled={conversationId === null || historyLoading}
          title="开启后会调用更多取证工具，回答更慢、更完整"
        >
          {reasoning ? "推理模式：开" : "推理模式：关"}
        </button>
      </form>
      <p id="assistant-speech-status" className="assistant-speech-status" role="status" aria-live="polite">
        {speech.unavailable ?? (speech.message || "录音发送至本机后端识别，点击“停止并识别”后自动发送。")}
      </p>
      {speech.error ? <p className="error" role="alert">{speech.error}</p> : null}

      {error !== null ? <p className="error">{error}</p> : null}
      {historyError !== null ? (
        <p className="error">历史消息加载失败：{historyError}</p>
      ) : null}
      {historyLoading ? <p className="assistant-history">正在加载历史消息…</p> : null}

      <div className="assistant-log">
        {exchanges.map((exchange) => {
          const liveExchange =
            busy && live !== null && live.key === exchange.key && live.conversationId === conversationId;
          const events =
            exchange.events.length > 0 ? exchange.events : liveExchange ? progress : [];
          return (
            <article key={exchange.key} className="assistant-exchange">
              {exchange.question ? <p className="question">{exchange.question}</p> : null}
              {liveExchange && executionState !== "" ? (
                <p className="note" role="status">
                  {executionLabel(executionState, attemptNo)}
                </p>
              ) : null}
              {exchange.answer ? <p className="answer">{exchange.answer}</p> : null}
              {["cancelled", "failed", "blocked"].includes(exchange.status) ? (
                <p className="note">
                  {exchange.status === "cancelled"
                    ? "已停止回答。"
                    : "这次回答没有完成，可以再问一次。"}
                </p>
              ) : null}
              {exchange.attachments.length > 0 ? (
                <ul className="assistant-photos">
                  {exchange.attachments.map((photo) => {
                    const video = attachmentVideoPosition(photo);
                    if (video !== null) {
                      const { assetId, startSec } = video;
                      return (
                        <li key={photo.handle}>
                          <video
                            controls
                            preload="metadata"
                            playsInline
                            poster={assetPosterUrl(assetId)}
                            src={assetPreviewUrl(assetId)}
                            aria-label={photo.title || "相关视频"}
                            onLoadedMetadata={(event) => {
                              if (startSec !== null && Number.isFinite(startSec)) {
                                event.currentTarget.currentTime = Math.max(0, startSec);
                              }
                            }}
                          />
                          <small>{photo.title || "视频 · 已定位到命中位置"}</small>
                        </li>
                      );
                    }
                    return (
                      <li key={photo.handle}>
                        {photo.object_kind === "event" ? (
                          (photo.source_kind ?? "").startsWith("video_") ? (
                            <p className="note">视频来源暂时无法定位到原片。</p>
                          ) : (
                            <button
                              type="button"
                              className="assistant-event-open"
                              onClick={() => setEventDetailId(photo.event_id ?? "")}
                            >
                              <strong>{photo.title || "相关事件"}</strong>
                              <small>查看事件详情与成员</small>
                            </button>
                          )
                        ) : photo.media_type === "text" ? (
                          <details>
                            <summary>{photo.title || photo.source_id || photo.file_name}</summary>
                            <p>{photo.source_type === "email" ? "邮件" : "文档"} · {photo.source_id} · {photo.source_timestamp}</p>
                            <blockquote style={{ whiteSpace: "pre-wrap" }}>{photo.excerpt}</blockquote>
                            <a href={deliveredPhotoUrl(photo.asset_id ?? "", photo.file_name ?? "")} target="_blank" rel="noreferrer">查看完整原文</a>
                          </details>
                        ) : (
                          <>
                        {/* **点图片是放大**，不是新标签打开原文件——后者遇到 HEIC
                            或不认识的 MIME 会被浏览器直接下载。 */}
                        <button
                          type="button"
                          className="assistant-photo-open"
                          onClick={() =>
                            setLightbox({
                              src: deliveredPhotoUrl(photo.asset_id ?? "", photo.file_name ?? ""),
                              caption: "相关照片",
                            })
                          }
                        >
                          <img
                            src={deliveredPhotoThumbUrl(photo.asset_id ?? "")}
                            alt="相关照片"
                            loading="lazy"
                          />
                        </button>
                          </>
                        )}
                      </li>
                    );
                  })}
                </ul>
              ) : null}

              {events.length > 0 || (exchange.turnId !== "" && isTerminalStatus(exchange.status)) ? (
                <TurnTimeline
                  events={events}
                  turnId={exchange.turnId}
                  status={exchange.status}
                  defaultOpen={liveExchange}
                  onLoaded={(loaded) => storeEvents(exchange.key, loaded)}
                />
              ) : null}

              <ResultSetWall
                events={events}
                scopeId={scopeId}
                busy={busy}
                onOpenEvent={setEventDetailId}
                onNextPage={
                  exchange.key === lastKey ? () => runQuestion("下一页") : undefined
                }
              />
            </article>
          );
        })}
        {historyHasMore ? (
          <button
            type="button"
            className="button ghost assistant-load-earlier"
            disabled={loadingEarlier}
            onClick={() => void loadEarlier()}
          >
            {loadingEarlier ? "正在加载更早消息…" : "加载更早消息"}
          </button>
        ) : null}
      </div>
      {eventDetailId === "" ? null : (
        <TimelineEventDetail eventId={eventDetailId} onClose={() => setEventDetailId("")} />
      )}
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

function executionLabel(state: string, attemptNo: number): string {
  const suffix = attemptNo > 1 ? `（第 ${attemptNo} 次尝试）` : "";
  if (state === "recovering") return `正在恢复这次回答${suffix}…`;
  if (state === "waiting_dependency") return "模型服务暂不可用，恢复后会自动继续，不需要重新提问。";
  if (state === "retry_scheduled") return `这次回答稍后会自动重试${suffix}…`;
  return "";
}
