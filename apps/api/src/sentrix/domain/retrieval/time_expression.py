"""把用户/模型的时间说法编译成**唯一一份**左闭右开区间。纯规则，零 IO。

这里的契约是「一次编译，处处使用」：召回资格、后置硬条件判定、统计过滤都消费同一个
``TimeCompilation``，不允许各自再解析一遍——旧实现里召回前用一套粗化规则、后置判定
再用 ``.search()`` 取第一段，导致 ``2024-04-22 至 2024-04-30`` 被悄悄缩成 4 月 22 日
一天，而结果看起来完全正常。

三类结果必须分开：

- ``bounds`` 有值：可执行的精确区间；
- ``invalid_reason`` 非空：非法日期 / 反向区间 / 没有任何参考日期的相对时间 / 无法解析。
  **调用方必须拒绝检索**，不能「解析失败就把过滤撤掉继续查」；
- 合法相对时间在缺 ``as_of`` 时同样 invalid（``missing_reference_date``），绝不用
  服务器当天日期补位。

语义边界：

- 日期型「至某天」包含当天：右端取次日零点（date 粒度 +1 天）；
- timestamp 型右端保留明确边界，不自动整日化；
- 无显式时区按媒体当地日历（naive 区间），有显式时区按绝对边界；
- 事件聚合的 min/max 只能做预筛，最终 witness 由调用方按成员时间处理（见
  ``application/retrieval/compile_memory_query.py``）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# 保留给旧调用方的范围两端的连接词。
_RANGE_SEPARATORS = "[-~至到]"

_MONTH_RANGE = re.compile(
    rf"((?:19|20)\d{{2}})\s*年?\s*(\d{{1,2}})\s*月?\s*{_RANGE_SEPARATORS}\s*"
    rf"((?:19|20)\d{{2}})?\s*年?\s*(\d{{1,2}})\s*月?"
)
_YEAR_RANGE = re.compile(rf"((?:19|20)\d{{2}})\s*年?\s*{_RANGE_SEPARATORS}\s*((?:19|20)\d{{2}})\s*年?")
_MONTH_DAY = re.compile(r"((?:19|20)\d{2})\s*(?:年|[-/.])\s*(\d{1,2})\s*(?:月|[-/.])?(?:(\d{1,2})\s*日?)?")
_PURE_YEAR = re.compile(r"((?:19|20)\d{2})\s*年?")

_ZONE_SUFFIX = re.compile(r"(.*?)\[([A-Za-z_]+(?:/[A-Za-z_+\-]+)+|UTC)\]")
# ISO 点：日期可带时间与偏移。仅接受四位年，避免把「4月5日」误当绝对日期。
_DATE_ONLY = re.compile(r"^((?:19|20)\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?$")
_MONTH_ONLY = re.compile(r"^((?:19|20)\d{2})[-/.年](\d{1,2})月?$")
_YEAR_ONLY = re.compile(r"^((?:19|20)\d{2})年?$")
_DATETIME = re.compile(
    r"^((?:19|20)\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"
    r"(?:[T\s]+(\d{1,2}):(\d{2})(?::(\d{2}))?)?"
    r"\s*(Z|[+-]\d{2}:?\d{2})?$"
)

_SEASONS = {
    "春天": (3, 5),
    "夏天": (6, 8),
    "秋天": (9, 11),
    "冬天": (12, 2),
    "春季": (3, 5),
    "夏季": (6, 8),
    "秋季": (9, 11),
    "冬季": (12, 2),
}
_CN_MONTHS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
}
_BASE_YEAR = {"去年": -1, "今年": 0, "前年": -2}


@dataclass(frozen=True, slots=True)
class TimeCompilation:
    """一次时间编译的结果。``invalid_reason`` 非空时 ``bounds`` 必须为空。"""

    original: str
    bounds: tuple[datetime, datetime] | None = None
    precision: str = "unknown"
    timezone_state: str = "none"
    inclusive_end: bool = False
    invalid_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.bounds is not None and not self.invalid_reason


def _cn_month(value: str) -> int:
    text = value.strip()
    if text.isdigit():
        return int(text)
    return _CN_MONTHS.get(text, 0)


def _invalid(value: str, reason: str, *, precision: str = "unknown") -> TimeCompilation:
    return TimeCompilation(
        original=str(value or "").strip(), precision=precision, invalid_reason=reason
    )


def _roll_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _resolve_relative(text: str, now: datetime) -> tuple[str, str] | str | None:
    """相对说法 → (规范表达, 精度)；认不出来返回 ``None``，需要参考日期返回错误串。"""
    v = text.strip()
    if not v:
        return None

    month_rel = re.search(r"(去年|今年|前年)\s*(\d{1,2}|[一二三四五六七八九十]+)\s*月", v)
    if month_rel:
        base = now.year + _BASE_YEAR[month_rel.group(1)]
        month = _cn_month(month_rel.group(2))
        if not 1 <= month <= 12:
            return "invalid_time_expression"
        return f"{base}年{month}月", "month"

    season_rel = re.search(r"(去年|今年|前年)\s*(" + "|".join(_SEASONS) + ")", v)
    if season_rel:
        base = now.year + _BASE_YEAR[season_rel.group(1)]
        start_month, end_month = _SEASONS[season_rel.group(2)]
        if start_month <= end_month:
            return f"{base}年{start_month}月-{base}年{end_month}月", "month"
        return f"{base}年12月-{base + 1}年2月", "month"

    if any(token in v for token in ("这两年", "近两年", "最近两年")):
        return f"{now.year - 1}年-{now.year}年", "year"
    if "最近一年" in v or "近一年" in v:
        prev_year, prev_month = (now.year - 1, now.month) if now.month > 1 else (now.year - 1, 12)
        return f"{prev_year}年{prev_month}月-{now.year}年{now.month}月", "month"
    if "上上个月" in v:
        year, month = (now.year, now.month - 2) if now.month > 2 else (now.year - 1, now.month + 10)
        return f"{year}年{month}月", "month"
    if "上个月" in v:
        year, month = (now.year, now.month - 1) if now.month > 1 else (now.year - 1, 12)
        return f"{year}年{month}月", "month"
    if "去年" in v:
        return f"{now.year - 1}年", "year"
    if "今年" in v:
        return f"{now.year}年", "year"
    if "前年" in v:
        return f"{now.year - 2}年", "year"
    return None


def _attach_zone(bounds: tuple[datetime, datetime], zone: ZoneInfo) -> tuple[datetime, datetime]:
    start, end = bounds
    if start.utcoffset() is None:
        start = start.replace(tzinfo=zone)
    if end.utcoffset() is None:
        end = end.replace(tzinfo=zone)
    return start, end


def _split_range(text: str) -> tuple[str, str] | None:
    """拆成两个端点。``-`` 只有在后面紧跟四位年份时才当分隔符，避免拆 ISO 日期。"""
    for separator in ("至", "到", "~", "—", "–"):
        if separator in text:
            left, _, right = text.partition(separator)
            if left.strip() and right.strip():
                return left.strip(), right.strip()
    match = re.match(r"^(.+?)\s+-\s+(.+)$", text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    match = re.match(r"^(.+?)\s*-\s*((?:19|20)\d{2}.+)$", text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    # ISO 8601 interval：两端都必须是完整日期，避免把 2024/04/22 自身拆开。
    slash = re.fullmatch(
        r"\s*((?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2})\s*/\s*"
        r"((?:19|20)\d{2}[-/.]\d{1,2}[-/.]\d{1,2})\s*",
        text,
    )
    if slash:
        return slash.group(1), slash.group(2)
    return None


def _parse_point(text: str) -> tuple[datetime, datetime, str] | str:
    """一个端点 → (start, exclusive_end, precision)；非法返回错误串。"""
    value = text.strip()
    date_only = _DATE_ONLY.fullmatch(value)
    if date_only:
        try:
            start = datetime(int(date_only.group(1)), int(date_only.group(2)), int(date_only.group(3)))
        except ValueError:
            return "invalid_date"
        return start, start + timedelta(days=1), "date"

    month_only = _MONTH_ONLY.fullmatch(value)
    if month_only:
        year, month = int(month_only.group(1)), int(month_only.group(2))
        if not 1 <= month <= 12:
            return "invalid_date"
        return datetime(year, month, 1), datetime(*_roll_month(year, month), 1), "month"

    year_only = _YEAR_ONLY.fullmatch(value)
    if year_only:
        year = int(year_only.group(1))
        return datetime(year, 1, 1), datetime(year + 1, 1, 1), "year"

    datetime_match = _DATETIME.fullmatch(value)
    if datetime_match:
        year, month, day = (
            int(datetime_match.group(1)),
            int(datetime_match.group(2)),
            int(datetime_match.group(3)),
        )
        hour = int(datetime_match.group(4) or 0)
        minute = int(datetime_match.group(5) or 0)
        second = int(datetime_match.group(6) or 0)
        try:
            start = datetime(year, month, day, hour, minute, second)
        except ValueError:
            return "invalid_date"
        offset = datetime_match.group(7)
        if offset:
            if offset == "Z":
                start = start.replace(tzinfo=ZoneInfo("UTC"))
            else:
                sign = 1 if offset[0] == "+" else -1
                digits = offset[1:].replace(":", "")
                delta = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
                start = start.replace(tzinfo=timezone(sign * delta))
        # timestamp 是精确时刻：保留偏移，右端 1 秒，绝不整日化。
        return start, start + timedelta(seconds=1), "timestamp"

    # 「4 月-5 月」这类同一表达里的月份段：没有四位年份做分隔时 ``_split_range``
    # 认不出来，由这两条兜住。放在最后，避免把 2024-04-22 误读成「4 月到 22 月」。
    month_range = _MONTH_RANGE.fullmatch(value)
    if month_range:
        start_year, start_month = int(month_range.group(1)), int(month_range.group(2))
        end_year = int(month_range.group(3)) if month_range.group(3) else start_year
        end_month = int(month_range.group(4))
        if not (1 <= start_month <= 12 and 1 <= end_month <= 12):
            return "invalid_date"
        try:
            start = datetime(start_year, start_month, 1)
            end = datetime(*_roll_month(end_year, end_month), 1)
        except ValueError:
            return "invalid_date"
        return start, end, "month"

    year_range = _YEAR_RANGE.fullmatch(value)
    if year_range:
        try:
            return (
                datetime(int(year_range.group(1)), 1, 1),
                datetime(int(year_range.group(2)) + 1, 1, 1),
                "year",
            )
        except ValueError:
            return "invalid_date"

    return "unparseable"


def compile_time_expression(
    value: str | None,
    *,
    as_of: datetime | None = None,
    timezone: str = "",
    inclusive_end: bool = True,
) -> TimeCompilation:
    """编译时间说法。**这是唯一入口**，召回与后置判定都用它的结果。"""
    cleaned = str(value or "").strip()
    if not cleaned:
        return _invalid("", "empty_time_expression")

    explicit_zone: ZoneInfo | None = None
    zone_suffix = _ZONE_SUFFIX.fullmatch(cleaned)
    if zone_suffix:
        cleaned = zone_suffix.group(1).strip()
        try:
            explicit_zone = ZoneInfo(zone_suffix.group(2))
        except ZoneInfoNotFoundError:
            return _invalid(value, "unknown_timezone")

    relative = _resolve_relative(cleaned, as_of) if as_of is not None else None
    if relative == "invalid_time_expression":
        return _invalid(value, "invalid_time_expression")
    if relative is None and _contains_relative(cleaned):
        return _invalid(value, "missing_reference_date")
    precision = "unknown"
    if isinstance(relative, tuple):
        cleaned, precision = relative

    split = _split_range(cleaned)
    if split is not None:
        left, right = split
        left_point = _parse_point(left)
        right_point = _parse_point(right)
        if isinstance(left_point, str):
            return _invalid(value, left_point, precision="range")
        if isinstance(right_point, str):
            return _invalid(value, right_point, precision="range")
        start = left_point[0]
        right_start, right_end, right_precision = right_point
        if right_precision == "timestamp":
            # timestamp 右端是明确边界；显式「至」按用户语义给包含/不包含由调用方决定。
            end = right_end if inclusive_end else right_start
        else:
            end = right_end
        if start.utcoffset() is None and end.utcoffset() is not None:
            start = start.replace(tzinfo=end.tzinfo)
        elif start.utcoffset() is not None and end.utcoffset() is None:
            end = end.replace(tzinfo=start.tzinfo)
        if end <= start:
            return _invalid(value, "reversed_time_range", precision="range")
        if explicit_zone is not None:
            start, end = _attach_zone((start, end), explicit_zone)
        return TimeCompilation(
            original=str(value or "").strip(),
            bounds=(start, end),
            precision="range",
            timezone_state=(
                "explicit" if start.utcoffset() is not None else "local"
            ),
            inclusive_end=inclusive_end,
        )

    point = _parse_point(cleaned)
    if isinstance(point, str):
        return _invalid(value, point, precision=precision)
    start, end, point_precision = point
    if explicit_zone is not None:
        start, end = _attach_zone((start, end), explicit_zone)
    elif timezone and start.utcoffset() is None:
        try:
            start, end = _attach_zone((start, end), ZoneInfo(timezone))
        except ZoneInfoNotFoundError:
            return _invalid(value, "unknown_timezone")
    return TimeCompilation(
        original=str(value or "").strip(),
        bounds=(start, end),
        precision=precision if precision != "unknown" else point_precision,
        timezone_state="explicit" if start.utcoffset() is not None else "local",
        inclusive_end=inclusive_end,
    )


def _contains_relative(text: str) -> bool:
    return any(
        token in text
        for token in (
            "去年",
            "今年",
            "前年",
            "上个月",
            "上上个月",
            "最近",
            "近一年",
            "近两年",
            "这两年",
        )
    ) or any(season in text for season in _SEASONS)


def parse_time_expression(value: str | None) -> tuple[datetime, datetime] | None:
    """兼容入口：认不出来或非法都返回 ``None``。

    生产路径必须用 ``compile_time_expression`` 区分「非法」与「没有条件」；这个函数
    只留给仍按旧签名调用的判定代码。
    """
    compiled = compile_time_expression(value)
    return compiled.bounds if compiled.ok else None


__all__ = [
    "TimeCompilation",
    "compile_time_expression",
    "parse_time_expression",
]
