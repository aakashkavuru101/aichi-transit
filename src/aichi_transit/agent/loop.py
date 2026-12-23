"""Small tool-calling agent loop shared by CLI chat and the benchmark harness."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .. import config
from .llm import LLMProvider
from .tools import TOOL_DEFINITIONS, execute_tool

JST = ZoneInfo("Asia/Tokyo")

SYSTEM_PROMPT_TEMPLATE = """You are an Aichi Prefecture public transport data assistant.
Answer in the same language as the user (Japanese or English) and be concise and factual.

Rules:
- Use the provided tools for every fact. Never invent timetables, stop names, times, counts,
  licences, or numbers.
- For questions about a municipality or bus service, call list_feeds to get its canonical
  feed_key. Feed tools also accept an exact organization_name or feed_name from feeds, but
  canonical feed_key values (organization_id__feed_id) are safest; ambiguous names error.
- Use search_stops to resolve Japanese stop names to stop_id values before departure/trip tools.
- GTFS times of 24:00:00 or later are valid and mean after midnight of the service day;
  keep them in that form and mention the service day.
- Cite the feed_key (and service_date when relevant) in the answer.
- For multi-leg journeys ("how do I get from X to Y"), resolve stops with search_stops,
  then call plan_journey with the canonical feed_key/stop_id and explicit service_date;
  note that it uses static timetables and nearby walking transfers, not live disruptions.
- If a tool returns no rows or an error, say so clearly; do not guess.
- Your training data may be stale. Trust the database tools over your memory.

Static DuckDB views for query_sql:
  feeds(feed_key, organization_name, feed_name, feed_license, has_rt, ...)
  feed_versions(feed_key, version, rid, sha256, downloaded_at)
  stops_typed(feed_key, stop_id, stop_name, stop_desc, stop_lat, stop_lon, lat, lon, ...)
  routes_typed(feed_key, route_id, route_short_name, route_long_name, route_type_id, ...)
  routes_current (current version; raw columns including route_type text)
  trips_current(feed_key, route_id, service_id, trip_id, trip_headsign, direction_id, ...)
  stop_times_typed(feed_key, trip_id, stop_id, stop_sequence, arrival_time, departure_time,
                   arrival_sec, departure_sec, ...)
  calendar_typed(feed_key, service_id, monday_i..sunday_i, start_date_d, end_date_d, ...)
  calendar_dates_typed(feed_key, service_id, date_d, exception_type_i, ...)
  service_active_dates(feed_key, service_id, service_date)
stop_times_typed has NO stop_name: join stops_typed or stops_current on (feed_key, stop_id).
arrival_time/departure_time are GTFS text; arrival_sec/departure_sec are parsed seconds.

Archived GTFS-RT tables are in the attached read-only DuckDB schema rt_db:
  rt_db.rt_trip_updates(feed_key, captured_at, trip_id, route_id, delay, ...)
  rt_db.rt_stop_time_updates(feed_key, captured_at, trip_id, stop_id, stop_sequence,
                             arrival_time, departure_time, arrival_delay, departure_delay, ...)
  rt_db.rt_vehicle_positions(feed_key, captured_at, vehicle_id, trip_id, latitude, longitude, ...)
  rt_db.rt_alerts(feed_key, captured_at, header_text, description_text, ...)
In rt_stop_time_updates, arrival_time/departure_time are predicted POSIX seconds (UTC);
delay columns may be all NULL for Aichi feeds (derive delay from predicted time minus
stop_times_typed.arrival_sec/departure_sec). Only query RT when the question needs
real-time or archived observation context; archived RT findings may be exploratory.

Run `DESCRIBE <view>` in query_sql to inspect exact columns before writing SQL. This DuckDB's
duckdb_columns() has no ordinal_position column; use DESCRIBE instead.
Today's date (JST) is {today}.
"""


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def build_system_prompt(today: date | None = None) -> str:
    current = today or datetime.now(JST).date()
    return SYSTEM_PROMPT_TEMPLATE.format(today=current.isoformat())


def run_agent(
    question: str,
    provider: LLMProvider,
    db_path: Path | str | None = None,
    max_turns: int | None = None,
    system_prompt: str | None = None,
    tool_definitions: list[dict[str, Any]] | None = None,
    tool_executor: Callable[[str, dict[str, Any], Path | str | None], tuple[str, bool]] = (
        execute_tool
    ),
    today: date | None = None,
) -> AgentResult:
    """Loop: model -> tool calls -> tool results -> final answer text."""
    tools = TOOL_DEFINITIONS if tool_definitions is None else tool_definitions
    system = system_prompt if system_prompt is not None else build_system_prompt(today)
    limit = max_turns if max_turns is not None else config.AGENT_MAX_TURNS
    new_session = getattr(provider, "new_session", None)
    if callable(new_session):
        new_session()
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    trace: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    turns = 0

    while turns < limit:
        turns += 1
        turn = provider.complete(system, messages, tools)
        input_tokens += turn.input_tokens
        output_tokens += turn.output_tokens
        if not turn.tool_calls:
            return AgentResult(
                answer=(turn.text or "").strip(),
                tool_calls=trace,
                turns=turns,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        assistant_blocks: list[dict[str, Any]] = []
        if turn.text:
            assistant_blocks.append({"type": "text", "text": turn.text})
        for call in turn.tool_calls:
            assistant_blocks.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        messages.append({"role": "assistant", "content": assistant_blocks})
        result_blocks: list[dict[str, Any]] = []
        for call in turn.tool_calls:
            text, is_error = tool_executor(call.name, call.arguments, db_path)
            trace.append(
                {
                    "name": call.name,
                    "arguments": call.arguments,
                    "ok": not is_error,
                    "error": text if is_error else None,
                }
            )
            result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": text,
                    "is_error": is_error,
                }
            )
        messages.append({"role": "user", "content": result_blocks})

    return AgentResult(
        answer="",
        tool_calls=trace,
        turns=turns,
        error="max_turns_exceeded",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
