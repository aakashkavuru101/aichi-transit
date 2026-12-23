"""Offline tests for benchmark generation, answer checking, and eval harness."""

from __future__ import annotations

import pytest

from aichi_transit.agent.llm import LLMProviderError, ModelTurn, ToolCall
from aichi_transit.bench.build import build_benchmark, load_jsonl, write_jsonl
from aichi_transit.bench.check import check_answer, extract_numbers, normalize_text
from aichi_transit.bench.harness import (
    BenchmarkAborted,
    format_summary,
    run_benchmark,
    summarize,
)
from aichi_transit.catalog import Feed, record_feeds
from tests.helpers import SERVICE_DATE, build_db


def _synthetic_bench_db(tmp_path):
    db_path, _, _ = build_db(tmp_path)
    feed = Feed(
        organization_id="testcity",
        organization_name="テスト市",
        feed_id="bus",
        feed_name="テストバス",
        feed_pref_id=23,
        feed_license="CC BY 4.0",
    )
    record_feeds([feed], db_path)
    return db_path


def test_answer_checkers_text_number_time():
    assert normalize_text(" 号 車　ＡＢＣ ") == "号 車 abc"
    assert check_answer({"answer": "市役所", "answer_type": "text"}, "停留所は「市役所」です。")
    assert not check_answer({"answer": "市役所", "answer_type": "text"}, "公園です。")
    assert not check_answer({"answer": "市役所", "answer_type": "text"}, "")
    assert check_answer(
        {"answer": ["ルート1", "ルート2"], "answer_type": "text"},
        "ルート1 と ルート2 があります",
    )

    # Dates/times/ids must not be confused with count answers.
    response = "停留所は42個です（2026-12-17、feed_key testcity__bus、stop_id 1_01）。"
    assert check_answer({"answer": 42, "answer_type": "number"}, response)
    assert not check_answer({"answer": 12, "answer_type": "number"}, response)
    assert not check_answer({"answer": 17, "answer_type": "number"}, response)
    assert check_answer({"answer": 15, "answer_type": "number"}, "所要時間は15分です。")
    assert extract_numbers("停留所は42個、2026-12-17、07:00") == [42.0]

    assert check_answer({"answer": "25:10:00", "answer_type": "time"}, "発車は25:10です。")
    assert check_answer({"answer": "07:00:00", "answer_type": "time"}, "午前7時に出発します。")
    assert check_answer({"answer": "07:00:00", "answer_type": "time"}, "出発時刻は7:00。")
    assert not check_answer({"answer": "07:00:00", "answer_type": "time"}, "出発は17:00です。")
    with pytest.raises(ValueError):
        check_answer({"answer": 1, "answer_type": "weird"}, "1")


def test_build_benchmark_computes_answers_from_database(tmp_path):
    db_path = _synthetic_bench_db(tmp_path)
    result = build_benchmark(db_path=db_path, service_date=SERVICE_DATE)
    items = result.items
    assert len(items) >= 20
    # Mirrored pairs with identical answers, unique IDs.
    assert len(items) % 2 == 0
    assert len({item["id"] for item in items}) == len(items)
    assert {item["lang"] for item in items} == {"ja", "en"}
    by_pair: dict[str, list[dict]] = {}
    for item in items:
        by_pair.setdefault(item["pair_id"], []).append(item)
    assert all(len(pair) == 2 for pair in by_pair.values())
    assert all(pair[0]["question"] != pair[1]["question"] for pair in by_pair.values())
    assert all(
        pair[0]["answer"] == pair[1]["answer"] and pair[0]["answer_type"] == pair[1]["answer_type"]
        for pair in by_pair.values()
    )

    categories = {item["category"] for item in items}
    assert {
        "feed_count",
        "feed_operator",
        "feed_license",
        "stop_count",
        "route_count",
        "stop_search_name",
        "stop_name_by_id",
        "departure_count",
        "earliest_departure",
        "latest_departure",
        "travel_time",
        "stop_sequence_count",
        "route_serve_stop",
    } <= categories

    by_category = {item["category"]: item for item in items if item["lang"] == "ja"}
    assert by_category["feed_count"]["answer"] == 1
    assert by_category["feed_operator"]["answer"] == "テスト市"
    assert by_category["feed_license"]["answer"] == "CC BY 4.0"
    assert by_category["stop_count"]["answer"] == 3
    assert by_category["route_count"]["answer"] == 1
    assert by_category["departure_count"]["answer"] == 2
    assert by_category["route_serve_stop"]["answer"] == "テスト線"
    # Active date has T1 (07:00-07:30) and T2 (25:10-25:40): 30 minutes, 3 stops.
    travel = [item for item in items if item["category"] == "travel_time"]
    assert {item["answer"] for item in travel} == {30}
    seq = [item for item in items if item["category"] == "stop_sequence_count"]
    assert {item["answer"] for item in seq} == {3}
    earliest = [item for item in items if item["category"] == "earliest_departure"]
    assert {item["answer"] for item in earliest} <= {"07:00:00", "07:15:00", "07:30:00"}
    latest = [item for item in items if item["category"] == "latest_departure"]
    assert {item["answer"] for item in latest} <= {"25:10:00", "25:25:00", "25:40:00"}

    # Round-trip JSONL.
    path = write_jsonl(items, tmp_path / "bench.jsonl")
    assert load_jsonl(path) == items


class ScriptedProvider:
    def __init__(self, script: dict[str, list[ModelTurn | Exception]]):
        self.script = {key: list(value) for key, value in script.items()}
        self.requests: list[dict] = []

    def complete(self, system, messages, tools):
        self.requests.append({"system": system, "messages": messages, "tools": tools})
        question = messages[0]["content"]
        item = self.script[question].pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _bench_items():
    return [
        {
            "id": "p1_ja",
            "pair_id": "p1",
            "lang": "ja",
            "category": "count",
            "question": "Q_ja_count",
            "answer": 3,
            "answer_type": "number",
        },
        {
            "id": "p1_en",
            "pair_id": "p1",
            "lang": "en",
            "category": "count",
            "question": "Q_en_count",
            "answer": 3,
            "answer_type": "number",
        },
        {
            "id": "p2_ja",
            "pair_id": "p2",
            "lang": "ja",
            "category": "name",
            "question": "Q_ja_name",
            "answer": "市役所",
            "answer_type": "text",
        },
        {
            "id": "p2_en",
            "pair_id": "p2",
            "lang": "en",
            "category": "name",
            "question": "Q_en_name",
            "answer": "市役所",
            "answer_type": "text",
        },
    ]


def test_harness_reports_ja_and_en_accuracy_and_execution_separately():
    items = _bench_items()
    provider = ScriptedProvider(
        {
            "Q_ja_count": [ModelTurn(text="3です", input_tokens=2, output_tokens=1)],
            "Q_en_count": [ModelTurn(text="I think it is 4.")],
            "Q_ja_name": [ModelTurn(text="市役所です。")],
            "Q_en_name": [ModelTurn(text="The answer is Park.")],
        }
    )
    progress_calls: list[tuple[int, int]] = []
    rows, summary = run_benchmark(
        items,
        provider,
        progress=lambda i, total, result: progress_calls.append((i, total)),
    )
    assert len(rows) == 4
    assert progress_calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert summary["overall"]["n"] == 4
    assert summary["overall"]["correct"] == 2
    assert summary["overall"]["accuracy"] == pytest.approx(0.5)
    assert summary["overall"]["execution_success_rate"] == pytest.approx(1.0)
    assert summary["by_language"]["ja"]["accuracy"] == pytest.approx(1.0)
    assert summary["by_language"]["en"]["accuracy"] == pytest.approx(0.0)
    assert summary["by_language"]["ja"]["n"] == 2
    assert summary["by_language"]["en"]["n"] == 2
    assert summary["by_language"]["ja"]["input_tokens"] == 2
    assert summary["by_category"]["count"]["correct"] == 1
    table = format_summary(summary)
    assert "Japanese (ja)" in table and "English (en)" in table and "Overall" in table
    assert "100.0%" in table and "0.0%" in table

    # Filtering and limit.
    _rows_ja, summary_ja = run_benchmark(items, provider, lang="ja")
    assert summary_ja["overall"]["n"] == 2 and list(summary_ja["by_language"]) == ["ja"]
    rows_one, _ = run_benchmark(items, provider, category="name", limit=1)
    assert len(rows_one) == 1 and rows_one[0]["category"] == "name"


def test_harness_marks_tool_errors_and_provider_failures_as_execution_failures():
    items = [
        {
            "id": "a_ja",
            "pair_id": "a",
            "lang": "ja",
            "category": "count",
            "question": "Q_tool_error",
            "answer": 3,
            "answer_type": "number",
        },
        {
            "id": "b_ja",
            "pair_id": "b",
            "lang": "ja",
            "category": "count",
            "question": "Q_provider_error",
            "answer": 3,
            "answer_type": "number",
        },
    ]
    provider = ScriptedProvider(
        {
            "Q_tool_error": [
                ModelTurn(tool_calls=[ToolCall("c1", "nope", {})]),
                ModelTurn(text="3です"),
            ],
            "Q_provider_error": [RuntimeError("api down")],
        }
    )
    rows, summary = run_benchmark(items, provider)
    assert rows[0]["correct"] is True
    assert rows[0]["execution_success"] is False
    assert rows[0]["error"].startswith("tool_error:nope")
    assert rows[1]["correct"] is False
    assert rows[1]["execution_success"] is False
    assert "RuntimeError: api down" in rows[1]["error"]
    assert summary["overall"]["accuracy"] == pytest.approx(0.5)
    assert summary["overall"]["execution_success_rate"] == pytest.approx(0.0)
    assert summarize(rows) == summary


def test_harness_aborts_on_auth_error_instead_of_failing_every_question():
    items = _bench_items()
    script = {
        item["question"]: [
            LLMProviderError("OpenCode Go HTTP 401: Invalid credential", status_code=401)
        ]
        for item in items
    }
    provider = ScriptedProvider(script)
    with pytest.raises(BenchmarkAborted, match="aborted at question 1/4 \\(p1_ja\\)") as info:
        run_benchmark(items, provider)
    assert len(provider.requests) == 1
    assert info.value.results == []
