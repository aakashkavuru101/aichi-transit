"""Run the bilingual benchmark against an LLM provider and report metrics.

Metrics reported separately for JA and EN:
  accuracy               = correct / questions
  execution_success_rate = agent produced a final answer without max-turn errors
                           and every tool call succeeded
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from ..agent.llm import LLMProvider, LLMProviderError
from ..agent.loop import run_agent
from .check import check_answer

ProgressCallback = Callable[[int, int, dict[str, Any]], None]


class BenchmarkAborted(RuntimeError):
    """Fatal provider/auth failure; stop instead of failing every question."""

    def __init__(self, message: str, results: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.results = results or []


def _is_fatal_provider_error(exc: LLMProviderError) -> bool:
    if exc.status_code in (401, 402, 403):
        return True
    return "OPENCODE_API_KEY is not set" in str(exc)


def evaluate_item(
    item: dict[str, Any],
    provider: LLMProvider,
    db_path: Path | str | None = None,
    max_turns: int | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    tool_calls: list[dict[str, Any]] = []
    answer = ""
    error: str | None = None
    turns = 0
    input_tokens = 0
    output_tokens = 0
    provider_exc: str | None = None
    try:
        result = run_agent(
            item["question"],
            provider,
            db_path=db_path,
            max_turns=max_turns,
            today=today,
        )
        answer = result.answer
        tool_calls = result.tool_calls
        turns = result.turns
        input_tokens = result.input_tokens
        output_tokens = result.output_tokens
        error = result.error
        tools_ok = all(bool(call.get("ok")) for call in tool_calls)
        execution_success = error is None and tools_ok and bool(answer.strip())
        if error is None and not tools_ok:
            failed = next(call for call in tool_calls if not call.get("ok"))
            error = f"tool_error:{failed.get('name')}: {failed.get('error')}"
    except LLMProviderError as exc:
        if _is_fatal_provider_error(exc):
            raise
        execution_success = False
        provider_exc = f"{type(exc).__name__}: {exc}"
        error = error or provider_exc
    except Exception as exc:  # noqa: BLE001 - eval loop must keep going on provider errors
        execution_success = False
        provider_exc = f"{type(exc).__name__}: {exc}"
        error = error or provider_exc
    correct = check_answer(item, answer)
    return {
        "id": item["id"],
        "pair_id": item["pair_id"],
        "lang": item["lang"],
        "category": item["category"],
        "question": item["question"],
        "expected_answer": item["answer"],
        "answer_type": item["answer_type"],
        "predicted_answer": answer,
        "correct": correct,
        "execution_success": execution_success,
        "error": error,
        "tool_calls": tool_calls,
        "turns": turns,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for row in rows if row["correct"])
    executed = sum(1 for row in rows if row["execution_success"])
    return {
        "n": n,
        "correct": correct,
        "accuracy": (correct / n) if n else None,
        "executed": executed,
        "execution_success_rate": (executed / n) if n else None,
        "avg_turns": (sum(row["turns"] for row in rows) / n) if n else None,
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_language: dict[str, dict[str, Any]] = {}
    for lang in sorted({row["lang"] for row in results}):
        by_language[lang] = _metrics([row for row in results if row["lang"] == lang])
    by_category: dict[str, dict[str, Any]] = {}
    categories = sorted({row["category"] for row in results})
    for category in categories:
        by_category[category] = _metrics([row for row in results if row["category"] == category])
    return {
        "overall": _metrics(results),
        "by_language": by_language,
        "by_category": by_category,
    }


def run_benchmark(
    items: list[dict[str, Any]],
    provider: LLMProvider,
    db_path: Path | str | None = None,
    max_turns: int | None = None,
    limit: int | None = None,
    lang: str | None = None,
    category: str | None = None,
    progress: ProgressCallback | None = None,
    today: date | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected = list(items)
    if lang:
        selected = [item for item in selected if item["lang"] == lang]
    if category:
        selected = [item for item in selected if item["category"] == category]
    if limit is not None:
        selected = selected[: max(0, int(limit))]
    results: list[dict[str, Any]] = []
    total = len(selected)
    for index, item in enumerate(selected, start=1):
        try:
            result = evaluate_item(
                item, provider, db_path=db_path, max_turns=max_turns, today=today
            )
        except LLMProviderError as exc:
            raise BenchmarkAborted(
                f"aborted at question {index}/{total} ({item['id']}): {exc}",
                results=results,
            ) from exc
        results.append(result)
        if progress is not None:
            progress(index, total, result)
    return results, summarize(results)


def write_results_jsonl(results: list[dict[str, Any]], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return out


def write_summary_json(summary: dict[str, Any], path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def format_summary(summary: dict[str, Any]) -> str:
    lines = [
        "| Language | Questions | Accuracy | Execution success |",
        "|---|---:|---:|---:|",
    ]
    labels = {"ja": "Japanese (ja)", "en": "English (en)"}
    for lang, metrics in summary.get("by_language", {}).items():
        lines.append(
            f"| {labels.get(lang, lang)} | {metrics['n']} | {_pct(metrics['accuracy'])} "
            f"| {_pct(metrics['execution_success_rate'])} |"
        )
    overall = summary.get("overall", {})
    lines.append(
        f"| Overall | {overall.get('n', 0)} | {_pct(overall.get('accuracy'))} "
        f"| {_pct(overall.get('execution_success_rate'))} |"
    )
    categories = summary.get("by_category", {})
    if categories:
        lines += [
            "",
            "| Category | Questions | Accuracy | Execution success |",
            "|---|---:|---:|---:|",
        ]
        for category, metrics in categories.items():
            lines.append(
                f"| {category} | {metrics['n']} | {_pct(metrics['accuracy'])} "
                f"| {_pct(metrics['execution_success_rate'])} |"
            )
    return "\n".join(lines)
