#!/usr/bin/env python3
"""Generate the SVG charts embedded in README.md / README.ja.md.

Pure standard library: reads docs/data/*.json and writes docs/assets/*.svg.
Run: uv run python scripts/build_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "assets"

INK = "#0f172a"
MUTED = "#64748b"
TEAL = "#0f766e"
AMBER = "#d97706"
BLUE = "#2563eb"
VIOLET = "#7c3aed"
GRID = "#e2e8f0"
PANEL = "#ffffff"
BG = "#f8fafc"
BORDER = "#e2e8f0"
FONT = "Inter, 'Noto Sans JP', 'Hiragino Sans', system-ui, -apple-system, sans-serif"


def text(
    x: float,
    y: float,
    value: object,
    *,
    size: float = 12,
    fill: str = INK,
    weight: int = 400,
    anchor: str = "start",
    family: str | None = None,
) -> str:
    family_attr = f' font-family="{escape(family)}"' if family else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{family_attr}>'
        f"{escape(str(value))}</text>"
    )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = PANEL,
    stroke: str | None = None,
    rx: float = 0,
    extra: str = "",
) -> str:
    stroke_attr = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
    rx_attr = f' rx="{rx}" ry="{rx}"' if rx else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'fill="{fill}"{stroke_attr}{rx_attr}{extra}/>'
    )


def circle(cx: float, cy: float, r: float, *, fill: str) -> str:
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"/>'


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = GRID,
    width: float = 1,
    dash: str | None = None,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{stroke}" stroke-width="{width}"{dash_attr}/>'
    )


def svg_open(width: int, height: int, title: str, desc: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc" '
        f'font-family="{escape(FONT)}">\n'
        f'<title id="chart-title">{escape(title)}</title>\n'
        f'<desc id="chart-desc">{escape(desc)}</desc>\n'
        f"<style>text {{ font-family: {FONT}; }}</style>\n"
        + rect(0, 0, width, height, fill=BG, rx=18)
    )


def svg_close() -> str:
    return "\n</svg>\n"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def compact_int(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}k"
    return str(value)


def legend(colours: list[tuple[str, str]], x: float, y: float, *, gap: float = 112) -> str:
    parts = []
    for i, (label, colour) in enumerate(colours):
        cx = x + i * gap
        parts.append(rect(cx, y - 9, 11, 11, fill=colour, rx=2))
        parts.append(text(cx + 17, y, label, size=11, fill=INK))
    return "".join(parts)


def pct_compact(value: float) -> str:
    return "100%" if value >= 0.99995 else pct(value, 1)


def chart_benchmark_languages(bench: dict) -> str:
    width, height = 980, 356
    parts = [
        svg_open(
            width,
            height,
            "Bilingual benchmark — accuracy and execution success",
            "Benchmark v0 clean combined (128 questions) and v1 held-out run 1 (228 questions), "
            "Japanese, English and overall accuracy and execution success.",
        ),
        text(30, 34, "Bilingual benchmark — accuracy & execution success", size=22, weight=700),
        text(
            30,
            55,
            "Aichi GTFS-JP Q&A agent · DeepSeek V4.1 Flash 1214 (OpenCode Go) · "
            "answers computed by code from DuckDB",
            size=11.5,
            fill=MUTED,
        ),
        legend([("Accuracy", TEAL), ("Execution success", AMBER)], 735, 35, gap=108),
    ]
    panels = [
        (
            30,
            "Benchmark v0 — clean combined (128 Q)",
            "13 categories · v0+retry merged",
            bench["v0"],
        ),
        (
            510,
            "Benchmark v1 — held-out run 1 (228 Q)",
            "19 categories · pinned snapshot",
            bench["v1"],
        ),
    ]
    for panel_x, title, subtitle, summary in panels:
        panel_w, panel_y, panel_h = 460, 76, 226
        parts.append(rect(panel_x, panel_y, panel_w, panel_h, fill=PANEL, stroke=BORDER, rx=12))
        parts.append(text(panel_x + 18, panel_y + 26, title, size=14, weight=600))
        parts.append(text(panel_x + 18, panel_y + 43, subtitle, size=10.5, fill=MUTED))
        plot_left = panel_x + 48
        plot_right = panel_x + panel_w - 18
        plot_top = panel_y + 66
        plot_bottom = panel_y + 178
        max_h = plot_bottom - plot_top
        for tick in (0, 25, 50, 75, 100):
            y = plot_bottom - tick / 100 * max_h
            parts.append(line(plot_left, y, plot_right, y, stroke=GRID, width=1))
            if tick in (0, 50, 100):
                parts.append(
                    text(plot_left - 8, y + 3, f"{tick}%", size=9.5, fill=MUTED, anchor="end")
                )
        groups = [
            ("JA", summary["by_language"]["ja"]),
            ("EN", summary["by_language"]["en"]),
            ("Overall", summary),
        ]
        group_w = (plot_right - plot_left) / 3
        for idx, (label, item) in enumerate(groups):
            center = plot_left + (idx + 0.5) * group_w
            for offset, value, colour in (
                (-34, item["accuracy"], TEAL),
                (6, item["execution_success_rate"], AMBER),
            ):
                bar_h = max(1.0, value * max_h)
                top = plot_bottom - bar_h
                parts.append(rect(center + offset, top, 18, bar_h, fill=colour, rx=3))
                parts.append(
                    text(
                        center + offset + 9,
                        top - 5,
                        pct_compact(value),
                        size=9,
                        weight=600,
                        anchor="middle",
                    )
                )
            parts.append(
                text(
                    center,
                    plot_bottom + 22,
                    label,
                    size=11.5,
                    fill=INK,
                    weight=600,
                    anchor="middle",
                )
            )
    parts.append(
        text(
            30,
            332,
            "Accuracy = correct / questions · Execution success = all tool calls succeeded · "
            "source: benchmark/results_*.summary.json",
            size=10,
            fill=MUTED,
        )
    )
    parts.append(svg_close())
    return "".join(parts)


def chart_v1_categories(bench: dict) -> str:
    summary = bench["v1"]
    new_categories = set(bench.get("v1_new_categories", []))
    ordered = sorted(
        summary["by_category"].items(),
        key=lambda item: (
            -item[1]["accuracy"],
            -item[1]["execution_success_rate"],
            item[0],
        ),
    )
    row_h = 28
    top = 129
    width = 980
    height = top + len(ordered) * row_h + 70
    parts = [
        svg_open(
            width,
            height,
            "Benchmark v1 — accuracy and execution success by category",
            "Horizontal paired bars for 19 benchmark v1 categories; new v1 categories marked with a dot.",
        ),
        text(
            32, 34, "Benchmark v1 — accuracy & execution success by category", size=21, weight=700
        ),
        text(
            32,
            55,
            "228 questions · 114 mirrored JA/EN pairs · held-out run 2026-12-24 · "
            "DeepSeek V4.1 Flash 1214 (OpenCode Go)",
            size=11.5,
            fill=MUTED,
        ),
        legend([("Accuracy", TEAL), ("Execution success", AMBER)], 520, 82, gap=112),
        circle(800, 77, 4, fill=AMBER),
        text(810, 82, "new in v1", size=11, fill=MUTED),
        text(46, 108, "Category", size=10, fill=MUTED, weight=600),
        text(825, 108, "Accuracy", size=10, fill=TEAL, weight=600, anchor="end"),
        text(925, 108, "Exec. success", size=10, fill=AMBER, weight=600, anchor="end"),
    ]
    plot_left, plot_right = 330, 730
    plot_w = plot_right - plot_left
    grid_top, grid_bottom = 127, top + len(ordered) * row_h
    for tick in (0, 25, 50, 75, 100):
        x = plot_left + tick / 100 * plot_w
        parts.append(line(x, grid_top, x, grid_bottom, stroke=GRID, width=1))
        if tick in (0, 50, 100):
            parts.append(text(x, grid_top - 4, f"{tick}%", size=9, fill=MUTED, anchor="middle"))
    for idx, (category, metrics) in enumerate(ordered):
        row_top = top + idx * row_h
        if idx % 2 == 0:
            parts.append(rect(32, row_top, 916, row_h, fill="#eef2f7", rx=4))
        if category in new_categories:
            parts.append(circle(36, row_top + 14, 3.6, fill=AMBER))
        parts.append(text(48, row_top + 18.5, category, size=11.5, fill=INK, weight=500))
        for offset, value, colour in (
            (4, metrics["accuracy"], TEAL),
            (15, metrics["execution_success_rate"], AMBER),
        ):
            bar_w = max(1.0, value * plot_w)
            parts.append(rect(plot_left, row_top + offset, bar_w, 9, fill=colour, rx=2))
        parts.append(
            text(
                825,
                row_top + 18.5,
                pct(metrics["accuracy"], 1),
                size=10.5,
                fill=TEAL,
                weight=600,
                anchor="end",
            )
        )
        parts.append(
            text(
                925,
                row_top + 18.5,
                pct(metrics["execution_success_rate"], 1),
                size=10.5,
                fill=AMBER,
                weight=600,
                anchor="end",
            )
        )
    note_y = grid_bottom + 28
    parts.append(
        text(
            32,
            note_y,
            "All six new v1 categories (dots) scored 100% accuracy · 14 of 19 categories "
            "at 100% accuracy.",
            size=10.5,
            fill=MUTED,
        )
    )
    parts.append(
        text(
            32,
            note_y + 17,
            "7 incorrect answers were all max_turns_exceeded; 7 additional Binder/SQL tool "
            "errors still ended with correct answers.",
            size=10.5,
            fill=MUTED,
        )
    )
    parts.append(svg_close())
    return "".join(parts)


def chart_archive(data: dict) -> str:
    width, height = 960, 462
    parts = [
        svg_open(
            width,
            height,
            "Archived data — static coverage and continuous GTFS-RT capture",
            f"Snapshot of {data.get('static', {}).get('feeds', '—')} static feeds, "
            f"{data.get('static', {}).get('stops_current', 0):,} stops, 4 GTFS-RT feeds, and "
            f"{data.get('raw_snapshots', 0):,} raw snapshots with per-day capture counts and "
            "extracted RT table counts.",
        ),
        text(
            30,
            34,
            "Archived data — static coverage & continuous GTFS-RT capture",
            size=22,
            weight=700,
        ),
        text(
            30,
            55,
            f"Snapshot {data.get('generated_at', '')[:16].replace('T', ' ')} JST · "
            "GTFS Data Repository + ODPT Center (Nagoya SRT)",
            size=11.5,
            fill=MUTED,
        ),
    ]
    static = data.get("static", {})
    cards = [
        ("Static GTFS-JP feeds", str(static.get("feeds", "—")), "current + versioned history"),
        ("Current stops", f"{static.get('stops_current', 0):,}", "typed stop views across Aichi"),
        ("GTFS-RT feeds archived", "4", "Chita · Owariasahi · Tokoname · SRT"),
        (
            "Raw RT snapshots",
            f"{data.get('raw_snapshots', 0):,}",
            f"{data.get('raw_mb', 0):.0f} MB gzip payload",
        ),
    ]
    card_w = (900 - 3 * 12) / 4
    for idx, (label, value, sub) in enumerate(cards):
        x = 30 + idx * (card_w + 12)
        parts.append(rect(x, 72, card_w, 76, fill=PANEL, stroke=BORDER, rx=12))
        parts.append(text(x + 14, 92, label, size=10, fill=MUTED, weight=600))
        parts.append(text(x + 14, 122, value, size=25, weight=700))
        parts.append(text(x + 14, 139, sub, size=9.5, fill=MUTED))

    # Left panel: per-day snapshot bars.
    lx, ly, lw, lh = 30, 166, 562, 238
    parts.append(rect(lx, ly, lw, lh, fill=PANEL, stroke=BORDER, rx=12))
    parts.append(text(lx + 16, ly + 24, "Raw snapshots by JST day", size=13.5, weight=600))
    parts.append(
        text(
            lx + 16,
            ly + 40,
            "9 GTFS-RT + 3 SRT endpoints · 20 s interval",
            size=10,
            fill=MUTED,
        )
    )
    days = data.get("per_day_jst", [])
    plot_left, plot_right = lx + 48, lx + lw - 16
    plot_top, plot_bottom = ly + 64, ly + 174
    max_count = max((d["snapshots"] for d in days), default=1)
    axis_max = max(45000, int((max_count * 1.15 + 4999) // 5000) * 5000)
    ticks = [axis_max * i / 3 for i in range(4)]
    for tick in ticks:
        y = plot_bottom - tick / axis_max * (plot_bottom - plot_top)
        parts.append(line(plot_left, y, plot_right, y, stroke=GRID, width=1))
        parts.append(
            text(
                plot_left - 7,
                y + 3,
                f"{tick / 1000:.0f}k" if tick else "0",
                size=9,
                fill=MUTED,
                anchor="end",
            )
        )
    n_days = max(1, len(days))
    slot = (plot_right - plot_left) / n_days
    bar_w = min(34.0, slot * 0.58)
    for idx, day in enumerate(days):
        center = plot_left + (idx + 0.5) * slot
        bar_h = day["snapshots"] / axis_max * (plot_bottom - plot_top)
        color = TEAL if day["snapshots"] > 20000 else "#94a3b8"
        parts.append(rect(center - bar_w / 2, plot_bottom - bar_h, bar_w, bar_h, fill=color, rx=3))
        label = f"{day['snapshots'] / 1000:.1f}k"
        parts.append(
            text(
                center,
                plot_bottom - bar_h - 5,
                label,
                size=9,
                fill=INK,
                weight=600,
                anchor="middle",
            )
        )
        short = day["date"][5:].replace("-", "/")
        parts.append(text(center, plot_bottom + 17, short, size=9.5, fill=MUTED, anchor="middle"))
    parts.append(
        text(
            lx + 16,
            ly + lh - 14,
            "Partial days at archive start/end · full days ≈ 23.2 h / 97–99% coverage",
            size=9.5,
            fill=MUTED,
        )
    )

    # Right panel: extracted RT table counts.
    rx0, ry0, rw, rh = 608, 166, 322, 238
    parts.append(rect(rx0, ry0, rw, rh, fill=PANEL, stroke=BORDER, rx=12))
    parts.append(text(rx0 + 16, ry0 + 24, "Extracted RT tables", size=13.5, weight=600))
    parts.append(text(rx0 + 16, ry0 + 40, "latest hourly extraction", size=10, fill=MUTED))
    rows = [
        ("rt_stop_time_updates", data.get("rt_tables", {}).get("rt_stop_time_updates", 0), BLUE),
        ("rt_trip_updates", data.get("rt_tables", {}).get("rt_trip_updates", 0), TEAL),
        ("rt_vehicle_positions", data.get("rt_tables", {}).get("rt_vehicle_positions", 0), VIOLET),
        ("rt_alerts", data.get("rt_tables", {}).get("rt_alerts", 0), AMBER),
    ]
    for idx, (name, count, colour) in enumerate(rows):
        y = ry0 + 68 + idx * 30
        parts.append(rect(rx0 + 16, y - 9, 6, 6, fill=colour, rx=1))
        parts.append(text(rx0 + 28, y, name, size=10.5, fill="#334155", family="monospace"))
        parts.append(text(rx0 + rw - 16, y, f"{count:,}", size=11.5, weight=700, anchor="end"))
        if idx < len(rows) - 1:
            parts.append(line(rx0 + 16, y + 11, rx0 + rw - 16, y + 11, stroke=GRID, width=1))
    alerts_count = data.get("rt_tables", {}).get("rt_alerts", 0)
    parts.append(
        text(
            rx0 + 16,
            ry0 + 199,
            f"Raw alerts {alerts_count:,} → 2 unique notices after dedupe.",
            size=9.5,
            fill=MUTED,
        )
    )
    parts.append(
        text(
            rx0 + 16,
            ry0 + 214,
            f"On disk: {data.get('raw_on_disk_mb', 0)} MB APFS blocks "
            f"({data.get('raw_mb', 0):.0f} MB payload).",
            size=9.5,
            fill=MUTED,
        )
    )
    parts.append(
        text(
            30,
            438,
            "Source: docs/data/archive_stats.json · static DB: 32 feeds / 5,790 stops · "
            "raw archive begins 2026-12-17 03:00 JST",
            size=10,
            fill=MUTED,
        )
    )
    parts.append(svg_close())
    return "".join(parts)


def chart_a2(data: dict) -> str:
    width, height = 960, 430
    rolling = data["rolling_delay"]
    days = rolling["days"]
    baseline = data["baseline_by_feed"]
    feed_labels = {
        "chitacity__chita-aiaibus": "Chita",
        "owariasahicity__communitybus": "Owariasahi",
        "tokonamecity__Gruun": "Tokoname",
    }
    parts = [
        svg_open(
            width,
            height,
            "Model A2 — exploratory delay anomaly baseline",
            "Rolling delay anomaly rates by target date and baseline delay/headway flag rates by feed; "
            "exploratory with no ground-truth labels.",
        ),
        text(30, 34, "Model A2 — exploratory delay anomaly baseline", size=22, weight=700),
        text(
            30,
            55,
            "Robust median/MAD z-score per feed / stop / hour (JST) · threshold 3.5 · "
            "no ground-truth anomaly labels",
            size=11.5,
            fill=MUTED,
        ),
        rect(800, 16, 132, 25, fill="#fef3c7", stroke="#f59e0b", rx=12),
        text(866, 33, "EXPLORATORY", size=10.5, fill="#92400e", weight=700, anchor="middle"),
    ]

    # Left panel: rolling delay anomaly rate.
    lx, ly, lw, lh = 30, 76, 536, 254
    parts.append(rect(lx, ly, lw, lh, fill=PANEL, stroke=BORDER, rx=12))
    parts.append(
        text(lx + 16, ly + 24, "Rolling delay anomaly rate by target day", size=13.5, weight=600)
    )
    pooled = rolling["pooled"]
    parts.append(
        text(
            lx + 16,
            ly + 41,
            f"Expanding window · pooled {pooled['anomalies']:,}/{pooled['observations']:,} = "
            f"{pct(pooled['rate'], 2)} (95% CI {pct(pooled['ci'][0], 2)}–{pct(pooled['ci'][1], 2)})",
            size=10,
            fill=MUTED,
        )
    )
    parts.append(
        line(lx + lw - 128, ly + 21, lx + lw - 104, ly + 21, stroke=AMBER, width=1.3, dash="5 4")
    )
    parts.append(
        text(lx + lw - 98, ly + 25, f"pooled {pct(pooled['rate'], 2)}", size=10, fill="#b45309")
    )
    plot_left, plot_right = lx + 46, lx + lw - 18
    plot_top, plot_bottom = ly + 64, ly + 190
    max_rate = 0.14
    for tick in (0, 0.05, 0.10):
        y = plot_bottom - tick / max_rate * (plot_bottom - plot_top)
        parts.append(line(plot_left, y, plot_right, y, stroke=GRID, width=1))
        parts.append(
            text(plot_left - 7, y + 3, f"{tick * 100:.0f}%", size=9, fill=MUTED, anchor="end")
        )
    slot = (plot_right - plot_left) / max(1, len(days))
    bar_w = min(46.0, slot * 0.5)
    for idx, day in enumerate(days):
        center = plot_left + (idx + 0.5) * slot
        h = day["rate"] / max_rate * (plot_bottom - plot_top)
        top = plot_bottom - h
        parts.append(rect(center - bar_w / 2, top, bar_w, h, fill=BLUE, rx=3))
        ci_low, ci_high = day["ci"]
        y_low = plot_bottom - ci_low / max_rate * (plot_bottom - plot_top)
        y_high = plot_bottom - ci_high / max_rate * (plot_bottom - plot_top)
        parts.append(line(center, y_low, center, y_high, stroke=INK, width=1.2))
        parts.append(line(center - 7, y_low, center + 7, y_low, stroke=INK, width=1.2))
        parts.append(line(center - 7, y_high, center + 7, y_high, stroke=INK, width=1.2))
        parts.append(
            text(center, y_high - 6, pct(day["rate"], 2), size=9.5, weight=600, anchor="middle")
        )
        parts.append(
            text(
                center,
                plot_bottom + 18,
                day["date"][5:].replace("-", "/"),
                size=10,
                fill=MUTED,
                anchor="middle",
            )
        )
    pooled_y = plot_bottom - pooled["rate"] / max_rate * (plot_bottom - plot_top)
    parts.append(
        line(plot_left, pooled_y, plot_right, pooled_y, stroke=AMBER, width=1.3, dash="5 4")
    )
    parts.append(
        text(
            lx + 16,
            ly + lh - 12,
            "Small sample: 5 target days · 3 community-bus feeds · daily rates 2.5%–10.1%",
            size=9.5,
            fill=MUTED,
        )
    )

    # Right panel: baseline rates by feed.
    rx0, ry0, rw, rh = 586, 76, 344, 254
    parts.append(rect(rx0, ry0, rw, rh, fill=PANEL, stroke=BORDER, rx=12))
    parts.append(text(rx0 + 16, ry0 + 24, "Baseline flag rate by feed", size=13.5, weight=600))
    parts.append(
        text(rx0 + 16, ry0 + 41, "2026-12-21 baseline runs · delay vs headway", size=10, fill=MUTED)
    )
    parts.append(legend([("Delay", BLUE), ("Headway", VIOLET)], rx0 + 16, ry0 + 59, gap=82))
    bar_left, bar_right = rx0 + 88, rx0 + rw - 52
    bar_w = bar_right - bar_left
    max_feed_rate = 0.10
    delays = baseline["delays"]["by_feed"]
    headways = baseline["headways"]["by_feed"]
    feeds_order = [
        "chitacity__chita-aiaibus",
        "owariasahicity__communitybus",
        "tokonamecity__Gruun",
    ]
    for idx, feed in enumerate(feeds_order):
        row_top = ry0 + 84 + idx * 53
        parts.append(text(rx0 + 16, row_top + 20, feed_labels[feed], size=11, weight=600))
        for offset, metrics, colour in (
            (6, delays[feed], BLUE),
            (24, headways[feed], VIOLET),
        ):
            value = metrics["rate"]
            w = max(1.0, value / max_feed_rate * bar_w)
            parts.append(rect(bar_left, row_top + offset, w, 11, fill=colour, rx=2))
            parts.append(
                text(
                    bar_left + w + 6,
                    row_top + offset + 9.5,
                    pct(value, 1),
                    size=9.5,
                    weight=600,
                )
            )
    parts.append(
        text(
            rx0 + 16,
            ry0 + rh - 12,
            "Rates are model flags, not validated error rates.",
            size=9.5,
            fill=MUTED,
        )
    )
    parts.append(
        text(
            30,
            376,
            "Alerts dedupe: 41,844 raw snapshots → 2 unique recurring Chita notices "
            "(year-end closure, vehicle substitution); not usable as stop/time labels yet.",
            size=10.5,
            fill=MUTED,
        )
    )
    parts.append(
        text(
            30,
            393,
            "Sources: reports/a2_validation.md · reports/a2_baseline_v0.md · "
            "docs/data/a2_validation.json · exploratory only",
            size=10.5,
            fill=MUTED,
        )
    )
    parts.append(svg_close())
    return "".join(parts)


def main() -> None:
    bench = json.loads((DATA / "benchmark_summary.json").read_text(encoding="utf-8"))
    archive = json.loads((DATA / "archive_stats.json").read_text(encoding="utf-8"))
    a2 = json.loads((DATA / "a2_validation.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {
        "benchmark_languages.svg": chart_benchmark_languages(bench),
        "benchmark_v1_categories.svg": chart_v1_categories(bench),
        "data_archive.svg": chart_archive(archive),
        "a2_validation.svg": chart_a2(a2),
    }
    for name, svg in charts.items():
        path = OUT / name
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path} ({len(svg.encode('utf-8')):,} bytes)")


if __name__ == "__main__":
    main()
