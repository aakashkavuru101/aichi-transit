# Codex UI prompt — Aichi Transit demo site

Copy everything inside the prompt block below into Codex. It is written to be pasted as-is.

---

You are building the public demo UI for **Aichi Transit**, an open-source Aichi Prefecture public-transport open-data project for the 公共交通オープンデータチャレンジ2026.

Work in the repository at `/Users/aakashkavuru/Desktop/aichi-proj`.
Read `AGENTS.md`, `README.md`, `ATTRIBUTION.md`, `src/aichi_transit/app/server.py`, and `src/aichi_transit/app/static/index.html` first.

## Ownership and hard constraints

- You own ONLY the demo frontend:
  - `src/aichi_transit/app/static/index.html` (replace/rebuild it)
  - optionally additional frontend assets under `src/aichi_transit/app/static/`
  - and, ONLY if needed to serve those assets, a minimal StaticFiles mount in `src/aichi_transit/app/server.py`.
- Do NOT change any API endpoint path, query parameter, response schema, status code, or backend data logic in `server.py`.
- Do NOT modify `agent/`, `models/`, `bench/`, `collect/`, `typed/`, `cli.py`, `config.py`, tests, `pyproject.toml`, `AGENTS.md`, `README.md`, or anything in `data/`.
- Do NOT add Node/Vite/React build tooling. Use a self-contained HTML/CSS/JS page (vanilla JS + MapLibre GL JS from CDN) so `uv run aichi-transit-demo` works immediately.
- Do NOT hardcode API keys, fetch `.env`, or call the OpenCode/LLM provider directly. Chat goes only through `POST /api/chat`.
- Do NOT invent transit data, stop names, timetables, benchmark numbers, or anomaly numbers. All values must come from the APIs.
- Do NOT fabricate a contact email; use a small placeholder element for contact info that the maintainer can fill later.
- Keep attribution visible: GTFS Data Repository / gtfs-data.jp, per-feed licences (link/text referring to `ATTRIBUTION.md`), and OpenStreetMap map tile attribution.
- Do not claim A2 anomaly results are validated findings. Label them clearly as **exploratory**.
- No external map API keys (use MapLibre + OpenStreetMap raster tiles, or another keyless setup). Internet is available for CDN/tiles.
- Keep all Japanese text accurate and natural; the UI must fully support Japanese and English.
- Do not run `ruff format .` or format unrelated files. If you touch `server.py`, run `uv run pytest tests/test_app.py -q` and keep all tests passing.

## Existing backend API contract (fixed; use these exact shapes)

Base: `http://127.0.0.1:8000`

1. `GET /api/health` (alias `/health`)
   -> `{"status": "ok", "db_ready": true|false}`

2. `GET /api/feeds`
   -> array of feed objects:
   ```json
   {
     "feed_key": "chitacity__chita-aiaibus",
     "organization_name": "知多市",
     "feed_name": "知多市コミュニティバス「あいあいバス」",
     "feed_license": "CC BY 4.0",
     "feed_license_url": "https://...",
     "feed_memo": "...",
     "has_rt": true,
     "last_updated_at": "2026-03-04",
     "latest_start_date": "2026-03-03",
     "latest_end_date": "2027-03-31",
     "discontinued": false,
     "versions": [{"version": "9203cc7649ae", "rid": "current"}]
   }
   ```
   Some nullable fields may be `null`. There are 33 feeds (32 GTFS Data Repository + Nagoya SRT via ODPT Center). `has_rt` is true for 4 feeds (Chita, Owariasahi, Tokoname, Nagoya SRT).

3. `GET /api/stops.geojson?feed_key=<optional>&limit=<1..10000>`
   -> GeoJSON FeatureCollection of Point features:
   ```json
   {
     "type": "FeatureCollection",
     "features": [{
       "type": "Feature",
       "geometry": {"type": "Point", "coordinates": [136.86, 35.0]},
       "properties": {"feed_key": "chitacity__chita-aiaibus", "stop_id": "1_01", "stop_name": "朝倉駅前"}
     }]
   }
   ```
   No `feed_key` returns up to 5,000 stops across all feeds (currently 5,801 total in DB after adding Nagoya SRT). Filtering by `feed_key` returns that feed’s stops. 503 JSON `{"detail": "..."}` if DB unavailable.

4. `POST /api/chat`
   Request JSON: `{"question": "..."}`
   200 response:
   ```json
   {
     "answer": "日本語または英語の回答",
     "error": null,
     "turns": 2,
     "tool_calls": [{"name": "list_feeds", "ok": true}, {"name": "search_stops", "ok": true}]
   }
   ```
   Errors:
   - 400 `{"detail": "question must not be empty"}`
   - 503 `{"detail": "Set OPENCODE_API_KEY in .env to enable chat"}` when no key is configured
   - 502 `{"detail": "LLM provider error: ..."}`
   The answer can take 10–60+ seconds; tool calls may turn red (`ok: false`) while the answer still succeeds. Handle all states gracefully.

5. `GET /api/results`
   ```json
   {
     "benchmark": {
       "overall": {"n": 128, "correct": 128, "accuracy": 1.0, "executed": 126, "execution_success_rate": 0.984375, "avg_turns": 3.3125, "input_tokens": 2646050, "output_tokens": 64173},
       "by_language": {"ja": {...same metric fields...}, "en": {...}},
       "by_category": {"departure_count": {...}, "...": {...}}
     },
     "anomalies": {
       "delays": {"observations": 13085, "anomalies": 656, "anomaly_rate": 0.0501, "by_feed": {"chitacity__chita-aiaibus": {"observations": 2416, "anomalies": 77, "anomaly_rate": 0.0319}}},
       "headways": {"observations": 11117, "anomalies": 862, "anomaly_rate": 0.0775, "by_feed": {...}}
     }
   }
   ```
   Any of `benchmark`, `anomalies.delays`, `anomalies.headways` may be `null`. Values are dynamic; render from response, never hardcode.

6. POST /api/plan (optional journey-planner feature; now available)
   Request JSON:
   ```json
   {
     "from_feed_key": "chitacity__chita-aiaibus",
     "from_stop_id": "1_01",
     "to_feed_key": "chitacity__chita-aiaibus",
     "to_stop_id": "1_03",
     "service_date": "2026-12-24",
     "depart_after": "07:00",
     "max_transfers": 2,
     "max_walk_m": 400.0,
     "max_results": 3
   }
   ```
   Only from/to feed+stop and service_date are required; service_date defaults to today JST, depart_after to "00:00", max_transfers 2, max_walk_m 400, max_results 3.
   200 response:
   ```json
   {
     "found": true,
     "itineraries": [{
       "departure_time": "07:00:00",
       "arrival_time": "07:30:00",
       "departure_sec": 25200,
       "arrival_sec": 27000,
       "total_minutes": 30,
       "transfers": 0,
       "legs": [{
         "type": "transit",
         "feed_key": "...", "trip_id": "...", "route_id": "...",
         "route_short_name": "...", "route_long_name": "...",
         "from_feed_key": "...", "from_stop_id": "...", "from_stop_name": "...",
         "to_feed_key": "...", "to_stop_id": "...", "to_stop_name": "...",
         "departure_time": "07:00:00", "arrival_time": "07:30:00",
         "departure_sec": 25200, "arrival_sec": 27000
       }]
     }]
   }
   ```
   Walk legs use type "walk" with from_*/to_* stops, distance_m, walk_sec, departure_time/sec, arrival_time/sec.
   400 {"detail": "..."} for invalid date/time/parameters or unknown stops; 503 if DB unavailable.
   If found is false, show a clear "no itinerary found / 経路が見つかりません" state.
   Treat the planner panel as optional after Ask/Results/Map; it is static-timetable-only (no live disruptions).

Future endpoint `/api/reliability` is not available yet. Do not call it.

## Product goal

Judges evaluate social-issue contribution, open-data impact, technical completeness, and UI/UX quality. Make the interface make our depth **visible and trustworthy** in 30 seconds:

- This is **not** a generic chatbot page. It is an **auditable transit assistant + public benchmark + exploratory reliability monitor** for Aichi’s 32 GTFS-JP feeds.
- Show provenance and verification: tool calls, feed names, bilingual JA/EN, benchmark score, licence/attribution, and clearly-labeled exploratory anomaly stats.
- The map is the hero surface; the right-hand panel is the working surface (Ask, Results, Data). A journey planner tab using `/api/plan` is optional; prioritize a polished Ask + Results + Map experience first.
- Work on desktop and mobile (mobile: map top ~40vh, panel as scrollable sheet below or tabs).
- Make it look like a polished, modern civic-tech / transit product — not a bootstrap prototype or generic purple AI gradient.

## Required features / UX

### 1. Map (MapLibre GL JS + OSM raster tiles)
- Aichi center around `[136.95, 35.18]`, zoom ~8.4; navigation controls; full attribution.
- Load `/api/stops.geojson`; show all 5,790 stops with clustering (`cluster: true` on GeoJSON source) and zoom-expanded individual stops. Cluster circles show count; clicking a cluster zooms in; clicking a stop opens a styled popup with stop name (Japanese), stop_id, feed_key, and feed display name if available.
- Feed filter control (searchable select or chips) using `/api/feeds`; selecting a feed filters the map stops (`/api/stops.geojson?feed_key=...`) and shows selected feed metadata (name, org, licence link, RT badge, version/hash if present). “All feeds” restores full map. Keep request states/errors graceful.
- Map legend/status chip: number of stops shown, number of feeds, data-ready state.
- Handle resize/cleanup and loading errors (API 503) with an inline message.

### 2. Ask (chat)
- Chat conversation area with message bubbles, user/assistant roles, line breaks preserved, autoscroll; accessible live region.
- Bilingual composer with JA/EN UI switch; placeholder “質問を入力 / Ask about Aichi transit…”, send button, Cmd/Ctrl+Enter send, disabled/loading state with clear “考えています… / Thinking…” indicator and elapsed hint; prevent double submit.
- Suggested question chips/buttons (clicking fills/sends):
  - 「知多市のあいあいバスで朝倉駅前の停留所のstop_idは？」
  - 「みよし市さんさんバスの路線は？」
  - “How many stops does the feed みよし市さんさんバス contain?”
  - “What is the earliest departure from the feed あおい交通 on 2026-12-21?”
  (Use the exact questions; answers are handled by the agent.)
- For each assistant response, show small meta line: `turns` and tool calls as chips (e.g. `list_feeds ✓`, `search_stops ✓`; red/dim for `ok:false`). If `error` is present or request fails, show the error text in a styled alert without losing the previous messages. Show helpful inline note if 503 “API key not configured” (in local dev, say “Set OPENCODE_API_KEY in .env and restart the server”).
- Chat history persists in the page during the session; a small “Clear chat / 会話を消去” button is nice.

### 3. Results & trust panel
- Render live data from `/api/results`.
- Benchmark card: big clean numbers:
  - `overall.n`, `overall.accuracy` (format %), `overall.execution_success_rate` (%)
  - JA and EN breakdown with accuracy + execution success
  - category table/accordion with accuracy/exec success bars or compact rows
  - label clearly: “Benchmark v0 · clean combined run” and a one-line explanation: “answers computed by code from GTFS-JP; accuracy = correct / questions; execution success = answer completed with all tool calls succeeding.” 
  - If `benchmark` null: muted “Results not available yet”.
- Model A2 card (exploratory):
  - Badge “Exploratory / 探索的”
  - Delay baseline: observations, anomalies, rate %; per-feed mini bars/list using `by_feed` (show raw feed_key or map to feed name from `/api/feeds`).
  - Headway baseline: same.
  - One-line caveat: “Unvalidated robust z-score baseline (median/MAD per feed/stop/hour); not yet ground-truth validated.”
  - If null: muted message.
- Data coverage card: 33 feeds, 5,801 stops, 4 GTFS-RT feeds (Chita, Owariasahi, Tokoname, Nagoya SRT); explain static GTFS-JP + archived RT; links: “Attribution” links to `ATTRIBUTION.md`? (browser cannot render markdown file automatically; show a short licence notice + link text `ATTRIBUTION.md` with a tooltip or path). Do not add dead links if unsure; visible text attribution is mandatory.

### 4. Visual design direction
- Elegant transit/editorial feel: deep ink/navy (`#0b1f33`/`#0f172a`) for header/map chrome, warm off-white panels (`#f7f5ef` / `#fffdf8`), a primary accent such as Aichi-inspired indigo/teal (`#0f766e` or `#1d4ed8`) and a restrained amber/vermillion accent for highlights; ensure WCAG AA contrast (4.5:1 for body text).
- Typography: `'Inter', 'Noto Sans JP', system-ui, sans-serif` (CDN/system fallback is fine); tabular numbers for metrics; careful hierarchy; generous spacing; subtle shadows/borders, not heavy gradients.
- Cohesive iconography (inline SVG or minimal unicode); no emoji-cluttered UI.
- Layout: full-viewport map with a floating/overlay panel on desktop (e.g., 400–440px wide right/left side sheet, translucent cream with blur), and mobile bottom sheet/tabs; map must remain usable and not be hidden by the panel.
- Micro-interactions: tab transitions, loading skeletons, button feedback, cluster hover/pointer cursor; respect `prefers-reduced-motion`.
- Accessibility: semantic landmarks, buttons with labels, focus-visible outlines, `aria-live` for chat/results, contrast, keyboard operable tabs/forms.
- Keep DOM lightweight and performant; debounce any filtering; close popups and abort/ignore stale fetch results where relevant.

## Implementation notes

- Prefer a clean single `index.html` with inline CSS and JS (the backend serves `GET /` from `src/aichi_transit/app/static/index.html`). If you split assets, add a minimal `/static` mount in `server.py` and update the HTML paths; do not otherwise touch backend code.
- Current `index.html` is a basic MapLibre map + chat + results footer; you may reuse structural ideas but rebuild the UX/design fully.
- Use `Intl.NumberFormat` / percent formatting helpers; guard against `null` metrics/paths; never show `NaN` or `undefined`.
- Use relative API paths (`/api/...`) so it works behind any host.
- Test locally: run `uv run aichi-transit-demo` (or use FastAPI TestClient for static content/API smoke), open `http://127.0.0.1:8000/`, verify map stops load, feed filter works, results render, chat error state displays if key missing; if `OPENCODE_API_KEY` is configured in `.env` locally, do not print/read the secret; you may test one chat request only if the server is already configured.
- Verify with `uv run pytest tests/test_app.py -q` if you touched `server.py`; otherwise no backend tests should change. Do not run whole-repo format/lint.
- Final response: list files changed, summarize UX/design decisions, note any API limitation/placeholder (e.g., contact field), and confirm tested flows.

---

## Acceptance checklist

- [ ] Map renders 32-feed Aichi stops with clustering/popups and feed filtering.
- [ ] JA/EN switch works; suggested questions send correct payload.
- [ ] Chat handles loading, success with tool chips, `answer` + `error`, 503/502/network errors, empty-question guard.
- [ ] `/api/results` rendered dynamically for benchmark + exploratory A2, with JA/EN breakdown and null fallbacks.
- [ ] (Optional) `/api/plan` works with loading/error/no-itinerary states if a planner UI is included.
- [ ] Visible attribution/licences/OSM, contact placeholder, no fabricated data, no secrets, no backend contract changes.
- [ ] Responsive desktop + mobile, accessible, polished visual design.
- [ ] `uv run aichi-transit-demo` runs and the page works; frontend files are self-contained/static.
