"""Project-wide settings. Override with environment variables, e.g. AICHI_DATA_DIR."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load project-root .env without overriding variables already exported by the shell.
load_dotenv(override=False)

# GTFS Data Repository (AIGID, with the Japan Bus Information Association).
# API is labelled beta: https://docs.gtfs-data.jp/api.v2.html
REPO_API_BASE = os.environ.get("AICHI_REPO_API", "https://api.gtfs-data.jp/v2")

# Prefecture code. Aichi = 23. Kept as a parameter so others can reuse the tool.
DEFAULT_PREF = int(os.environ.get("AICHI_PREF", "23"))

DATA_DIR = Path(os.environ.get("AICHI_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"  # downloaded zips, never modified
PARQUET_DIR = DATA_DIR / "parquet"  # normalised tables, partitioned by feed
DB_PATH = DATA_DIR / "aichi.duckdb"

# GTFS-RT archive: raw gzip-compressed protobuf snapshots, then typed Parquet.
RT_DIR = DATA_DIR / "raw_rt"
RT_PARQUET_DIR = DATA_DIR / "parquet_rt"
RT_DB_PATH = DATA_DIR / "aichi_rt.duckdb"
DEFAULT_RT_INTERVAL_SEC = float(os.environ.get("AICHI_RT_INTERVAL_SEC", "30"))
# Match archive loop timing to the feed's advertised interval when it is faster
# than the default (e.g. Owariasahi advertises 20 s).
RT_MIN_INTERVAL_SEC = 20.0

USER_AGENT = "aichi-transit/0.1 (+open-source research; contact via GitHub)"
HTTP_TIMEOUT = 60.0
# Be polite to a free public API.
REQUEST_PAUSE_SEC = 1.0
# Retry transient DNS/network failures (e.g. cron waking before Wi-Fi is ready).
REPO_FETCH_RETRIES = int(os.environ.get("AICHI_REPO_FETCH_RETRIES", "6"))
REPO_FETCH_BACKOFF_SEC = float(os.environ.get("AICHI_REPO_FETCH_BACKOFF_SEC", "10"))

# LLM agent: OpenCode Go subscription (DeepSeek V4.1 Flash 1214) over its
# OpenAI-compatible Chat Completions endpoint.
# Docs: https://opencode.ai/docs/console/go and /docs/console/harnesses
OPENCODE_GO_BASE_URL = os.environ.get(
    "OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
)
# Model id from https://opencode.ai/inference/go/v1/models.
OPENCODE_GO_MODEL = os.environ.get("AICHI_OPENCODE_MODEL", "deepseek-v4.1-flash")
LLM_MAX_TOKENS = int(os.environ.get("AICHI_LLM_MAX_TOKENS", "2048"))
# Client-side rate limiting: minimum seconds between outbound requests.
LLM_REQUEST_INTERVAL_SEC = float(os.environ.get("AICHI_LLM_REQUEST_INTERVAL_SEC", "1.0"))
LLM_MAX_RETRIES = int(os.environ.get("AICHI_LLM_MAX_RETRIES", "3"))
LLM_BACKOFF_BASE_SEC = float(os.environ.get("AICHI_LLM_BACKOFF_BASE_SEC", "2.0"))
LLM_TIMEOUT_SEC = float(os.environ.get("AICHI_LLM_TIMEOUT_SEC", "180"))
AGENT_MAX_TURNS = int(os.environ.get("AICHI_AGENT_MAX_TURNS", "8"))
