"""xROAD / JARTIC open traffic count adapter (Layer A traffic volume data).

The data is published by MLIT (xROAD road data platform, database entry 233) and
served through the JARTIC open-traffic guidance site. Four WFS 2.0.0 layers are
documented:

- ``t_travospublic_measure_5m`` (permanent counters, vehicles per 5 minutes)
- ``t_travospublic_measure_1h`` (permanent counters, vehicles per hour)
- ``t_travospublic_measure_5m_img`` (CCTV counters, vehicles per 5 minutes)
- ``t_travospublic_measure_1h_img`` (CCTV counters, vehicles per hour)

Verified on 2026-12-27 from the official guidance site and specification PDFs:
- Endpoint: ``https://api.jartic-open-traffic.org/geoserver`` (WFS GetFeature).
- 5-minute values are published roughly 20 minutes after observation and are
  documented as retained for about one month; hourly values are documented as
  retained for about three months.
- Terms acceptance is required before use (JARTIC site terms and the 交通量API
  利用規約). No registration, user/password or API key is documented; the
  specification summary says ``認証方式 有`` but all request examples are
  unauthenticated. A read-only probe without credentials returned HTTP 200 on
  2026-12-27.
- Failure responses can arrive with HTTP 200 (error envelope without
  ``features`` or an empty FeatureCollection), so both HTTP status and payload
  structure are checked.

Access is gated on explicit terms acceptance via ``XROAD_TERMS_ACCEPTED``.
The adapter never ships default credentials and makes no requests unless the
caller has set that environment variable (or explicitly disables the gate for
offline tests).

# UNVERIFIED: No API key/header name is published. Optional bearer-token support
# (XROAD_API_TOKEN -> Authorization: Bearer) is a forward-compatible hook, not
# documented behaviour. Road type 1 (expressway) appears in the specification
# table but was not exercised in our probe (road type 3 was). CCTV property names
# follow the specification/third-party observations but were not probed live.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from .. import config

GUIDE_URL = "https://www.jartic-open-traffic.org/"
TERMS_URL = (
    "https://www.jartic-open-traffic.org/"
    "xROAD%E4%BA%A4%E9%80%9A%E9%87%8FAPI%E6%A9%9F%E8%83%BD%E5%88%A9%E7%94%A8%E8%A6%8F%E7%B4%84v3.pdf"
)
JARTIC_SITE_TERMS_URL = "https://www.jartic.or.jp/attention/terms/"
JARTIC_OPEN_DATA_TERMS_URL = "https://www.jartic.or.jp/d/opendata/riyou_kiyaku.pdf"
XROAD_PORTAL_URL = "https://www.xroad.mlit.go.jp/database/233/"

DEFAULT_API_BASE = "https://api.jartic-open-traffic.org/geoserver"
TERMS_ENV = "XROAD_TERMS_ACCEPTED"
TOKEN_ENV = "XROAD_API_TOKEN"
API_BASE_ENV = "XROAD_API_BASE"
PAUSE_ENV = "XROAD_REQUEST_PAUSE_SEC"
TIMEOUT_ENV = "XROAD_TIMEOUT_SEC"

LAYER_PERMANENT_5M = "t_travospublic_measure_5m"
LAYER_PERMANENT_1H = "t_travospublic_measure_1h"
LAYER_CCTV_5M = "t_travospublic_measure_5m_img"
LAYER_CCTV_1H = "t_travospublic_measure_1h_img"

# Short aliases used throughout the project -> WFS typeNames.
LAYERS: dict[str, str] = {
    "5m": LAYER_PERMANENT_5M,
    "1h": LAYER_PERMANENT_1H,
    "5m_img": LAYER_CCTV_5M,
    "1h_img": LAYER_CCTV_1H,
}
_UNITS: dict[str, str] = {
    "5m": "veh/5min",
    "1h": "veh/hour",
    "5m_img": "veh/5min",
    "1h_img": "veh/hour",
}
_LAYER_BY_TYPENAME = {v: k for k, v in LAYERS.items()}

# Tidy observation schema. ``observed_at`` is a naive timestamp in Japan Standard
# Time (UTC+9) exactly as published (観測年月日 + 時間帯 / 時間コード); no implicit
# timezone conversion is performed.
OBSERVATION_SCHEMA: dict[str, pl.DataType] = {
    "observed_at": pl.Datetime("us"),
    "site_id": pl.String,
    "direction": pl.String,
    "count": pl.Int64,
    "small_count": pl.Int64,
    "large_count": pl.Int64,
    "unknown_count": pl.Int64,
    "unit": pl.String,
    "layer": pl.String,
    "road_type": pl.String,
    "pref_code": pl.String,
    "regional_bureau_code": pl.Int64,
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "quality_ok": pl.Boolean,
    "quality_flags": pl.String,
}

BBox = tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat), EPSG:4326


class XroadAccessError(RuntimeError):
    """Raised when xROAD access (terms acceptance) has not been configured."""


class XroadResponseError(RuntimeError):
    """Raised for structurally invalid or silent HTTP-200 error responses."""


# ---------------------------------------------------------------------------
# Configuration / readiness
# ---------------------------------------------------------------------------


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on", "y"}


def api_base() -> str:
    return os.environ.get(API_BASE_ENV, DEFAULT_API_BASE)


def api_token() -> str | None:
    token = os.environ.get(TOKEN_ENV, "").strip()
    return token or None


def request_pause_sec() -> float:
    raw = os.environ.get(PAUSE_ENV)
    value = float(config.REQUEST_PAUSE_SEC) if raw is None else float(raw)
    return max(0.0, value)


def timeout_sec() -> float:
    raw = os.environ.get(TIMEOUT_ENV)
    return float(config.HTTP_TIMEOUT) if raw is None else float(raw)


def terms_accepted() -> bool:
    """Whether local configuration explicitly records terms acceptance."""
    return _truthy(os.environ.get(TERMS_ENV))


def xroad_credentials_present() -> bool:
    """True when xROAD use is explicitly enabled in the local environment.

    The official WFS examples require no API key or user/password; the mandatory
    gate is acceptance of the JARTIC site terms and the 交通量API利用規約. Set
    ``XROAD_TERMS_ACCEPTED=true`` after reading them. An optional
    ``XROAD_API_TOKEN`` is supported if JARTIC introduces authentication.
    """
    return terms_accepted()


def xroad_status() -> dict[str, Any]:
    """Readiness summary without exposing secrets."""
    accepted = terms_accepted()
    return {
        "ready": accepted,
        "terms_accepted": accepted,
        "api_token_configured": api_token() is not None,
        "api_base": api_base(),
        "missing": [] if accepted else [TERMS_ENV],
        "terms_url": TERMS_URL,
        "guide_url": GUIDE_URL,
        "portal_url": XROAD_PORTAL_URL,
    }


def require_xroad_access() -> None:
    """Raise a clear error if xROAD terms acceptance is not configured."""
    if xroad_credentials_present():
        return
    raise XroadAccessError(
        "xROAD/JARTIC access is not configured: set "
        f"{TERMS_ENV}=true after reading the terms at {TERMS_URL} and {GUIDE_URL}. "
        "No API key/user/password is documented (the WFS examples are unauthenticated), "
        f"but terms acceptance is required; optional {TOKEN_ENV} is supported if needed."
    )


# ---------------------------------------------------------------------------
# Request construction
# ---------------------------------------------------------------------------


def resolve_layer(layer: str) -> str:
    """Accept a short alias ('5m', '1h', '5m_img', '1h_img') or full WFS name."""
    if layer in LAYERS:
        return layer
    if layer in _LAYER_BY_TYPENAME:
        return _LAYER_BY_TYPENAME[layer]
    raise ValueError(f"unknown xROAD layer: {layer!r}; expected one of {sorted(LAYERS)}")


def time_code_from_datetime(dt: datetime, layer: str = "5m") -> int:
    """Format a datetime as the WFS ``時間コード`` (JST wall-clock, YYYYMMDDhhmm).

    Minutes are truncated to the nearest 5 minutes for 5-minute layers and to 00
    for hourly layers, matching the API specification.
    """
    key = resolve_layer(layer)
    if key in {"5m", "5m_img"}:
        minute = (dt.minute // 5) * 5
        return int(dt.strftime("%Y%m%d%H")) * 100 + minute
    return int(dt.strftime("%Y%m%d%H00"))


def iter_time_codes(
    start: datetime,
    end: datetime,
    layer: str = "5m",
    *,
    inclusive_end: bool = True,
) -> list[int]:
    """Aligned ``時間コード`` values between start and end (caller supplies JST)."""
    key = resolve_layer(layer)
    step = timedelta(minutes=5 if key in {"5m", "5m_img"} else 60)
    current = start.replace(second=0, microsecond=0)
    # Align start down to the layer grid so every request is valid.
    if key in {"5m", "5m_img"}:
        current = current.replace(minute=(current.minute // 5) * 5)
    else:
        current = current.replace(minute=0)
    if end < current:
        return []
    codes: list[int] = []
    while (current <= end) if inclusive_end else (current < end):
        codes.append(time_code_from_datetime(current, key))
        current += step
    return codes


def build_cql_filter(time_code: int, bbox: BBox, road_type: int = 3) -> str:
    """CQL filter for one time slot and bounding box (EPSG:4326 lon/lat)."""
    if road_type not in (1, 3):
        raise ValueError("road_type must be 1 (expressway) or 3 (national highway)")
    if len(bbox) != 4:
        raise ValueError("bbox must be (min_lon, min_lat, max_lon, max_lat)")
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("bbox must have min values smaller than max values")
    # UNVERIFIED: the specification shows both quoted and unquoted field names;
    # the unquoted form below matches the worked request examples and a live probe.
    return (
        f"道路種別={road_type} AND 時間コード={int(time_code)} AND "
        f"BBOX(ジオメトリ,{min_lon},{min_lat},{max_lon},{max_lat},'EPSG:4326')"
    )


def build_wfs_params(
    *,
    layer: str = "5m",
    time_code: int,
    bbox: BBox,
    road_type: int = 3,
    output_format: str = "application/json",
) -> dict[str, str]:
    """WFS 2.0.0 GetFeature parameters as documented by JARTIC/MLIT."""
    key = resolve_layer(layer)
    if output_format not in {"application/json", "csv"}:
        raise ValueError("output_format must be 'application/json' or 'csv'")
    return {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": LAYERS[key],
        "srsName": "EPSG:4326",
        "outputFormat": output_format,
        "exceptions": "application/json",
        "cql_filter": build_cql_filter(time_code, bbox, road_type),
    }


# ---------------------------------------------------------------------------
# Payload parsing / normalization
# ---------------------------------------------------------------------------

_KEY_SPACE = re.compile(r"\s+")
_TRAILING_PAREN = re.compile(r"(?:\([^()]*\))+$")


def _norm_key(key: Any) -> str:
    return _KEY_SPACE.sub("", str(key)).replace("（", "(").replace("）", ")")


def _strip_parens(key: str) -> str:
    return _TRAILING_PAREN.sub("", key)


class _Props:
    """Tolerant lookup over the Japanese property names in the API response."""

    def __init__(self, props: Mapping[str, Any]) -> None:
        self._exact = {_norm_key(k): v for k, v in props.items()}
        stripped: dict[str, Any] = {}
        for k, v in self._exact.items():
            stripped.setdefault(_strip_parens(k), v)
        self._stripped = stripped

    def _find(self, names: Sequence[str]) -> tuple[bool, Any]:
        for name in names:
            nk = _norm_key(name)
            if nk in self._exact:
                return True, self._exact[nk]
        for name in names:
            nk = _strip_parens(_norm_key(name))
            if nk in self._stripped:
                return True, self._stripped[nk]
        return False, None

    def get(self, *names: str) -> Any:
        found, value = self._find(names)
        return value if found else None

    def has(self, *names: str) -> bool:
        found, _ = self._find(names)
        return found


def _parse_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number) or not number.is_integer():
            return None
        return int(number)
    return None


def _parse_count(value: Any) -> int | None:
    parsed = _parse_int(value)
    if parsed is None or parsed < 0:
        return None
    return parsed


def _parse_flag(value: Any) -> bool:
    """Return True when a quality flag indicates abnormal/missing data."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip()
    if not text:
        return False
    try:
        return int(float(text)) != 0
    except ValueError:
        return text.lower() in {"true", "yes", "abnormal", "error"}


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_timestamp(props: _Props) -> datetime | None:
    raw_code = props.get("時間コード")
    parsed_code = None
    if raw_code is not None and not isinstance(raw_code, bool):
        if isinstance(raw_code, float):
            if raw_code.is_integer():
                raw_code = int(raw_code)
            else:
                raw_code = None
        if isinstance(raw_code, (int, str)):
            text = str(raw_code).strip()
            if len(text) == 12 and text.isdigit():
                parsed_code = text
    if parsed_code is None:
        ymd = _parse_int(props.get("観測年月日"))
        hhmm = _parse_int(props.get("時間帯"))
        if ymd is None or hhmm is None:
            return None
        if not (10000101 <= ymd <= 99991231) or not (0 <= hhmm <= 2359):
            return None
        parsed_code = f"{ymd:08d}{hhmm:04d}"
    try:
        return datetime.strptime(parsed_code, "%Y%m%d%H%M")
    except ValueError:
        return None


def _parse_geometry(feature: Mapping[str, Any]) -> tuple[float | None, float | None]:
    geometry = feature.get("geometry")
    if not isinstance(geometry, Mapping):
        return None, None
    coords = geometry.get("coordinates")
    try:
        # Documented shape is MultiPoint: [[lon, lat]]. Accept a single [lon, lat]
        # or MultiPoint with multiple positions (use the first position).
        if (
            isinstance(coords, Sequence)
            and not isinstance(coords, (str, bytes))
            and len(coords) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in coords)
        ):
            lon, lat = float(coords[0]), float(coords[1])
        else:
            lon, lat = float(coords[0][0]), float(coords[0][1])  # type: ignore[index]
    except (TypeError, IndexError, ValueError):
        return None, None
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return None, None
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        return None, None
    return lat, lon


def _infer_layer(feature: Mapping[str, Any], props: _Props) -> str:
    feature_id = feature.get("id")
    if isinstance(feature_id, str):
        prefix = feature_id.split(".", 1)[0]
        if prefix in _LAYER_BY_TYPENAME:
            return _LAYER_BY_TYPENAME[prefix]
        for type_name in sorted(_LAYER_BY_TYPENAME, key=len, reverse=True):
            if feature_id.startswith(type_name + "."):
                return _LAYER_BY_TYPENAME[type_name]
    flag = props.get("収集時間フラグ（5分間／1時間）")
    is_hourly = str(flag).strip() == "2"
    is_cctv = props.has(
        "上り・自動車交通量",
        "下り・自動車交通量",
        "カメラプリセット位置",
        "上り・5分欠測処理フラグ",
        "上り・小型大型判別不能交通量",
    )
    if is_hourly:
        return "1h_img" if is_cctv else "1h"
    return "5m_img" if is_cctv else "5m"


_DIRECTIONS: tuple[tuple[str, str], ...] = (("上り", "up"), ("下り", "down"))

_FAULT_KEYS: tuple[str, ...] = (
    "停電",
    "ループ異常",
    "超音波異常",
    "欠測",
)
_CCTV_FAULT_KEYS: tuple[str, ...] = (
    "カメラプリセット位置",
    "気象影響による映像不良",
    "照度不足",
    "突発事象（交通事故等）",
    "サーバの稼働",
    "カメラの映像受信",
    "映像のデコード処理",
    "デコード映像から映像解析機能への取込加工処理の失敗",
    "映像解析機能のフリーズ",
    "その他エラー",
)


def _direction_measurements(
    props: _Props, label: str, layer_key: str
) -> tuple[bool, int | None, int | None, tuple[int | None, int | None] | None, list[str]]:
    """Read one direction's volumes and healthy/abnormal flags.

    Returns ``(present, small, large, (unknown, count), abnormal_flags)``.
    """
    names_small = (f"{label}・小型交通量",)
    names_large = (f"{label}・大型交通量",)
    names_unknown = (
        f"{label}・車種判別不能交通量",
        f"{label}・小型大型判別不能交通量",
        f"{label}・小型大型判別不能交通量（集計値）",
    )
    names_total = (f"{label}・自動車交通量",)

    present = any(
        props.has(*names) for names in (names_small, names_large, names_unknown, names_total)
    )
    if not present:
        return False, None, None, None, []

    small = _parse_count(props.get(*names_small))
    large = _parse_count(props.get(*names_large))
    unknown = _parse_count(props.get(*names_unknown))
    auto_total = _parse_count(props.get(*names_total))

    if small is not None and large is not None:
        count = small + large + (unknown or 0)
    elif auto_total is not None:
        count = auto_total
    else:
        count = None

    abnormal: list[str] = []
    for fault in _FAULT_KEYS:
        raw = props.get(f"{label}・{fault}")
        if raw is not None and _parse_flag(raw):
            abnormal.append(f"{label}・{fault}={raw}")

    if layer_key.endswith("_img"):
        for fault in _CCTV_FAULT_KEYS:
            raw = props.get(f"{label}・{fault}", fault)
            if raw is not None and _parse_flag(raw):
                abnormal.append(f"{label}・{fault}={raw}")

    return True, small, large, (unknown, count), abnormal


def _row_quality(count: int | None, abnormal: Sequence[str]) -> tuple[bool, str]:
    flags = list(abnormal)
    if count is None and not flags:
        flags.append("missing")
    return (count is not None and not abnormal), ";".join(flags)


def normalize_xroad_payload(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    layer: str | None = None,
) -> pl.DataFrame:
    """Normalize a GeoJSON response (or raw feature list) into tidy observations.

    Output: one row per ``(site_id, direction, observed_at)`` with total ``count``
    (small + large + unknown-or-0; or the CCTV total when component counts are
    absent) and component columns. Units are documented per ``layer``:
    ``veh/5min`` for 5-minute layers and ``veh/hour`` for hourly layers.

    Malformed features (missing site code, bad timestamp, bad properties) are
    skipped; genuine missing measurements (欠測 flag / blank volumes) are kept
    with ``count=None`` and ``quality_ok=False``. Callers can filter on
    ``quality_ok`` and non-null ``count``.
    """
    explicit_layer: str | None = None
    if layer is not None:
        explicit_layer = resolve_layer(layer)

    if isinstance(payload, Mapping):
        features = payload.get("features")
        if features is None:
            code = payload.get("type")
            if code == "FeatureCollection":
                features = []
            else:
                msg = (
                    payload.get("errorMessage")
                    or payload.get("errorType")
                    or payload.get("message")
                    or str(payload)[:200]
                )
                raise XroadResponseError(f"xROAD API error response: {msg}")
        if not isinstance(features, Sequence) or isinstance(features, (str, bytes)):
            raise XroadResponseError("xROAD payload 'features' must be a list")
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        features = payload
    else:
        raise XroadResponseError("xROAD payload must be a GeoJSON mapping or feature list")

    rows: list[dict[str, Any]] = []
    for feature in features:
        if not isinstance(feature, Mapping):
            continue
        raw_props = feature.get("properties")
        if not isinstance(raw_props, Mapping):
            continue
        props = _Props(raw_props)

        site_raw = props.get("常時観測点コード")
        if site_raw is None:
            continue
        if isinstance(site_raw, float) and site_raw.is_integer():
            site_code = str(int(site_raw))
        else:
            site_code = str(site_raw).strip()
        if not site_code or site_code.lower() == "none":
            continue

        observed_at = _parse_timestamp(props)
        if observed_at is None:
            continue

        layer_key = explicit_layer or _infer_layer(feature, props)
        unit = _UNITS[layer_key]
        latitude, longitude = _parse_geometry(feature)
        pref_code = _str_or_none(props.get("開発建設部／都道府県コード"))
        road_type = _str_or_none(props.get("道路種別"))
        bureau = _parse_int(props.get("地方整備局等番号"))

        for label, direction in _DIRECTIONS:
            present, small, large, unknown_and_count, abnormal = _direction_measurements(
                props, label, layer_key
            )
            if not present or unknown_and_count is None:
                continue
            unknown, count = unknown_and_count
            quality_ok, quality_flags = _row_quality(count, abnormal)
            rows.append(
                {
                    "observed_at": observed_at,
                    "site_id": site_code,
                    "direction": direction,
                    "count": count,
                    "small_count": small,
                    "large_count": large,
                    "unknown_count": unknown,
                    "unit": unit,
                    "layer": layer_key,
                    "road_type": road_type,
                    "pref_code": pref_code,
                    "regional_bureau_code": bureau,
                    "latitude": latitude,
                    "longitude": longitude,
                    "quality_ok": quality_ok,
                    "quality_flags": quality_flags,
                }
            )

    if not rows:
        return pl.DataFrame(schema=OBSERVATION_SCHEMA)

    frame = pl.DataFrame(rows)
    frame = frame.select(
        [pl.col(name).cast(dtype).alias(name) for name, dtype in OBSERVATION_SCHEMA.items()]
    )
    return frame.sort(["observed_at", "site_id", "direction"])


def feature_count(payload: Mapping[str, Any]) -> int:
    """Number of GeoJSON features in a response (for logging/counters)."""
    features = payload.get("features")
    return len(features) if isinstance(features, Sequence) else 0


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def _validate_payload(payload: Any) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise XroadResponseError("xROAD response JSON is not an object")
    if "features" not in payload:
        msg = (
            payload.get("errorMessage")
            or payload.get("errorType")
            or payload.get("message")
            or str(payload)[:200]
        )
        raise XroadResponseError(f"xROAD API returned an error payload with HTTP 200: {msg}")
    if not isinstance(payload["features"], list):
        raise XroadResponseError("xROAD payload 'features' is not a list")
    return payload


def fetch_xroad_payload(
    *,
    time_code: int,
    bbox: BBox,
    layer: str = "5m",
    road_type: int = 3,
    client: httpx.Client | None = None,
    timeout: float | None = None,
    require_ready: bool = True,
) -> dict[str, Any]:
    """Fetch one time-slot GeoJSON payload from the JARTIC WFS endpoint.

    An injected ``client`` (e.g. ``httpx.MockTransport`` in tests) is reused and
    not closed. HTTP errors (404/500) surface as ``httpx.HTTPStatusError`` and
    timeouts as ``httpx.TimeoutException``. HTTP-200 error envelopes and
    non-JSON bodies surface as :class:`XroadResponseError`.
    """
    if require_ready:
        require_xroad_access()
    key = resolve_layer(layer)
    params = build_wfs_params(layer=key, time_code=int(time_code), bbox=bbox, road_type=road_type)

    own_client = client is None
    if client is None:
        client = httpx.Client(
            timeout=timeout if timeout is not None else timeout_sec(),
            headers={"User-Agent": config.USER_AGENT},
            follow_redirects=True,
        )
    try:
        headers: dict[str, str] = {"User-Agent": config.USER_AGENT}
        token = api_token()
        if token:
            # UNVERIFIED: no auth header is documented; optional hook only.
            headers["Authorization"] = f"Bearer {token}"
        response = client.get(api_base(), params=params, headers=headers or None)
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            snippet = response.text[:200].replace("\n", " ")
            raise XroadResponseError(
                f"xROAD API returned non-JSON response (HTTP {response.status_code}): {snippet!r}"
            ) from exc
    finally:
        if own_client:
            client.close()

    return dict(_validate_payload(payload))


def fetch_xroad_observations(
    *,
    time_code: int,
    bbox: BBox,
    layer: str = "5m",
    road_type: int = 3,
    client: httpx.Client | None = None,
    timeout: float | None = None,
    require_ready: bool = True,
) -> pl.DataFrame:
    """Fetch one time slot and return tidy observations (possibly empty)."""
    payload = fetch_xroad_payload(
        time_code=time_code,
        bbox=bbox,
        layer=layer,
        road_type=road_type,
        client=client,
        timeout=timeout,
        require_ready=require_ready,
    )
    return normalize_xroad_payload(payload, layer=layer)


def fetch_xroad_range(
    time_codes: Sequence[int],
    *,
    bbox: BBox,
    layer: str = "5m",
    road_type: int = 3,
    client: httpx.Client | None = None,
    pause_sec: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float | None = None,
    require_ready: bool = True,
) -> pl.DataFrame:
    """Backfill multiple time codes politely (sleeps between requests).

    Retention is short and published data can disappear (5-minute values about
    one month, hourly about three months per documentation), so callers should
    archive results themselves. Only one request is made per time code; keep
    windows small enough to stay under the API's ~6 MB response limit.
    """
    if require_ready:
        require_xroad_access()
    key = resolve_layer(layer)
    pause = request_pause_sec() if pause_sec is None else max(0.0, float(pause_sec))
    frames: list[pl.DataFrame] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(
            timeout=timeout if timeout is not None else timeout_sec(),
            headers={"User-Agent": config.USER_AGENT},
            follow_redirects=True,
        )
    try:
        for index, code in enumerate(time_codes):
            if index > 0 and pause > 0:
                sleep(pause)
            payload = fetch_xroad_payload(
                time_code=int(code),
                bbox=bbox,
                layer=key,
                road_type=road_type,
                client=client,
                timeout=timeout,
                require_ready=False,
            )
            frame = normalize_xroad_payload(payload, layer=key)
            if not frame.is_empty():
                frames.append(frame)
    finally:
        if own_client:
            client.close()

    if not frames:
        return pl.DataFrame(schema=OBSERVATION_SCHEMA)
    combined = pl.concat(frames, how="vertical")
    return combined.sort(["observed_at", "site_id", "direction"])


# ---------------------------------------------------------------------------
# Persistence helper
# ---------------------------------------------------------------------------


def save_xroad_observations(
    frame: pl.DataFrame,
    path: Path | str,
    *,
    synthetic: bool = False,
    write_csv: bool = False,
) -> Path:
    """Write tidy observations to an explicit path (never a default repo path).

    ``synthetic=True`` adds a boolean ``is_synthetic`` column (and labels a
    companion CSV) so synthetic test data cannot be mistaken for real xROAD
    observations. No network access is performed.
    """
    unknown = [c for c in ("observed_at", "site_id", "count") if c not in frame.columns]
    if unknown:
        raise ValueError(f"frame is missing required tidy columns: {unknown}")
    out = frame
    if synthetic:
        out = out.with_columns(pl.lit(True).alias("is_synthetic"))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(target)
    if write_csv:
        out.write_csv(target.with_suffix(".csv"))
    return target
