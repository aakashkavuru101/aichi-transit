"""Offline tests for the xROAD traffic-count adapter.

All payloads below are SYNTHETIC and hand-written for schema/parsing tests.
They are modelled on the public WFS GeoJSON specification (2026-12-27 docs) but
are not captured live responses. Every HTTP call uses ``httpx.MockTransport``;
no test touches the network or the repository ``data/`` directory.
"""

from __future__ import annotations

from datetime import datetime

import httpx
import polars as pl
import pytest

from aichi_transit.collect import xroad
from aichi_transit.collect.xroad import (
    LAYERS,
    OBSERVATION_SCHEMA,
    XroadAccessError,
    XroadResponseError,
    build_cql_filter,
    build_wfs_params,
    fetch_xroad_observations,
    fetch_xroad_payload,
    fetch_xroad_range,
    iter_time_codes,
    normalize_xroad_payload,
    require_xroad_access,
    save_xroad_observations,
    time_code_from_datetime,
    xroad_credentials_present,
    xroad_status,
)

BBOX = (136.6, 34.8, 137.3, 35.4)
TIME_CODE = 202612270600


def _synthetic_feature(
    *,
    site: int | None = 5110175,
    time_code: int | None = 202612270600,
    ymd: int | None = 20261227,
    hhmm: int | None = 600,
    up_small: object = 12,
    up_large: object = 3,
    up_unknown: object = 1,
    down_small: object = 4,
    down_large: object = 0,
    down_unknown: object = None,
    up_flags: dict[str, str] | None = None,
    down_flags: dict[str, str] | None = None,
    feature_id: str = "t_travospublic_measure_5m.1.202612270600",
    pref: str = "23",
    coords: list[list[float]] | None = None,
) -> dict:
    props: dict[str, object] = {
        "地方整備局等番号": 85,
        "開発建設部／都道府県コード": pref,
        "常時観測点コード": site,
        "収集時間フラグ（5分間／1時間）": "1",
        "観測年月日": ymd,
        "時間帯": hhmm,
        "上り・小型交通量": up_small,
        "上り・大型交通量": up_large,
        "上り・車種判別不能交通量": up_unknown,
        "上り・停電": "0",
        "上り・ループ異常": "0",
        "上り・超音波異常": "0",
        "上り・欠測": "0",
        "下り・小型交通量": down_small,
        "下り・大型交通量": down_large,
        "下り・車種判別不能交通量": down_unknown,
        "下り・停電": "0",
        "下り・ループ異常": "0",
        "下り・超音波異常": "0",
        "下り・欠測": "0",
        "道路種別": "3",
        "時間コード": time_code,
    }
    if up_flags:
        props.update(up_flags)
    if down_flags:
        props.update(down_flags)
    return {
        "type": "Feature",
        "id": feature_id,
        "geometry": {
            "type": "MultiPoint",
            "coordinates": coords if coords is not None else [[137.2032416, 34.92391956]],
        },
        "geometry_name": "ジオメトリ",
        "properties": props,
    }


def _synthetic_5m_payload() -> dict:
    """SYNTHETIC FeatureCollection: 2 valid features, 1 partial, 3 malformed."""
    return {
        "type": "FeatureCollection",
        "features": [
            _synthetic_feature(),
            # Partial missing direction: down still measured, up flagged 欠測.
            _synthetic_feature(
                site=5110180,
                time_code=202612270605,
                hhmm=605,
                up_small="",
                up_large="",
                up_unknown="",
                up_flags={"上り・欠測": "1"},
                down_small=5,
                down_large=1,
                down_unknown=0,
                coords=[[136.7712316, 35.12246228]],
                feature_id="t_travospublic_measure_5m.2.202612270605",
            ),
            # Malformed: missing site code.
            _synthetic_feature(site=None, feature_id="t_travospublic_measure_5m.3"),
            # Malformed: invalid timestamp (fallback fields also invalid).
            _synthetic_feature(
                time_code=None,
                ymd=20261399,
                hhmm=9999,
                feature_id="t_travospublic_measure_5m.4",
            ),
            # Malformed: not a mapping feature.
            "not-a-feature",  # type: ignore[list-item]
            # Up keys dropped entirely, down present -> only one direction row.
            {
                "type": "Feature",
                "id": "t_travospublic_measure_5m.5.202612270610",
                "geometry": {"type": "Point", "coordinates": [137.0, 35.0]},
                "properties": {
                    "常時観測点コード": "5110250",
                    "観測年月日": 20261227,
                    "時間帯": 610,
                    "下り・小型交通量": 17,
                    "下り・大型交通量": 3,
                    "下り・車種判別不能交通量": None,
                    "下り・欠測": "0",
                    "道路種別": "3",
                },
            },
        ],
        "totalFeatures": 6,
        "numberMatched": 6,
        "numberReturned": 6,
        "timeStamp": "2026-12-27T06:50:00.000Z",
    }


def _synthetic_1h_payload() -> dict:
    feature = _synthetic_feature(
        site=5112320,
        time_code=202612270600,
        ymd=20261227,
        hhmm=600,
        up_small=225,
        up_large=28,
        up_unknown=0,
        down_small=369,
        down_large=67,
        down_unknown=0,
        feature_id="t_travospublic_measure_1h.18935224",
    )
    feature["properties"]["収集時間フラグ（5分間／1時間）"] = "2"
    return {"type": "FeatureCollection", "features": [feature]}


def _synthetic_cctv_5m_payload() -> dict:
    props = {
        "地方整備局等番号": 85,
        "開発建設部／都道府県コード": "23",
        "常時観測点コード": 5199999,
        "収集時間フラグ（5分間／1時間）": "1",
        "観測年月日": 20261227,
        "時間帯": 600,
        # Parenthetical (集計値) keys as documented for the CCTV layer.
        "上り・自動車交通量（集計値）": 20,
        "上り・小型交通量（集計値）": "",
        "上り・大型交通量（集計値）": "",
        "上り・小型大型判別不能交通量（集計値）": None,
        "下り・自動車交通量（集計値）": 11,
        "下り・小型交通量（集計値）": 8,
        "下り・大型交通量（集計値）": 2,
        "下り・小型大型判別不能交通量": 1,
        "カメラプリセット位置": "0",
        "気象影響による映像不良": "",
        "照度不足": "0",
        "突発事象（交通事故等）": "0",
        "サーバの稼働": "0",
        "カメラの映像受信": "0",
        "映像のデコード処理": "0",
        "その他エラー": "0",
        "道路種別": "3",
        "時間コード": 202612270600,
    }
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "t_travospublic_measure_5m_img.77.202612270600",
                "geometry": {"type": "MultiPoint", "coordinates": [[136.85, 35.05]]},
                "properties": props,
            },
            {
                "type": "Feature",
                "id": "t_travospublic_measure_5m_img.78.202612270600",
                "geometry": {"type": "MultiPoint", "coordinates": [[136.86, 35.06]]},
                "properties": {
                    **props,
                    "常時観測点コード": 5199998,
                    "照度不足": "1",
                },
            },
        ],
    }


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def test_normalize_synthetic_5m_payload_schema_and_values():
    frame = normalize_xroad_payload(_synthetic_5m_payload(), layer="5m")
    assert list(frame.columns) == list(OBSERVATION_SCHEMA)
    assert frame.schema["observed_at"] == pl.Datetime("us")
    assert frame.schema["site_id"] == pl.String
    assert frame.schema["count"] == pl.Int64
    assert frame.schema["quality_ok"] == pl.Boolean

    # 2 valid directions from feature 1, 2 from feature 2, 1 direction from feature 5.
    assert frame.height == 5
    assert frame["direction"].to_list().count("up") == 2
    assert frame["direction"].to_list().count("down") == 3
    assert set(frame["site_id"].to_list()) == {"5110175", "5110180", "5110250"}
    assert frame["unit"].unique().to_list() == ["veh/5min"]
    assert frame["layer"].unique().to_list() == ["5m"]

    first = frame.filter(
        (pl.col("site_id") == "5110175") & (pl.col("direction") == "up")
    ).to_dicts()[0]
    assert first["observed_at"] == datetime(2026, 12, 27, 6, 0)
    # unknown_count null is treated as 0 in total.
    assert (first["small_count"], first["large_count"], first["unknown_count"]) == (12, 3, 1)
    assert first["count"] == 16
    assert first["quality_ok"] is True
    assert first["quality_flags"] == ""
    assert first["pref_code"] == "23"
    assert first["regional_bureau_code"] == 85
    assert first["latitude"] == pytest.approx(34.92391956)
    assert first["longitude"] == pytest.approx(137.2032416)

    down_first = frame.filter(
        (pl.col("site_id") == "5110175") & (pl.col("direction") == "down")
    ).to_dicts()[0]
    assert down_first["count"] == 4  # 4 + 0 + (null -> 0)
    assert down_first["unknown_count"] is None


def test_normalize_synthetic_partial_missing_direction_and_malformed_skips():
    frame = normalize_xroad_payload(_synthetic_5m_payload(), layer="5m")
    missing = frame.filter(
        (pl.col("site_id") == "5110180") & (pl.col("direction") == "up")
    ).to_dicts()[0]
    assert missing["observed_at"] == datetime(2026, 12, 27, 6, 5)
    assert missing["count"] is None
    assert missing["quality_ok"] is False
    assert "欠測" in missing["quality_flags"]

    down_ok = frame.filter(
        (pl.col("site_id") == "5110180") & (pl.col("direction") == "down")
    ).to_dicts()[0]
    assert down_ok["count"] == 6
    assert down_ok["quality_ok"] is True

    # Feature 5 used a Point geometry and string site code; only down present.
    partial = frame.filter(pl.col("site_id") == "5110250")
    assert partial.height == 1
    assert partial["direction"].to_list() == ["down"]
    assert partial["count"].to_list() == [20]
    assert partial["latitude"].to_list() == [35.0]
    assert partial["longitude"].to_list() == [137.0]
    # Malformed features (missing site / bad time / non-mapping) never appear.
    assert frame.filter(pl.col("site_id").is_null()).is_empty()


def test_normalize_infers_layer_and_units_for_1h_and_cctv():
    hourly = normalize_xroad_payload(_synthetic_1h_payload())
    assert hourly.height == 2
    assert hourly["layer"].unique().to_list() == ["1h"]
    assert hourly["unit"].unique().to_list() == ["veh/hour"]
    assert hourly["observed_at"].unique().to_list() == [datetime(2026, 12, 27, 6, 0)]
    assert hourly.filter(pl.col("direction") == "up")["count"].to_list() == [253]

    cctv = normalize_xroad_payload(_synthetic_cctv_5m_payload())
    assert cctv.height == 4
    assert cctv["layer"].unique().to_list() == ["5m_img"]
    assert cctv["unit"].unique().to_list() == ["veh/5min"]
    up = cctv.filter((pl.col("site_id") == "5199999") & (pl.col("direction") == "up")).to_dicts()[0]
    # Small/large blank -> falls back to documented auto total.
    assert up["count"] == 20
    assert up["small_count"] is None
    assert up["large_count"] is None
    assert up["quality_ok"] is True
    down = cctv.filter(
        (pl.col("site_id") == "5199999") & (pl.col("direction") == "down")
    ).to_dicts()[0]
    assert (down["small_count"], down["large_count"], down["unknown_count"]) == (8, 2, 1)
    assert down["count"] == 11

    flagged = cctv.filter(pl.col("site_id") == "5199998")
    assert flagged["quality_ok"].to_list() == [False, False]
    assert all("照度不足=1" in flag for flag in flagged["quality_flags"].to_list())


def test_normalize_empty_feature_collection_returns_typed_empty_frame():
    empty = normalize_xroad_payload({"type": "FeatureCollection", "features": []}, layer="5m")
    assert empty.is_empty()
    assert empty.schema == OBSERVATION_SCHEMA
    empty2 = normalize_xroad_payload([])
    assert empty2.is_empty()
    assert empty2.schema == OBSERVATION_SCHEMA


@pytest.mark.parametrize(
    "payload",
    [
        {"errorMessage": "Response payload size exceeded", "errorType": "TooLarge"},
        {"errorType": "Runtime.OutOfMemory"},
        {"message": "Missing required request parameters: [typeNames]"},
        {"oops": "no features key"},
    ],
)
def test_normalize_error_envelopes_raise(payload):
    with pytest.raises(XroadResponseError, match="error"):
        normalize_xroad_payload(payload)


def test_feature_fallback_timestamp_and_bad_values_are_tolerated():
    # No 時間コード -> falls back to 観測年月日 + 時間帯; non-numeric counts become null.
    feature = _synthetic_feature(time_code=None, up_small="bad", up_large=2, up_unknown=None)
    frame = normalize_xroad_payload({"type": "FeatureCollection", "features": [feature]})
    up = frame.filter(pl.col("direction") == "up").to_dicts()[0]
    assert up["observed_at"] == datetime(2026, 12, 27, 6, 0)
    assert up["count"] is None
    assert up["quality_ok"] is False
    assert up["quality_flags"] == "missing"


# ---------------------------------------------------------------------------
# Request construction / readiness
# ---------------------------------------------------------------------------


def test_time_helpers_and_wfs_params():
    assert time_code_from_datetime(datetime(2026, 12, 27, 6, 7, 30), "5m") == 202612270605
    assert time_code_from_datetime(datetime(2026, 12, 27, 6, 7, 30), "1h") == 202612270600
    codes = iter_time_codes(datetime(2026, 12, 27, 6, 0), datetime(2026, 12, 27, 6, 10), "5m")
    assert codes == [202612270600, 202612270605, 202612270610]
    assert iter_time_codes(datetime(2026, 12, 27, 6, 0), datetime(2026, 12, 27, 6, 0), "1h") == [
        202612270600
    ]

    params = build_wfs_params(layer="5m", time_code=TIME_CODE, bbox=BBOX)
    assert params["service"] == "WFS"
    assert params["version"] == "2.0.0"
    assert params["request"] == "GetFeature"
    assert params["typeNames"] == LAYERS["5m"]
    assert params["srsName"] == "EPSG:4326"
    assert params["outputFormat"] == "application/json"
    assert params["exceptions"] == "application/json"
    cql = params["cql_filter"]
    assert "道路種別=3" in cql and f"時間コード={TIME_CODE}" in cql
    assert "BBOX(ジオメトリ,136.6,34.8,137.3,35.4,'EPSG:4326')" in cql

    # Full WFS layer name is accepted as alias.
    assert (
        build_wfs_params(layer="t_travospublic_measure_1h_img", time_code=TIME_CODE, bbox=BBOX)[
            "typeNames"
        ]
        == LAYERS["1h_img"]
    )
    with pytest.raises(ValueError, match="unknown xROAD layer"):
        build_wfs_params(layer="nope", time_code=TIME_CODE, bbox=BBOX)
    with pytest.raises(ValueError, match="road_type"):
        build_cql_filter(TIME_CODE, BBOX, road_type=2)
    with pytest.raises(ValueError, match="bbox"):
        build_cql_filter(TIME_CODE, (137.0, 35.0, 136.0, 34.0))


def test_missing_credentials_are_reported_and_block_requests(monkeypatch):
    monkeypatch.delenv("XROAD_TERMS_ACCEPTED", raising=False)
    monkeypatch.delenv("XROAD_API_TOKEN", raising=False)
    assert xroad_credentials_present() is False
    status = xroad_status()
    assert status["ready"] is False
    assert status["missing"] == ["XROAD_TERMS_ACCEPTED"]
    with pytest.raises(XroadAccessError, match="not configured"):
        require_xroad_access()

    called = False

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        nonlocal called
        called = True
        return httpx.Response(200, json={"features": []})

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(XroadAccessError, match="XROAD_TERMS_ACCEPTED"),
    ):
        fetch_xroad_observations(time_code=TIME_CODE, bbox=BBOX, client=client)
    assert called is False

    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    assert xroad_credentials_present() is True
    assert xroad_status()["missing"] == []
    require_xroad_access()  # does not raise


# ---------------------------------------------------------------------------
# Fetching with MockTransport
# ---------------------------------------------------------------------------


def _offline_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _clear_xroad_env(monkeypatch):
    for name in (
        "XROAD_TERMS_ACCEPTED",
        "XROAD_API_TOKEN",
        "XROAD_API_BASE",
        "XROAD_REQUEST_PAUSE_SEC",
        "XROAD_TIMEOUT_SEC",
    ):
        monkeypatch.delenv(name, raising=False)


def test_fetch_xroad_observations_with_mock_transport(monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_synthetic_5m_payload())

    with _offline_client(handler) as client:
        frame = fetch_xroad_observations(time_code=TIME_CODE, bbox=BBOX, layer="5m", client=client)
    assert frame.height == 5
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "GET"
    assert request.url.host == "api.jartic-open-traffic.org"
    assert request.url.path == "/geoserver"
    assert request.url.params["typeNames"] == LAYERS["5m"]
    assert request.url.params["request"] == "GetFeature"
    assert request.url.params["outputFormat"] == "application/json"
    assert str(TIME_CODE) in request.url.params["cql_filter"]
    assert "authorization" not in request.headers
    assert (
        request.headers["user-agent"]
        == "aichi-transit/0.1 (+open-source research; contact via GitHub)"
    )


def test_fetch_optional_bearer_token_header(monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    monkeypatch.setenv("XROAD_API_TOKEN", "dummy-not-a-secret")
    auth_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_headers.append(request.headers.get("authorization"))
        return httpx.Response(200, json=_synthetic_1h_payload())

    with _offline_client(handler) as client:
        fetch_xroad_payload(time_code=TIME_CODE, bbox=BBOX, layer="1h", client=client)
    assert auth_headers == ["Bearer dummy-not-a-secret"]


@pytest.mark.parametrize("status", [404, 500, 503])
def test_fetch_http_errors_are_surfaced(monkeypatch, status):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="upstream error")

    with _offline_client(handler) as client, pytest.raises(httpx.HTTPStatusError) as excinfo:
        fetch_xroad_observations(time_code=TIME_CODE, bbox=BBOX, client=client)
    assert excinfo.value.response.status_code == status


def test_fetch_timeouts_are_surfaced(monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    with _offline_client(handler) as client, pytest.raises(httpx.TimeoutException):
        fetch_xroad_observations(time_code=TIME_CODE, bbox=BBOX, client=client)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "errorMessage": "Response payload size exceeded maximum allowed payload size",
            "errorType": "x",
        },
        {"errorType": "Runtime.OutOfMemory", "errorMessage": "signal: kill"},
    ],
)
def test_fetch_http_200_error_envelopes_raise(monkeypatch, payload):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _offline_client(handler) as client, pytest.raises(XroadResponseError, match="HTTP 200"):
        fetch_xroad_payload(time_code=TIME_CODE, bbox=BBOX, client=client)


def test_fetch_non_json_response_raises(monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>maintenance</html>")

    with _offline_client(handler) as client, pytest.raises(XroadResponseError, match="non-JSON"):
        fetch_xroad_payload(time_code=TIME_CODE, bbox=BBOX, client=client)


def test_fetch_range_is_polite_and_combines(monkeypatch):
    monkeypatch.setenv("XROAD_TERMS_ACCEPTED", "true")
    requested_codes: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cql = request.url.params["cql_filter"]
        requested_codes.append(cql.split("時間コード=")[1].split(" ")[0])
        return httpx.Response(200, json=_synthetic_5m_payload())

    codes = [202612270600, 202612270605, 202612270610]
    with _offline_client(handler) as client:
        frame = fetch_xroad_range(
            codes,
            bbox=BBOX,
            client=client,
            pause_sec=0.75,
            sleep=sleeps.append,
        )
    assert requested_codes == [str(c) for c in codes]
    assert sleeps == [0.75, 0.75]
    assert frame.height == 15  # 3 synthetic payloads x 5 tidy rows (test data only)
    assert frame["observed_at"].is_sorted()
    assert fetch_xroad_range([], bbox=BBOX, pause_sec=0).schema == OBSERVATION_SCHEMA


def test_feature_count_helper():
    assert xroad.feature_count(_synthetic_5m_payload()) == 6
    assert xroad.feature_count({"features": []}) == 0


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------


def test_save_xroad_observations_tmp_path_and_synthetic_label(tmp_path):
    frame = normalize_xroad_payload(_synthetic_5m_payload(), layer="5m")
    out = save_xroad_observations(
        frame, tmp_path / "nested" / "xroad_synthetic.parquet", synthetic=True, write_csv=True
    )
    assert out.exists()
    assert (tmp_path / "nested" / "xroad_synthetic.csv").exists()
    back = pl.read_parquet(out)
    assert back.height == frame.height
    assert back["is_synthetic"].to_list() == [True] * frame.height
    assert back["site_id"].dtype == pl.String

    with pytest.raises(ValueError, match="required tidy columns"):
        save_xroad_observations(pl.DataFrame({"site_id": ["x"]}), tmp_path / "bad.parquet")
