"""Typed views over the static GTFS-JP tables.

Base views stay text-typed (raw layer). These views add typed columns and a
service-date expansion so agent tools and benchmarks do not repeat string parsing.
GTFS times such as ``25:10:00`` are converted to seconds since service midnight.
"""

from __future__ import annotations

import duckdb

from .. import config

_TIME_PART = "TRY_CAST(split_part({col}, ':', {part}) AS BIGINT)"
_ARRIVAL_SEC = (
    f"{_TIME_PART.format(col='arrival_time', part=1)} * 3600 + "
    f"{_TIME_PART.format(col='arrival_time', part=2)} * 60 + "
    f"{_TIME_PART.format(col='arrival_time', part=3)}"
)
_DEPARTURE_SEC = _ARRIVAL_SEC.replace("arrival_time", "departure_time")


def _view_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = con.execute(
        "SELECT count(*) FROM duckdb_views() WHERE view_name = ? AND NOT internal",
        [name],
    ).fetchone()
    return bool(row and row[0])


def create_typed_views(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Create typed views from the ``*_current`` base views. Returns created names."""
    created: list[str] = []
    if _view_exists(con, "stops_current"):
        con.execute(
            """
            CREATE OR REPLACE VIEW stops_typed AS
            SELECT *,
                   TRY_CAST(stop_lat AS DOUBLE) AS lat,
                   TRY_CAST(stop_lon AS DOUBLE) AS lon
            FROM stops_current
            """
        )
        created.append("stops_typed")
    if _view_exists(con, "routes_current"):
        con.execute(
            """
            CREATE OR REPLACE VIEW routes_typed AS
            SELECT *, TRY_CAST(route_type AS INTEGER) AS route_type_id
            FROM routes_current
            """
        )
        created.append("routes_typed")
    if _view_exists(con, "stop_times_current"):
        con.execute(
            f"""
            CREATE OR REPLACE VIEW stop_times_typed AS
            SELECT *,
                   {_ARRIVAL_SEC} AS arrival_sec,
                   {_DEPARTURE_SEC} AS departure_sec
            FROM stop_times_current
            """
        )
        created.append("stop_times_typed")
    if _view_exists(con, "calendar_current"):
        con.execute(
            """
            CREATE OR REPLACE VIEW calendar_typed AS
            SELECT *,
                   TRY_CAST(monday AS INTEGER) AS monday_i,
                   TRY_CAST(tuesday AS INTEGER) AS tuesday_i,
                   TRY_CAST(wednesday AS INTEGER) AS wednesday_i,
                   TRY_CAST(thursday AS INTEGER) AS thursday_i,
                   TRY_CAST(friday AS INTEGER) AS friday_i,
                   TRY_CAST(saturday AS INTEGER) AS saturday_i,
                   TRY_CAST(sunday AS INTEGER) AS sunday_i,
                   CAST(strptime(start_date, '%Y%m%d') AS DATE) AS start_date_d,
                   CAST(strptime(end_date, '%Y%m%d') AS DATE) AS end_date_d
            FROM calendar_current
            """
        )
        created.append("calendar_typed")
    if _view_exists(con, "calendar_dates_current"):
        con.execute(
            """
            CREATE OR REPLACE VIEW calendar_dates_typed AS
            SELECT *,
                   CAST(strptime(date, '%Y%m%d') AS DATE) AS date_d,
                   TRY_CAST(exception_type AS INTEGER) AS exception_type_i
            FROM calendar_dates_current
            """
        )
        created.append("calendar_dates_typed")
    if _view_exists(con, "calendar_current") and _view_exists(con, "calendar_dates_current"):
        # Expand weekly service patterns to concrete dates and apply exceptions.
        con.execute(
            """
            CREATE OR REPLACE VIEW service_active_dates AS
            WITH days AS (
                SELECT feed_key, service_id, CAST(gs AS DATE) AS service_date,
                       monday_i, tuesday_i, wednesday_i, thursday_i,
                       friday_i, saturday_i, sunday_i
                FROM calendar_typed,
                     LATERAL generate_series(
                         start_date_d, end_date_d, INTERVAL 1 DAY
                     ) AS t(gs)
            ),
            base AS (
                SELECT feed_key, service_id, service_date
                FROM days
                WHERE (dayofweek(service_date) = 0 AND sunday_i = 1)
                   OR (dayofweek(service_date) = 1 AND monday_i = 1)
                   OR (dayofweek(service_date) = 2 AND tuesday_i = 1)
                   OR (dayofweek(service_date) = 3 AND wednesday_i = 1)
                   OR (dayofweek(service_date) = 4 AND thursday_i = 1)
                   OR (dayofweek(service_date) = 5 AND friday_i = 1)
                   OR (dayofweek(service_date) = 6 AND saturday_i = 1)
            ),
            removed AS (
                SELECT feed_key, service_id, date_d AS service_date
                FROM calendar_dates_typed WHERE exception_type_i = 2
            ),
            added AS (
                SELECT feed_key, service_id, date_d AS service_date
                FROM calendar_dates_typed WHERE exception_type_i = 1
            )
            SELECT feed_key, service_id, service_date FROM base
            EXCEPT
            SELECT feed_key, service_id, service_date FROM removed
            UNION
            SELECT feed_key, service_id, service_date FROM added
            """
        )
        created.append("service_active_dates")
    return created


if __name__ == "__main__":  # pragma: no cover
    conn = duckdb.connect(config.DB_PATH.as_posix())
    print(create_typed_views(conn))
    conn.close()
