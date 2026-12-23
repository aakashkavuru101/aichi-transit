"""MCP server exposing the Aichi GTFS-JP tools over stdio.

Run: uv run aichi-transit-mcp   (or uv run python -m aichi_transit.agent.mcp_server)
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from . import tools

SERVER_INSTRUCTIONS = (
    "Aichi Prefecture public transport (GTFS-JP) timetable tools. "
    "Call list_feeds first to find feed_key values. Japanese stop names are supported."
)

mcp = MCPServer(
    "aichi-transit",
    instructions=SERVER_INSTRUCTIONS,
)


@mcp.tool(name="list_feeds", description=tools.TOOL_DEFINITIONS[0]["description"])
def list_feeds() -> list[dict[str, Any]]:
    return tools.list_feeds()


@mcp.tool(name="search_stops", description=tools.TOOL_DEFINITIONS[1]["description"])
def search_stops(query: str, feed_key: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    return tools.search_stops(query=query, feed_key=feed_key, limit=limit)


@mcp.tool(name="list_routes", description=tools.TOOL_DEFINITIONS[2]["description"])
def list_routes(feed_key: str, query: str | None = None) -> list[dict[str, Any]]:
    return tools.list_routes(feed_key=feed_key, query=query)


@mcp.tool(name="departures_at_stop", description=tools.TOOL_DEFINITIONS[3]["description"])
def departures_at_stop(
    feed_key: str,
    stop_id: str,
    service_date: str | None = None,
    after_time: str = "00:00",
    limit: int = 10,
) -> dict[str, Any]:
    return tools.departures_at_stop(
        feed_key=feed_key,
        stop_id=stop_id,
        service_date=service_date,
        after_time=after_time,
        limit=limit,
    )


@mcp.tool(name="find_trips", description=tools.TOOL_DEFINITIONS[4]["description"])
def find_trips(
    feed_key: str,
    from_stop_id: str,
    to_stop_id: str,
    service_date: str | None = None,
    after_time: str = "00:00",
    limit: int = 10,
) -> dict[str, Any]:
    return tools.find_trips(
        feed_key=feed_key,
        from_stop_id=from_stop_id,
        to_stop_id=to_stop_id,
        service_date=service_date,
        after_time=after_time,
        limit=limit,
    )


@mcp.tool(name="trip_stops", description=tools.TOOL_DEFINITIONS[5]["description"])
def trip_stops(feed_key: str, trip_id: str) -> dict[str, Any]:
    return tools.trip_stops(feed_key=feed_key, trip_id=trip_id)


@mcp.tool(name="feed_diff", description=tools.TOOL_DEFINITIONS[6]["description"])
def feed_diff(feed_key: str, version_a: str, version_b: str) -> dict[str, Any]:
    return tools.feed_diff(feed_key=feed_key, version_a=version_a, version_b=version_b)


@mcp.tool(name="query_sql", description=tools.TOOL_DEFINITIONS[7]["description"])
def query_sql(sql: str) -> dict[str, Any]:
    return tools.query_sql(sql=sql)


@mcp.tool(name="plan_journey", description=tools.TOOL_DEFINITIONS[8]["description"])
def plan_journey(
    from_feed_key: str,
    from_stop_id: str,
    to_feed_key: str,
    to_stop_id: str,
    service_date: str,
    depart_after: str = "00:00",
    max_transfers: int = 2,
    max_walk_m: float = 400.0,
    max_results: int = 3,
) -> dict[str, Any]:
    return tools.plan_journey(
        from_feed_key=from_feed_key,
        from_stop_id=from_stop_id,
        to_feed_key=to_feed_key,
        to_stop_id=to_stop_id,
        service_date=service_date,
        depart_after=depart_after,
        max_transfers=max_transfers,
        max_walk_m=max_walk_m,
        max_results=max_results,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
