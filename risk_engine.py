import os
from typing import List, Tuple
import httpx
from sqlalchemy import create_engine, text


def get_db_engine():
    db_url = os.getenv("SUPABASE_DB_URL")
    if not db_url:
        raise RuntimeError("SUPABASE_DB_URL is not set")
    return create_engine(db_url, pool_pre_ping=True, pool_size=5, max_overflow=10)


def get_terrain_at_point(engine, lon: float, lat: float) -> dict | None:
    sql = text("SELECT * FROM public.get_terrain_at_point(:lon, :lat);")
    with engine.connect() as conn:
        row = conn.execute(sql, {"lon": lon, "lat": lat}).mappings().first()
    return dict(row) if row else None


def check_grid_coverage(engine, lon: float, lat: float, radius_km: float = 12.0) -> bool:
    radius_deg = radius_km / 111.32
    sql = text("""
        SELECT EXISTS (
            SELECT 1
            FROM public.terrain_grid t
            WHERE extensions.st_dwithin(
                t.geom,
                extensions.st_setsrid(extensions.st_makepoint(:lon, :lat), 4326),
                :radius_deg
            )
        ) AS covered;
    """)
    with engine.connect() as conn:
        result = conn.execute(
            sql, {"lon": lon, "lat": lat, "radius_deg": radius_deg}
        ).scalar()
    return bool(result)


def get_radius_cells(
    engine,
    lon: float,
    lat: float,
    radius_km: float = 12.0,
    min_slope: float = 0.0,
    limit: int = 45,
) -> list[dict]:
    radius_deg = radius_km / 111.32
    sql = text("""
        SELECT
            t.cell_id,
            t.elev_mean,
            t.slope_mean,
            t.aspect_mean,
            extensions.st_x(extensions.st_centroid(t.geom)) AS centroid_lon,
            extensions.st_y(extensions.st_centroid(t.geom)) AS centroid_lat,
            extensions.st_asgeojson(t.geom) AS geom_geojson
        FROM public.terrain_grid t
        WHERE t.slope_mean >= :min_slope
          AND extensions.st_dwithin(
              t.geom,
              extensions.st_setsrid(extensions.st_makepoint(:lon, :lat), 4326),
              :radius_deg
          )
        ORDER BY extensions.st_distance(
            extensions.st_centroid(t.geom),
            extensions.st_setsrid(extensions.st_makepoint(:lon, :lat), 4326)
        ) ASC
        LIMIT :limit;
    """)
    with engine.connect() as conn:
        rows = conn.execute(
            sql,
            {
                "lon": lon,
                "lat": lat,
                "radius_deg": radius_deg,
                "min_slope": min_slope,
                "limit": limit,
            },
        ).mappings().all()
    return [dict(r) for r in rows]


def get_corridor_cells(
    engine,
    coords: List[Tuple[float, float]],
    min_slope: float = 0.0,
    buffer_deg: float = 0.025,
    limit: int = 45,
) -> list[dict]:
    if len(coords) == 1:
        return get_radius_cells(
            engine,
            lon=coords[0][0],
            lat=coords[0][1],
            radius_km=max(2.0, buffer_deg * 111.32),
            min_slope=min_slope,
            limit=limit,
        )

    wkt_points = ", ".join(f"{lon} {lat}" for lon, lat in coords)
    wkt_line = f"LINESTRING({wkt_points})"
    mid_lon, mid_lat = coords[len(coords) // 2]
    sql = text("""
        SELECT
            t.cell_id,
            t.elev_mean,
            t.slope_mean,
            t.aspect_mean,
            extensions.st_x(extensions.st_centroid(t.geom)) AS centroid_lon,
            extensions.st_y(extensions.st_centroid(t.geom)) AS centroid_lat,
            extensions.st_asgeojson(t.geom) AS geom_geojson
        FROM public.terrain_grid t
        WHERE t.slope_mean >= :min_slope
          AND extensions.st_dwithin(
              t.geom,
              extensions.st_geomfromtext(:wkt_line, 4326),
              :buffer_deg
          )
        ORDER BY extensions.st_distance(
            extensions.st_centroid(t.geom),
            extensions.st_setsrid(extensions.st_makepoint(:mid_lon, :mid_lat), 4326)
        ) ASC
        LIMIT :limit;
    """)
    with engine.connect() as conn:
        rows = conn.execute(
            sql,
            {
                "min_slope": min_slope,
                "wkt_line": wkt_line,
                "buffer_deg": buffer_deg,
                "mid_lon": mid_lon,
                "mid_lat": mid_lat,
                "limit": limit,
            },
        ).mappings().all()
    return [dict(r) for r in rows]


async def predict_landslide_point(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    edge_url = os.getenv("EDGE_FUNCTION_URL")
    api_key = os.getenv("SUPABASE_ANON_KEY", "")
    if not edge_url:
        raise RuntimeError("EDGE_FUNCTION_URL is not set")
    if not api_key:
        raise RuntimeError("SUPABASE_ANON_KEY is not set")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "apikey": api_key,
        "Content-Type": "application/json",
    }
    resp = await client.post(edge_url, json={"latitude": lat, "longitude": lon}, headers=headers)
    resp.raise_for_status()
    return resp.json()