import os
from typing import List, Tuple
import httpx
from sqlalchemy import create_engine, text


def get_db_engine():
    db_url = os.getenv("SUPABASE_DB_URL")
    if not db_url:
        raise RuntimeError("SUPABASE_DB_URL is not set")
    return create_engine(db_url, pool_pre_ping=True)


def get_terrain_at_point(engine, lon: float, lat: float) -> dict | None:
    sql = text("SELECT * FROM public.get_terrain_at_point(:lon, :lat);")
    with engine.connect() as conn:
        row = conn.execute(sql, {"lon": lon, "lat": lat}).mappings().first()
    return dict(row) if row else None


def get_corridor_cells(
    engine,
    coords: List[Tuple[float, float]],
    min_slope: float = 15.0,
    buffer_deg: float = 0.02,
) -> list[dict]:
    wkt_points = ", ".join(f"{lon} {lat}" for lon, lat in coords)
    wkt_line = f"LINESTRING({wkt_points})"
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
          AND extensions.st_intersects(
              t.geom,
              extensions.st_buffer(
                  extensions.st_geomfromtext(:wkt_line, 4326),
                  :buffer_deg
              )
          );
    """)
    with engine.connect() as conn:
        rows = conn.execute(
            sql,
            {"min_slope": min_slope, "wkt_line": wkt_line, "buffer_deg": buffer_deg},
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