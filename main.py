import asyncio
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from typing import List, Optional, Tuple
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from risk_engine import (
    check_grid_coverage,
    get_corridor_cells,
    get_db_engine,
    get_radius_cells,
    get_terrain_at_point,
    predict_landslide_point,
)

load_dotenv()


class CorridorRequest(BaseModel):
    coordinates: Optional[List[Tuple[float, float]]] = Field(
        default=None, description="List of [lon, lat] pairs along the route"
    )
    center: Optional[Tuple[float, float]] = Field(
        default=None, description="Optional [lon, lat] center for 0-15 km radial query"
    )
    radius_km: float = Field(default=12.0, ge=0.5, le=20.0)
    min_slope: float = Field(default=0.0, ge=0.0, le=90.0)
    buffer_deg: float = Field(default=0.025, ge=0.0, le=1.0)
    max_cells: int = Field(default=60, ge=1, le=150)
    as_geojson: bool = Field(default=True, description="Return a GeoJSON FeatureCollection")


class RadiusRequest(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    radius_km: float = Field(default=12.0, ge=0.5, le=20.0)
    min_slope: float = Field(default=0.0, ge=0.0, le=90.0)
    max_cells: int = Field(default=60, ge=1, le=150)


def normalize_cell_risk(
    score: float | None, susceptibility: str | None, slope_mean: float | None
) -> tuple[str, float]:
    """Ensure every GeoJSON feature has a clear High/Moderate/Low level and 0-1 score."""
    if isinstance(score, (int, float)):
        s = max(0.0, min(1.0, float(score)))
        if s >= 0.65:
            return "High", round(s, 3)
        if s >= 0.35:
            return "Moderate", round(s, 3)
        return "Low", round(s, 3)

    if susceptibility:
        sus = str(susceptibility).strip().lower()
        if "high" in sus:
            return "High", 0.78
        if "mod" in sus or "med" in sus:
            return "Moderate", 0.50
        if "low" in sus:
            return "Low", 0.20

    slope = float(slope_mean) if isinstance(slope_mean, (int, float)) else 0.0
    if slope >= 28.0:
        return "High", 0.72
    if slope >= 14.0:
        return "Moderate", 0.48
    return "Low", 0.22


def compute_route_risk_tier(max_score: float | None, susceptibility_counts: dict) -> str:
    levels = {str(k).lower() for k in susceptibility_counts.keys()}
    if "high" in levels or (max_score is not None and max_score >= 0.65):
        return "HIGH"
    if "moderate" in levels or (max_score is not None and max_score >= 0.35):
        return "MODERATE"
    return "LOW"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.db_engine = get_db_engine()
    app.state.http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=15.0)
    )
    yield
    await app.state.http_client.aclose()
    app.state.db_engine.dispose()


app = FastAPI(title="Sankat Setu GIS Risk API", lifespan=lifespan)

allowed_origins_env = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "db_configured": bool(os.getenv("SUPABASE_DB_URL")),
        "edge_url_configured": bool(os.getenv("EDGE_FUNCTION_URL")),
        "anon_key_configured": bool(os.getenv("SUPABASE_ANON_KEY")),
    }


@app.get("/risk/point")
async def risk_point(
    lon: float = Query(..., ge=-180.0, le=180.0),
    lat: float = Query(..., ge=-90.0, le=90.0),
):
    try:
        terrain = await asyncio.to_thread(get_terrain_at_point, app.state.db_engine, lon, lat)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PostGIS terrain lookup failed: {exc}")

    ml_result = None
    for attempt in range(2):
        try:
            ml_result = await predict_landslide_point(app.state.http_client, lat=lat, lon=lon)
            break
        except httpx.TimeoutException as exc:
            if attempt == 1:
                raise HTTPException(
                    status_code=504,
                    detail=f"Edge function timed out ({type(exc).__name__})",
                )
            await asyncio.sleep(1.5)
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code,
                detail=f"Edge function error: {exc.response.text}",
            )
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Edge function unreachable ({type(exc).__name__}): {repr(exc)}",
            )

    pred = ml_result.get("prediction", {}) if ml_result else {}
    return {
        "lon": lon,
        "lat": lat,
        "terrain_grid": terrain,
        "hybrid_score": pred.get("hybrid_score"),
        "susceptibility": pred.get("susceptibility"),
        "prediction": pred.get("prediction"),
        "features": ml_result.get("features") if ml_result else None,
        "ml_raw": ml_result,
    }


@app.post("/risk/corridor")
async def risk_corridor(payload: CorridorRequest):
    if not payload.center and (not payload.coordinates or len(payload.coordinates) < 2):
        raise HTTPException(
            status_code=422,
            detail="Provide either 'center' ([lon, lat]) or 'coordinates' (at least 2 [lon, lat] pairs).",
        )

    try:
        if payload.center:
            center_lon, center_lat = float(payload.center[0]), float(payload.center[1])
            cells = await asyncio.to_thread(
                get_radius_cells,
                app.state.db_engine,
                center_lon,
                center_lat,
                payload.radius_km,
                payload.min_slope,
                payload.max_cells,
            )
        else:
            coords = payload.coordinates or []
            mid = coords[len(coords) // 2]
            center_lon, center_lat = float(mid[0]), float(mid[1])
            cells = await asyncio.to_thread(
                get_corridor_cells,
                app.state.db_engine,
                coords,
                payload.min_slope,
                payload.buffer_deg,
                payload.max_cells,
            )
        grid_covered = await asyncio.to_thread(
            check_grid_coverage,
            app.state.db_engine,
            center_lon,
            center_lat,
            payload.radius_km,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PostGIS corridor query failed: {exc}")

    selected = cells[: payload.max_cells]
    semaphore = asyncio.Semaphore(12)

    async def score_cell(cell: dict) -> dict:
        lon = float(cell["centroid_lon"]) if cell.get("centroid_lon") is not None else center_lon
        lat = float(cell["centroid_lat"]) if cell.get("centroid_lat") is not None else center_lat
        async with semaphore:
            try:
                ml_res = await predict_landslide_point(app.state.http_client, lat=lat, lon=lon)
                pred = ml_res.get("prediction", {})
                cell["scored_lon"] = lon
                cell["scored_lat"] = lat
                cell["hybrid_score"] = pred.get("hybrid_score")
                cell["susceptibility"] = pred.get("susceptibility")
                cell["features"] = ml_res.get("features")
            except Exception as exc:
                cell["ml_error"] = str(exc)

        risk_level, norm_score = normalize_cell_risk(
            cell.get("hybrid_score"),
            cell.get("susceptibility"),
            cell.get("slope_mean"),
        )
        cell["risk_level"] = risk_level
        cell["risk_score"] = norm_score
        if not cell.get("susceptibility"):
            cell["susceptibility"] = risk_level
        return cell

    scored = await asyncio.gather(*(score_cell(c) for c in selected))
    scored.sort(
        key=lambda c: c["risk_score"] if isinstance(c.get("risk_score"), (int, float)) else -1.0,
        reverse=True,
    )
    scores = [c["risk_score"] for c in scored if isinstance(c.get("risk_score"), (int, float))]
    max_score = max(scores, default=None)
    susceptibility_counts = dict(
        Counter(c.get("risk_level") for c in scored if c.get("risk_level"))
    )
    route_risk_tier = compute_route_risk_tier(max_score, susceptibility_counts)

    if payload.as_geojson:
        features = []
        for c in scored:
            raw_geom = c.get("geom_geojson")
            geom = json.loads(raw_geom) if isinstance(raw_geom, str) else raw_geom
            props = {k: v for k, v in c.items() if k != "geom_geojson"}
            features.append(
                {
                    "type": "Feature",
                    "geometry": geom,
                    "properties": props,
                }
            )
        return {
            "type": "FeatureCollection",
            "query_center": [center_lon, center_lat],
            "radius_km": payload.radius_km,
            "grid_covered": grid_covered,
            "summary": {
                "total_matching_cells": len(cells),
                "scored_cells_count": len(scored),
                "max_hybrid_score": max_score,
                "route_risk_tier": route_risk_tier,
                "susceptibility_summary": susceptibility_counts,
            },
            "features": features,
        }

    return {
        "total_matching_cells": len(cells),
        "scored_cells_count": len(scored),
        "max_hybrid_score": max_score,
        "route_risk_tier": route_risk_tier,
        "susceptibility_summary": susceptibility_counts,
        "grid_covered": grid_covered,
        "cells": scored,
    }


@app.post("/risk/radius")
async def risk_radius(payload: RadiusRequest):
    corridor_payload = CorridorRequest(
        center=(payload.lon, payload.lat),
        radius_km=payload.radius_km,
        min_slope=payload.min_slope,
        max_cells=payload.max_cells,
        as_geojson=True,
    )
    return await risk_corridor(corridor_payload)