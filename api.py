"""
FastAPI backend + static frontend.

  uvicorn api:app --reload        then open  http://127.0.0.1:8000

Optional posters: get a free TMDB API key (v3) and run
  export TMDB_API_KEY=your_key_here
before starting the server.
"""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from engine import Engine

BASE = Path(__file__).parent
engine = Engine(BASE, tmdb_key=os.environ.get("TMDB_API_KEY"))

app = FastAPI(title="CineMatch")
app.mount("/static", StaticFiles(directory=BASE / "frontend"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "frontend" / "index.html")


@app.get("/api/meta")
def meta():
    return {"users": [int(engine.user_ids[0]), int(engine.user_ids[-1])],
            "posters": engine.has_posters}


@app.get("/api/user/{uid}")
def user(uid: int):
    page = engine.user_page(uid)
    if page is None:
        raise HTTPException(status_code=404, detail="Unknown user id")
    return page


@app.get("/api/trending")
def trending():
    return {"rows": [{"title": "Popular right now", "items": engine.trending(30)}]}


@app.get("/api/search")
def search(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=50)):
    return engine.search(q, limit)


@app.get("/api/similar")
def similar(ids: str = Query(...), n: int = Query(20, ge=1, le=60)):
    try:
        id_list = [int(x) for x in ids.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="ids must be comma-separated integers")
    return engine.similar(id_list, n)


@app.get("/api/poster/{mid}")
def poster(mid: int):
    return {"url": engine.poster(mid)}
