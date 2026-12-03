"""Recommendation engine used by api.py. Pure Python: no web framework in here."""
import json
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import numpy as np

IMG_BASE = "https://image.tmdb.org/t/p/w342"
_ARTICLE = re.compile(r"^(.*), (The|A|An)$")


def parse_title(raw):
    """'Godfather, The (1972)' -> ('The Godfather', 1972)"""
    m = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", raw)
    name, year = (m.group(1), int(m.group(2))) if m else (raw, None)
    name = re.sub(r"\s*\(.*?\)", "", name).strip()  # drop "(a.k.a. ...)" parts
    a = _ARTICLE.match(name)
    if a:
        name = f"{a.group(2)} {a.group(1)}"
    return name, year


class Engine:
    def __init__(self, base, artifacts="artifacts.joblib", tmdb_key=None):
        base = Path(base)
        A = joblib.load(base / artifacts)
        if "seen" not in A:
            raise RuntimeError("artifacts.joblib is from an older run. "
                               "Re-run:  python recsys.py --data archive/")
        self.user_ids = A["user_ids"]
        self.top = A["top_recs"]
        self.emb = A["item_emb"]
        self.titles = A["titles"]
        self.genres = A["genres"]
        self.history = A["liked_history"]
        self.index = A["movie_index"]                       # movie_id -> row in emb
        self.seen = A["seen"].tocsr()                       # users x movies
        self.movie_ids = np.array(sorted(self.index, key=self.index.get))
        self.popular = [A["title_to_id"][t] for t in A["popular_titles"]]
        self._names = {m: parse_title(t) for m, t in self.titles.items()}
        self._lower = [(m, self._names[m][0].lower()) for m in self.popular]

        self.tmdb_key = tmdb_key
        self.has_posters = bool(tmdb_key)
        self._lock = threading.Lock()
        self._cache_file = base / "poster_cache.json"
        self._poster = {}
        if self._cache_file.exists():
            try:
                self._poster = json.loads(self._cache_file.read_text())
            except ValueError:
                self._poster = {}

    # ---- cards -----------------------------------------------------------
    def card(self, mid, **extra):
        mid = int(mid)
        name, year = self._names[mid]
        return {"id": mid, "name": name, "year": year,
                "genres": self.genres[mid].split("|"), **extra}

    # ---- similarity ------------------------------------------------------
    def _similar(self, idxs, exclude, n):
        p = self.emb[idxs].mean(axis=0)
        p = p / (np.linalg.norm(p) + 1e-9)
        sims = self.emb @ p
        sims[idxs] = -np.inf
        if exclude is not None and len(exclude):
            sims[np.asarray(exclude, dtype=int)] = -np.inf
        n = min(n, len(sims) - 1)
        top = np.argpartition(-sims, n)[:n]
        top = top[np.argsort(-sims[top])]
        return [int(self.movie_ids[i]) for i in top]

    def similar(self, ids, n=20):
        idxs = [self.index[i] for i in ids if i in self.index]
        if not idxs:
            return []
        return [self.card(m) for m in self._similar(idxs, None, n)]

    # ---- pages -----------------------------------------------------------
    def user_page(self, uid):
        row = int(np.searchsorted(self.user_ids, uid))
        if row >= len(self.user_ids) or self.user_ids[row] != uid:
            return None
        seen = self.seen[row].indices
        hist = self.history.get(uid, [])
        top = self.top[row]
        rows = [
            {"title": "Top picks for you", "items": [self.card(m) for m in top[:15]]},
            {"title": "More to explore", "items": [self.card(m) for m in top[15:40]]},
        ]
        for mid, _ in reversed(hist[-3:]):                  # three most recent likes
            ids = self._similar([self.index[mid]], seen, 15)
            rows.append({"title": f"Because you liked {self._names[mid][0]}",
                         "items": [self.card(m) for m in ids]})
        return {"user_id": int(uid),
                "liked": [self.card(m, rating=r) for m, r in reversed(hist)],
                "rows": rows}

    def trending(self, n=30):
        return [self.card(m) for m in self.popular[:n]]

    def search(self, q, limit=20):
        ql = q.lower().strip()
        out = []
        for mid, low in self._lower:                        # popularity order
            if ql in low:
                out.append(self.card(mid))
                if len(out) >= limit:
                    break
        return out

    # ---- posters (optional, needs a free TMDB API key) -------------------
    def _tmdb_search(self, name, year):
        params = {"api_key": self.tmdb_key, "query": name}
        if year:
            params["year"] = year
        url = "https://api.themoviedb.org/3/search/movie?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=5) as r:
            data = json.load(r)
        for x in data.get("results", []):
            if x.get("poster_path"):
                return IMG_BASE + x["poster_path"]
        return None

    def poster(self, mid):
        key = str(mid)
        if key in self._poster:
            return self._poster[key]
        if not self.tmdb_key or mid not in self._names:
            return None
        name, year = self._names[mid]
        try:
            url = self._tmdb_search(name, year)
            if url is None and year:
                url = self._tmdb_search(name, None)
        except Exception:
            return None                                     # network hiccup: don't cache
        with self._lock:
            self._poster[key] = url
            try:
                self._cache_file.write_text(json.dumps(self._poster))
            except OSError:
                pass                                        # read-only disk: keep in memory only
        return url
