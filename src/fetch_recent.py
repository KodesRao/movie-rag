"""Top up the dataset with recent movies (2024 to today) from the TMDB API.

The big Kaggle file has 2024+ movies, but their vote counts were never updated
(max 4-13 votes), so they can't pass our quality filter. This script asks TMDB
directly for recent English movies that already have enough votes.
"""

# ---------- Block 1: Tools ----------
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
API_KEY = os.getenv("TMDB_API_KEY")
BASE = "https://api.themoviedb.org/3"
OUT = ROOT / "data/raw/recent_movies.csv"
FROM_DATE = "2024-01-01"
MIN_VOTES = 100


# ---------- Block 3: One safe API call (with retries) ----------
def get(path, **params):
    params["api_key"] = API_KEY
    for attempt in range(3):
        resp = requests.get(BASE + path, params=params, timeout=10)
        if resp.status_code == 429:          # too many requests: wait and retry
            time.sleep(2)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


# ---------- Block 4: Find recent movies (20 per page) ----------
today = pd.Timestamp.today().strftime("%Y-%m-%d")
found = []
page = 1
while True:
    data = get(
        "/discover/movie",
        page=page,
        sort_by="vote_count.desc",
        with_original_language="en",
        include_adult="false",
        **{
            "primary_release_date.gte": FROM_DATE,
            "primary_release_date.lte": today,
            "vote_count.gte": MIN_VOTES,
        },
    )
    found += data["results"]
    print(f"Page {page}/{data['total_pages']}: {len(found)} movies so far")
    if page >= data["total_pages"] or page >= 500:
        break
    page += 1

# ---------- Block 5: Get full details for each movie ----------
rows = []
for i, m in enumerate(found, start=1):
    d = get(f"/movie/{m['id']}", append_to_response="keywords,credits")
    director_name = next((c["name"] for c in d["credits"]["crew"] if c["job"] == "Director"), "")
    rows.append({
        "id": d["id"],
        "title": d["title"],
        "vote_average": d["vote_average"],
        "vote_count": d["vote_count"],
        "status": d["status"],
        "release_date": d["release_date"],
        "runtime": d["runtime"],
        "adult": d["adult"],
        "original_language": d["original_language"],
        "overview": d["overview"],
        "tagline": d["tagline"],
        "genres": ", ".join(g["name"] for g in d["genres"]),
        "keywords": ", ".join(k["name"] for k in d["keywords"]["keywords"]),
        "director_name": director_name,
        "cast_names": "|".join(c["name"] for c in d["credits"]["cast"][:3]),
    })
    if i % 50 == 0:
        print(f"Details: {i}/{len(found)}")
    time.sleep(0.05)                           # be polite to the API

# ---------- Block 6: Save ----------
pd.DataFrame(rows).to_csv(OUT, index=False)
print("Saved", len(rows), "recent movies to", OUT)