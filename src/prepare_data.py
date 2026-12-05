"""Version 2: Kaggle TMDB file (up to 2023) + TMDB API top-up (2024 to today)."""

# ---------- Block 1: Tools ----------
import json
from pathlib import Path
import pandas as pd

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_MOVIES = ROOT / "data/raw/TMDB_movie_dataset_v11.csv"   # new big file (1M+ movies)
RAW_RECENT = ROOT / "data/raw/recent_movies.csv"           # from fetch_recent.py: 2024 to today
RAW_CREDITS = ROOT / "data/raw/tmdb_5000_credits.csv"       # old file: director + cast for older films
BIG_FILE_LAST_YEAR = 2023  # after this, the big file's vote counts are not up to date
OUT = ROOT / "data/movies_clean.csv"
MIN_VOTES = 100

# Only load the columns we need: the file is huge, this saves memory and time
USE_COLS = [
    "id", "title", "vote_average", "vote_count", "status", "release_date", "runtime",
    "adult", "original_language", "overview", "tagline", "genres", "keywords",
]


# ---------- Block 3: Helper functions ----------
def split_list(text, limit=None):
    """'Action, Science Fiction' -> ['Action', 'Science Fiction']"""
    if not isinstance(text, str):
        return []
    found = [part.strip() for part in text.split(",") if part.strip()]
    return found[:limit] if limit else found


def names(json_text, limit=None):
    """Old credits file: JSON text -> list of names."""
    if not isinstance(json_text, str):
        return []
    found = [item["name"] for item in json.loads(json_text)]
    return found[:limit] if limit else found


def pick(row, new_col, old_col, old_func):
    """Use the recent file's value if there is one, otherwise work it out from the old credits."""
    value = row.get(new_col)
    if isinstance(value, str) and value:
        return value
    return old_func(row[old_col])


def director(crew_json):
    """Old credits file: find the director."""
    if not isinstance(crew_json, str):
        return ""
    for person in json.loads(crew_json):
        if person.get("job") == "Director":
            return person["name"]
    return ""


# ---------- Block 4: Load (only the needed columns) ----------
movies = pd.read_csv(RAW_MOVIES, usecols=USE_COLS)
print("Big file:", len(movies))

# Keep the big file only up to 2023 (this also drops future-dated errors)
big_years = pd.to_datetime(movies["release_date"], errors="coerce").dt.year
movies = movies[big_years <= BIG_FILE_LAST_YEAR]
print(f"Big file up to {BIG_FILE_LAST_YEAR}:", len(movies))

# Add the recent movies from the API, if the file exists
if RAW_RECENT.exists():
    recent = pd.read_csv(RAW_RECENT)
    print("Recent movies from the API:", len(recent))
    movies = pd.concat([movies, recent], ignore_index=True)
print("Start:", len(movies))

# ---------- Block 5: Filter ----------
movies = movies[movies["original_language"] == "en"]
print("English only:", len(movies))

movies = movies[movies["status"] == "Released"]
print("Released only:", len(movies))

movies = movies[movies["adult"].astype(str).str.lower() != "true"]
print("No adult titles:", len(movies))

movies = movies[movies["overview"].notna() & movies["release_date"].notna()]
print("Has plot and date:", len(movies))

movies = movies[movies["vote_count"] >= MIN_VOTES]
print(f"At least {MIN_VOTES} votes:", len(movies))

movies = movies.drop_duplicates(subset="id", keep="last")
print("After removing duplicates:", len(movies))

# ---------- Block 6: Add director + cast where the old file has them ----------
credits = pd.read_csv(RAW_CREDITS).rename(columns={"movie_id": "id"})[["id", "cast", "crew"]]
movies = movies.merge(credits, on="id", how="left")
print("Movies with director/cast info:", (movies["crew"].notna() | movies.get("director_name", pd.Series(dtype=str)).notna()).sum())

# ---------- Block 7: Build the clean table ----------
clean = pd.DataFrame({
    "tmdb_id": movies["id"],
    "title": movies["title"],
    "year": pd.to_datetime(movies["release_date"], errors="coerce").dt.year,
    "rating": movies["vote_average"].round(1),
    "vote_count": movies["vote_count"],
    "genres": movies["genres"].apply(lambda g: "|".join(split_list(g))),
    "keywords": movies["keywords"].apply(lambda k: ", ".join(split_list(k, limit=10))),
    "director": movies.apply(lambda r: pick(r, "director_name", "crew", director), axis=1),
    "cast": movies.apply(lambda r: pick(r, "cast_names", "cast", lambda c: "|".join(names(c, limit=3))), axis=1),
    "runtime": movies["runtime"],
    "tagline": movies["tagline"].fillna(""),
    "overview": movies["overview"],
})
clean = clean[clean["year"].notna()]
clean["year"] = clean["year"].astype(int)

# ---------- Block 8: Save and check ----------
clean.to_csv(OUT, index=False)
print("Saved", len(clean), "movies to", OUT)
print("Years covered:", clean["year"].min(), "to", clean["year"].max())
print(clean[["title", "year", "rating", "genres"]].sort_values("year", ascending=False).head(10))