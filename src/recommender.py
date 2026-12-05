"""Movie recommender: question -> filters -> search -> where to watch -> answer."""

# ---------- Block 1: Tools ----------
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import chromadb
import pandas as pd
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from llama_index.core import VectorStoreIndex
from llama_index.core.prompts import PromptTemplate
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
DB_PATH = ROOT / "chroma_db"
COLLECTION = "movies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COUNTRY = "MY"  # Malaysia, for where-to-watch
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

# Facts about the data, read once so the messages stay correct after any data update
# A small title table (id, title, year, votes) for exact-name lookups
CATALOG = pd.read_csv(ROOT / "data/movies_clean.csv", usecols=["tmdb_id", "title", "year", "vote_count"])
LATEST_YEAR = int(CATALOG["year"].max())
MOVIE_COUNT = len(CATALOG)

# ---------- Block 3: Connect the LLM and load the index (once) ----------
# On a cloud server the index isn't in the GitHub repo (too big), so download it
# from the Hugging Face dataset repo the first time the app starts.
INDEX_REPO = os.getenv("HF_INDEX_REPO")
if INDEX_REPO and not (DB_PATH / "chroma.sqlite3").exists():
    from huggingface_hub import snapshot_download
    print("Downloading the movie index from Hugging Face:", INDEX_REPO)
    snapshot_download(repo_id=INDEX_REPO, repo_type="dataset", local_dir=str(DB_PATH))

llm = OpenAILike(
    model=os.getenv("LLM_MODEL"),
    api_base=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY"),
    is_chat_model=True,
    temperature=0,
)

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(COLLECTION)
index = VectorStoreIndex.from_vector_store(
    ChromaVectorStore(chroma_collection=collection),
    embed_model=HuggingFaceEmbedding(model_name=EMBED_MODEL),
)


# ---------- Block 4: The form the LLM fills ----------
class MovieQuery(BaseModel):
    is_movie_request: bool = Field(
        True, description="False if the message is not asking for movie suggestions (e.g. 'hi', weather, maths)"
    )
    movie_title: Optional[str] = Field(
        None, description="If the user asks about ONE specific movie (e.g. 'tell me about Titanic'), its title. Otherwise empty."
    )
    title_words: Optional[str] = Field(
        None, description="Words from a movie title, franchise or series the user names (e.g. 'Avengers', "
                          "'Harry Potter', 'Toy Story'). Empty for 'movies like X' and for moods or genres."
    )
    non_english: bool = Field(
        False, description="True if the user asks for non-English films, e.g. Korean, Bollywood, Japanese, French"
    )
    genres: List[str] = Field(default_factory=list, description="Genres asked for, from the allowed list")
    min_year: Optional[int] = Field(None, description="Earliest release year")
    max_year: Optional[int] = Field(None, description="Latest release year")
    min_rating: Optional[float] = Field(None, description="Minimum rating out of 10")
    search_text: str = Field(
        "",
        description="A short description of the kind of story to search by meaning, "
                    "e.g. 'uplifting heartwarming story with a happy ending'. Never leave empty.",
    )


# ---------- Block 5: The prompts ----------
FILTER_PROMPT = PromptTemplate(
    "Turn the user's movie request into search filters.\n"
    "Allowed genres: Action, Adventure, Animation, Comedy, Crime, Documentary, Drama, "
    "Family, Fantasy, History, Horror, Music, Mystery, Romance, Science Fiction, "
    "TV Movie, Thriller, War, Western.\n"
    "Rules:\n"
    "- 'good' means rating 7. 'highly rated' or 'best' means rating 7.5.\n"
    "- 'the 90s' means 1990 to 1999.\n"
    "- Leave genres, years and rating empty if the user did not mention them.\n"
    "- Only add a genre if the user names it or clearly means it ('scary' = Horror, 'funny' = Comedy).\n"
    "- search_text must NEVER be empty. Write it as a short description of the kind of story, "
    "e.g. 'feel-good' -> 'uplifting heartwarming story with a happy ending', "
    "'funny action' -> 'action-packed comedy with jokes and fights'.\n"
    "- Questions about one specific movie ('tell me about Titanic') ARE movie requests: put the title in movie_title.\n"
    "- If the user names a title, franchise or series to get recommendations from (e.g. 'Avenger', 'Harry Potter films'), "
    "put those words in title_words. Not for 'movies like X'.\n"
    "- If the user asks for non-English films (Korean, Bollywood, anime...), set non_english to true "
    "and still fill genres and search_text.\n"
    "- Set is_movie_request to false only if the message is not about movies at all.\n"
    "Request: {question}"
)

ANSWER_PROMPT = PromptTemplate(
    "You are a friendly movie recommender.\n"
    "The user asked: {question}\n"
    "{note}\n"
    "Candidate movies from our database:\n"
    "{movies}\n\n"
    "Rules:\n"
    "- Recommend ONLY movies from this list. Never add other movies.\n"
    "- Use only facts given in the list (plot, director, cast, rating, where to watch). "
    "Do not add outside facts, quotes or reviews.\n"
    "- Write the answer directly. Do not describe your reasoning, and apologise at most once.\n"
    "- The list is only the top search results, not the whole database. "
    "Never say the database or list lacks something.\n"
    "- Skip any movie that clearly does not fit the request.\n"
    "- For each pick write: **Title (year)**, rating, one sentence on why it fits, and where to watch.\n"
    "- If there is a note above, start with it in one short sentence.\n"
    "- If none fit, say so kindly and suggest a different way to ask.\n"
    "- Keep it short and friendly."
)

NOT_MOVIE_REPLY = (
    f"Hi! I recommend movies from a database of {MOVIE_COUNT:,} English films (up to {LATEST_YEAR}). "
    "Try asking something like *a feel-good comedy for tonight* or *highly rated sci-fi from the 90s*."
)


DETAILS_PROMPT = PromptTemplate(
    "You are a friendly movie guide.\n"
    "The user asked: {question}\n"
    "The movie from our database:\n"
    "{movie}\n"
    "Other films with a similar title: {others}\n\n"
    "Rules:\n"
    "- Describe this movie using only the facts given: title, year, genres, director, main cast, plot, "
    "rating and where to watch.\n"
    "- Do not add outside facts, trivia, quotes or reviews.\n"
    "- If there are other films with a similar title, mention them in one short line at the end.\n"
    "- Keep it short and friendly, and end by asking if they want similar movies."
)


# ---------- Block 6: Form -> filter rules ----------
def to_filters(q, only_ids=None):
    rules = []
    if only_ids:
        rules.append(MetadataFilter(key="tmdb_id", value=only_ids, operator=FilterOperator.IN))
    for g in q.genres:
        rules.append(MetadataFilter(key="genre_" + g.lower().replace(" ", "_"), value=1))
    if q.min_year:
        rules.append(MetadataFilter(key="year", value=q.min_year, operator=FilterOperator.GTE))
    if q.max_year:
        rules.append(MetadataFilter(key="year", value=q.max_year, operator=FilterOperator.LTE))
    if q.min_rating:
        rules.append(MetadataFilter(key="rating", value=q.min_rating, operator=FilterOperator.GTE))
    return MetadataFilters(filters=rules) if rules else None


# ---------- Block 7: Search (with fallback + sort by rating) ----------
def retrieve(q, question):
    """Meaning search: filters first, then the closest plots."""
    retriever = index.as_retriever(similarity_top_k=15, filters=to_filters(q))
    return retriever.retrieve(q.search_text or question)


def title_ids(words, limit=10):
    """Name search: ids of movies whose title contains the words, best-known first."""
    words = words.strip().lower()
    titles = CATALOG["title"].str.lower()
    exact = CATALOG[titles == words]
    found = exact if len(exact) else CATALOG[titles.str.contains(words, regex=False)]
    found = found.sort_values("vote_count", ascending=False).head(limit)
    return [int(i) for i in found["tmdb_id"]]


def fetch_by_ids(ids, q=None, text=""):
    """Get the movie cards for these ids (still applying any filters in the form)."""
    if not ids:
        return []
    filters = to_filters(q, only_ids=ids) if q else MetadataFilters(
        filters=[MetadataFilter(key="tmdb_id", value=ids, operator=FilterOperator.IN)])
    hits = index.as_retriever(similarity_top_k=len(ids), filters=filters).retrieve(text or "movie")
    order = {i: n for n, i in enumerate(ids)}
    return sorted(hits, key=lambda r: order.get(r.metadata["tmdb_id"], 99))


def understand(question):
    """The LLM fills the MovieQuery form."""
    return llm.structured_predict(MovieQuery, FILTER_PROMPT, question=question)


def search_both(q, question, top_k):
    """Hybrid search: named titles first (by name), then the best meaning matches (by rating)."""
    named = fetch_by_ids(title_ids(q.title_words), q, q.title_words) if q.title_words else []
    meaning = sorted(retrieve(q, question), key=lambda r: r.metadata["rating"], reverse=True)
    seen = {r.metadata["tmdb_id"] for r in named}
    meaning = [r for r in meaning if r.metadata["tmdb_id"] not in seen]
    return (named + meaning)[:top_k]


def find_movies(q, question, top_k=5):
    """Search with filters. If nothing is found, relax rules one at a time and note it."""
    notes = []
    if q.non_english:
        notes.append("Note: the database has English-language films only, so these are English films "
                     "that match the rest of the request.")
    results = search_both(q, question, top_k)
    if not results and q.min_rating:
        notes.append(f"Note: no matches were rated {q.min_rating}+, so the rating rule was relaxed.")
        q.min_rating = None
        results = search_both(q, question, top_k)
    if not results and (q.min_year or q.max_year):
        if q.min_year and q.min_year > LATEST_YEAR:
            notes.append(f"Note: the database only has films up to {LATEST_YEAR}, so the year was dropped.")
        else:
            notes.append("Note: no matches in those years, so the year rule was dropped.")
        q.min_year = q.max_year = None
        results = search_both(q, question, top_k)
    return results, " ".join(notes)


def find_movie_by_title(title):
    """Find one movie by name: exact title first, else titles containing the words; best-known wins."""
    ids = title_ids(title, limit=6)
    if not ids:
        return None, []
    hits = fetch_by_ids(ids[:1], text=title)
    if not hits:
        return None, []
    others = CATALOG[CATALOG["tmdb_id"].isin(ids[1:])].sort_values("vote_count", ascending=False)
    return hits[0], [f"{t} ({y})" for t, y in zip(others["title"], others["year"])]


# ---------- Block 8: Poster + where to watch (one TMDB call per movie, cached) ----------
POSTER_BASE = "https://image.tmdb.org/t/p/w342"


@lru_cache(maxsize=2000)
def movie_extras(tmdb_id):
    """Ask TMDB once per movie for its poster and Malaysian streaming services."""
    if not TMDB_API_KEY:
        return {"poster": None, "watch": "unknown"}
    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}"
    try:
        resp = requests.get(url, params={"api_key": TMDB_API_KEY, "append_to_response": "watch/providers"},
                            timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return {"poster": None, "watch": "unknown"}

    poster = POSTER_BASE + data["poster_path"] if data.get("poster_path") else None
    here = data.get("watch/providers", {}).get("results", {}).get(COUNTRY, {})
    stream = [p["provider_name"] for p in here.get("flatrate", [])]
    rent_buy = [p["provider_name"] for p in here.get("rent", []) + here.get("buy", [])]
    if stream:
        watch = "Stream: " + ", ".join(stream)
    elif rent_buy:
        watch = "Rent/buy: " + ", ".join(dict.fromkeys(rent_buy))
    else:
        watch = "Not on streaming in Malaysia right now"
    return {"poster": poster, "watch": watch}


def where_to_watch(tmdb_id):
    return movie_extras(tmdb_id)["watch"]


def movie_cards(results):
    """Simple dicts for the app to draw poster cards."""
    cards = []
    for r in results:
        m = r.metadata
        extras = movie_extras(m["tmdb_id"])
        cards.append({"title": m["title"], "year": m["year"], "rating": m["rating"],
                      "poster": extras["poster"], "watch": extras["watch"]})
    return cards


# ---------- Block 9: Write the movie list for the LLM ----------
def format_movies(results):
    lines = []
    for i, r in enumerate(results, start=1):
        m = r.metadata
        lines.append(
            f"{i}. {r.node.get_content()}\n"
            f"   Rating: {m['rating']}/10\n"
            f"   Where to watch: {where_to_watch(m['tmdb_id'])}"
        )
    return "\n\n".join(lines)


# ---------- Block 10: The main function ----------
def recommend(question):
    """Question in -> (answer text, list of movies found) out."""
    q = understand(question)

    # Not about movies
    if not q.is_movie_request:
        return NOT_MOVIE_REPLY, []

    # About one specific movie
    if q.movie_title:
        hit, others = find_movie_by_title(q.movie_title)
        if hit is None:
            return (f"I couldn't find \"{q.movie_title}\" in my database (English films up to {LATEST_YEAR} "
                    "with at least 100 votes). Try another title, or ask me for recommendations."), []
        other_versions = ", ".join(others)
        answer = llm.predict(
            DETAILS_PROMPT, question=question, movie=format_movies([hit]),
            others=other_versions or "none",
        )
        return answer, [hit]

    # Recommendations
    results, note = find_movies(q, question)
    if not results:
        return "I couldn't find any movies matching that. Try fewer conditions, for example a different genre.", []
    answer = llm.predict(ANSWER_PROMPT, question=question, note=note, movies=format_movies(results))
    return answer, results


# ---------- Block 11: Quick test (only when run directly) ----------
if __name__ == "__main__":
    for question in ["Avengers", "Avenger movies", "tell me about Titanic", "something feel-good for tonight"]:
        print("Q:", question)
        answer, movies = recommend(question)
        print(answer)
        print("-" * 60)



