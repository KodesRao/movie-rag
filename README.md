# 🎬 Movie Night Picker

**An AI movie buddy that recommends films from plain-English requests and shows where to watch them in Malaysia.**

👉 **Try it live:** https://movie-night-picker.streamlit.app

![Movie Night Picker screenshot](docs/screenshot.png)

Ask things like:
- *"Something feel-good for tonight"*
- *"Highly rated horror from the 2010s"*
- *"Avenger movies"*
- *"Tell me about Titanic"*

It answers with picks from **13,737 English films (up to 2026)**, each with its rating, a short reason it fits, a poster, and where to stream it in Malaysia.

---

## How it works

This is a **Retrieval-Augmented Generation (RAG)** app: the LLM never recommends from memory. It only writes about movies that the search step found in the database.

```mermaid
flowchart LR
    Q[User question] --> U[LLM fills a search form<br/>genres, years, rating, title, mood]
    U --> F[Metadata filters<br/>ChromaDB]
    U --> T[Title match<br/>by name]
    F --> M[Meaning search<br/>BGE embeddings]
    M --> R[Merge + rank by rating]
    T --> R
    R --> W[Posters + where to watch<br/>TMDB API]
    W --> A[LLM writes the answer<br/>only from these movies]
```

1. **Understand.** An LLM turns the question into a structured form (Pydantic): genres, year range, minimum rating, title words and a short description of the mood.
2. **Search (hybrid).**
   - *Metadata filters* apply exact rules such as `genre_horror = 1`, `year ≥ 2010`, `rating ≥ 7.5`.
   - *Title match* finds films by name ("Avenger" → *The Avengers*, *Endgame*…).
   - *Meaning search* compares the mood description with each movie's plot, keywords and tagline using vector embeddings.
3. **Rank and recover.** Named titles first, then the best-rated meaning matches. If nothing matches, it relaxes the rating, then the year, and says so.
4. **Answer.** The LLM writes a short, friendly reply using only the retrieved movies, and skips any that don't fit.

It also handles questions about one specific movie ("Tell me about Titanic"), off-topic messages, and requests outside the data (non-English films, future years).

## Tech stack

| Part | Tool |
|---|---|
| RAG framework | LlamaIndex |
| Vector database | ChromaDB |
| Embeddings | BAAI/bge-small-en-v1.5 (Hugging Face) |
| LLM | ILMU GLM-5.3-flash (OpenAI-compatible API) |
| Structured output | Pydantic |
| Front ends | Streamlit (live) and Gradio (local) |
| Data | TMDB (Kaggle dataset + TMDB API), JustWatch via TMDB |
| Hosting | Streamlit Community Cloud; index stored in a Hugging Face dataset repo |

## Data pipeline

| Step | Script | Result |
|---|---|---|
| Fetch recent films (2024 to today) | `src/fetch_recent.py` | Films with 100+ votes from the TMDB API |
| Clean and merge | `src/prepare_data.py` | 1.5M raw rows → **13,737** English, released films with 100+ votes |
| Build the index | `src/build_index.py` | One document per movie (card text + metadata), embedded into ChromaDB |
| Publish the index | `src/upload_index.py` | Index uploaded to Hugging Face (too large for GitHub) |

## What I learned while building it

- **Pure vector search misses exact names.** "Avenger" returned *Justice League*, because the plots *mean* almost the same thing. Adding a title-match step alongside the meaning search fixed it.
- **Check the data before trusting it.** The large Kaggle file had 2024–2026 films, but their vote counts were frozen at 0–13. Recent films now come straight from the TMDB API instead.
- **Ratings need votes.** A "10/10" from one vote is noise, so the data keeps only films with 100+ votes.
- **Ground the LLM.** Prompt rules keep answers to the retrieved facts: no outside trivia, and no claims about what the database lacks.

## Run it locally

```bash
git clone https://github.com/KodesRao/movie-rag.git
cd movie-rag
conda create -n movie-rag python=3.11 -y
conda activate movie-rag
pip install -r requirements.txt
```

Create a `.env` file:

```text
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.ilmu.ai/v1
LLM_MODEL=ilmu-glm-5.3-flash
TMDB_API_KEY=your_tmdb_key
HF_INDEX_REPO=kodez20/movie-night-picker-index
```

Then run either front end (the index downloads from Hugging Face on first start):

```bash
streamlit run src/streamlit_app.py   # Streamlit
python src/app.py                    # Gradio
```

## Project structure

```text
movie-rag/
├── src/
│   ├── fetch_recent.py     # recent films from the TMDB API
│   ├── prepare_data.py     # clean and merge the data
│   ├── build_index.py      # embed and store in ChromaDB
│   ├── upload_index.py     # publish the index to Hugging Face
│   ├── recommender.py      # the RAG engine
│   ├── streamlit_app.py    # Streamlit front end (live)
│   └── app.py              # Gradio front end (local)
├── data/movies_clean.csv
├── .streamlit/config.toml  # theme
└── requirements.txt
```

## Limitations and next steps

- English-language films only, with at least 100 votes.
- Next: full keyword (BM25) + vector hybrid retrieval with rank fusion, and an evaluation set scored with Ragas.

## Credits

Movie data from [TMDB](https://www.themoviedb.org/). Streaming availability from JustWatch, via TMDB.
This product uses the TMDB API but is not endorsed or certified by TMDB.

Built by **Kodesrau Sivakesarao** · [GitHub](https://github.com/KodesRao)