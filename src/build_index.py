# ---------- Block 1: Tools ----------
from pathlib import Path
import pandas as pd
import chromadb
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data/movies_clean.csv"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "movies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


# ---------- Block 3: Helper functions ----------
def genre_key(name):
    """'Science Fiction' -> 'genre_science_fiction'"""
    return "genre_" + name.lower().replace(" ", "_")


def make_document(row, all_genres):
    """One movie -> one Document (card text + labels)."""
    movie_genres = row.genres.split("|") if row.genres else []
    lines = [
        f"{row.title} ({row.year})",
        f"Genres: {', '.join(movie_genres)}",
    ]
    if row.director:                      # only older films have director/cast
        lines.append(f"Director: {row.director}")
    if row.cast:
        lines.append(f"Cast: {row.cast.replace('|', ', ')}")
    if row.keywords:                      # new: keywords help the meaning search
        lines.append(f"Keywords: {row.keywords}")
    if row.tagline:
        lines.append(f"Tagline: {row.tagline}")
    lines.append(f"Plot: {row.overview}")
    text = "\n".join(lines)

    metadata = {
        "tmdb_id": int(row.tmdb_id),
        "title": row.title,
        "year": int(row.year),
        "rating": float(row.rating),
        "vote_count": int(row.vote_count),
        "genres": row.genres,
        "director": row.director,
        "runtime": float(row.runtime),
    }
    for g in all_genres:
        metadata[genre_key(g)] = int(g in movie_genres)  # 1 = yes, 0 = no
    doc = Document(text=text, metadata=metadata, id_=str(row.tmdb_id))
    doc.excluded_embed_metadata_keys = list(metadata.keys())
    doc.excluded_llm_metadata_keys = [k for k in metadata if k.startswith("genre_")]
    return doc


# ---------- Block 4: Load the clean data ----------
df = pd.read_csv(CLEAN)
text_cols = ["genres", "keywords", "director", "cast", "tagline"]
df[text_cols] = df[text_cols].fillna("")
df["runtime"] = df["runtime"].fillna(0)
all_genres = sorted({g for gs in df["genres"] for g in gs.split("|") if g})
print("Movies:", len(df), "| Genres:", all_genres)

# ---------- Block 5: Make documents ----------
docs = [make_document(row, all_genres) for row in df.itertuples(index=False)]
print("Documents:", len(docs))
print("--- Example document ---")
print(docs[0].text)

# ---------- Block 6: Set up ChromaDB (fresh each run) ----------
client = chromadb.PersistentClient(path=str(DB_PATH))
try:
    client.delete_collection(COLLECTION)
except Exception:
    pass
collection = client.create_collection(COLLECTION)
vector_store = ChromaVectorStore(chroma_collection=collection)
storage = StorageContext.from_defaults(vector_store=vector_store)

# ---------- Block 7: Chunk + embed + store ----------
embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
index = VectorStoreIndex.from_documents(
    docs,
    storage_context=storage,
    embed_model=embed_model,
    transformations=[SentenceSplitter(chunk_size=1024, chunk_overlap=0)],
    show_progress=True,
)
print("Vectors stored:", collection.count())

# ---------- Block 8: Quick tests ----------
retriever = index.as_retriever(similarity_top_k=5)
print("\nTest 1 - meaning only: 'a mind-bending thriller with a twist ending'")
for r in retriever.retrieve("a mind-bending thriller with a twist ending"):
    print(f"  {r.score:.3f}  {r.metadata['title']} ({r.metadata['year']})  rating {r.metadata['rating']}")

filters = MetadataFilters(filters=[
    MetadataFilter(key="genre_horror", value=1),
    MetadataFilter(key="year", value=2018, operator=FilterOperator.GTE),
    MetadataFilter(key="rating", value=7.0, operator=FilterOperator.GTE),
])
filtered = index.as_retriever(similarity_top_k=5, filters=filters)
print("\nTest 2 - horror, 2018 or later, rating 7+, 'scary'")
for r in filtered.retrieve("scary"):
    print(f"  {r.score:.3f}  {r.metadata['title']} ({r.metadata['year']})  rating {r.metadata['rating']}")