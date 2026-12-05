"""Publish the chatbot to Hugging Face Spaces.

Uploads only what the live app needs (code, clean data, the built index),
writes requirements.txt with the exact versions you use locally, and stores
your API keys as hidden Space secrets. Your .env and raw data are never uploaded.
"""

# ---------- Block 1: Tools ----------
import os
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

# ---------- Block 2: Settings ----------
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
SPACE_ID = os.getenv("HF_SPACE_ID")          # e.g. "your-hf-username/movie-night-picker"
SECRETS = ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "TMDB_API_KEY"]
FILES_TO_UPLOAD = [
    "src/app.py",
    "src/recommender.py",
    "data/movies_clean.csv",
    "chroma_db/**",
]
PACKAGES = [
    "llama-index-core",
    "llama-index-vector-stores-chroma",
    "llama-index-embeddings-huggingface",
    "llama-index-llms-openai-like",
    "chromadb",
    "pandas",
    "python-dotenv",
    "requests",
]

# ---------- Block 3: Space files (front page + package list) ----------
README = f"""---
title: Movie Night Picker
emoji: 🎬
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: {version("gradio")}
python_version: "3.11"
app_file: src/app.py
pinned: false
---

# 🎬 Movie Night Picker

A RAG chatbot that recommends movies from plain-English requests and shows where to watch them in Malaysia.

**How it works:** an LLM turns the question into filters (genre, years, rating), ChromaDB filters the
movies and searches their plots by meaning, results are sorted by rating, and the LLM writes a reply
using only the movies it found.

**Built with:** LlamaIndex, ChromaDB, BGE-small embeddings, Gradio, ILMU GLM-5.3-flash.

**Data:** TMDB (via Kaggle + the TMDB API). Streaming availability from JustWatch via TMDB.
This product uses the TMDB API but is not endorsed or certified by TMDB.
"""

REQUIREMENTS = "\n".join(f"{p}=={version(p)}" for p in PACKAGES) + "\n"

# ---------- Block 4: Create the Space and add secrets ----------
api = HfApi(token=os.getenv("HF_TOKEN"))
api.create_repo(SPACE_ID, repo_type="space", space_sdk="gradio", exist_ok=True)
print("Space ready:", SPACE_ID)

for name in SECRETS:
    api.add_space_secret(SPACE_ID, name, os.getenv(name))
    print("Secret added:", name)

# ---------- Block 5: Upload ----------
api.upload_file(path_or_fileobj=REQUIREMENTS.encode(), path_in_repo="requirements.txt",
                repo_id=SPACE_ID, repo_type="space")
api.upload_folder(folder_path=ROOT, repo_id=SPACE_ID, repo_type="space",
                  allow_patterns=FILES_TO_UPLOAD, commit_message="Upload app, data and index")
api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md",
                repo_id=SPACE_ID, repo_type="space")

print("\nRequirements used:\n" + REQUIREMENTS)
print("Done! Open: https://huggingface.co/spaces/" + SPACE_ID)